"""MWM v5 pilot: compare 8 model configurations on VALIDATION data only (test split never evaluated).

Run from the Paper folder with the Python that ran the v4 notebook:
    python pilot_v5.py --unit_test
    python pilot_v5.py --epochs 2 --datasets etth2 --K 20 --seeds 0 --out results_pilot_v5_smoke
    python pilot_v5.py --worker 0 --n_workers 4          (one process per worker)

It reuses the v4 notebook's setup, data, SplitData, models, training helpers and metrics (cells are exec'd from
mwm_experiments_v4.ipynb), and writes only to the --out folder.
"""
import argparse, csv, json, re, sys, time, traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--datasets", default="sp500,exchange,etth2,electricity,syn_switch,saugeen_0")
ap.add_argument("--K", default="20,100")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--configs", default="all")
ap.add_argument("--epochs", type=int, default=300)
ap.add_argument("--out", default="results_pilot_v5")
ap.add_argument("--worker", type=int, default=0)
ap.add_argument("--n_workers", type=int, default=1)
ap.add_argument("--unit_test", action="store_true")
ARGS = ap.parse_args()

# ---------------------------------------------------------------- v4 notebook cells
_cells = json.load(open("mwm_experiments_v4.ipynb", encoding="utf-8"))["cells"]
_src = {i: "".join(c["source"]) for i, c in enumerate(_cells) if c["cell_type"] == "code"}


def _cell_with(text):
    hits = [i for i, s in _src.items() if text in s]
    assert len(hits) == 1, (text, hits)
    return _src[hits[0]]


OUT_DIR = ARGS.out
_setup = _cell_with("QUICK =")
_setup = re.sub(r"^QUICK\s*=.*$", "QUICK = False", _setup, count=1, flags=re.M)
_setup = re.sub(r"^RESULTS_DIR\s*=.*$", "RESULTS_DIR = Path(OUT_DIR)", _setup, count=1, flags=re.M)
for code in [_cell_with("import copy, json, math"), _setup, _cell_with("def load_dataset"),
             _cell_with("class SplitData"), _cell_with("class AdaptiveMultiWindow"), _cell_with("def train_model"),
             _cell_with("def block_bootstrap")]:
    exec(code, globals())
EPOCHS = ARGS.epochs


# ---------------------------------------------------------------- v5 components
def wen_features(x, S):
    """Window-exact normalisation. x: (B, L) oldest -> newest. Returns backward features (B, L, 3) and, per window
    size w = 1..L, the anchor (newest value), prefix mean m_w and floored prefix std s_w. Everything at index w-1
    uses only the w newest values, so one backward pass still equals encoding each window on its own."""
    r = x.flip(1)
    anchor = r[:, :1]
    rc = r - anchor
    n = torch.arange(1, r.shape[1] + 1, device=x.device, dtype=x.dtype)
    mc = torch.cumsum(rc, 1) / n
    v = (torch.cumsum(rc * rc, 1) / n - mc * mc).clamp_min(0.0)
    s = torch.sqrt(v + S * S)
    f = torch.stack([rc / s, mc / s, torch.log(s / S)], -1)
    return f, anchor, anchor + mc, s


class PrefixEncoder(nn.Module):
    """Causal (prefix) encoder over the backward sequence: output i depends only on inputs 1..i.
    'clstm': causal Conv1d + LSTM (v4).  'lagattn': causal Conv1d + learned lag embedding + causal Transformer."""

    def __init__(self, in_ch, kind, K, hidden=64, channels=3, k=3, n_layers=2, n_heads=4, d_ff=128, dropout=0.1):
        super().__init__()
        self.kind, self.k = kind, k
        if kind == "clstm":
            self.conv = nn.Conv1d(in_ch, channels, k)
            self.lstm = nn.LSTM(channels, hidden, batch_first=True)
        else:
            self.conv = nn.Conv1d(in_ch, hidden, k)
            self.lag = nn.Parameter(torch.randn(K, hidden) * 0.02)
            layer = nn.TransformerEncoderLayer(hidden, n_heads, d_ff, dropout, batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(hidden)

    def forward(self, f):                                   # f: (B, L, C), newest first
        h = self.conv(F.pad(f.transpose(1, 2), (self.k - 1, 0)))
        if self.kind == "clstm":
            z, _ = self.lstm(F.relu(h).transpose(1, 2))
            return z
        L = h.shape[2]
        h = h.transpose(1, 2) + self.lag[:L]
        mask = torch.triu(torch.ones(L, L, dtype=torch.bool, device=h.device), 1)
        return self.norm(self.tf(h, mask=mask, is_causal=True))


class MWMv5(nn.Module):
    """norm: 'revin' | 'last' | 'wen';  gate: 'softmax' | 'hazard';  loss: 'mse' | 'mix';  enc: 'clstm' | 'lagattn'."""

    def __init__(self, K, norm="revin", gate="softmax", loss="mse", enc="clstm", S=0.01, hidden=64, attn_hidden=16):
        super().__init__()
        self.window, self.norm_kind, self.gate, self.loss_kind = K, norm, gate, loss
        self.enc = PrefixEncoder(3 if norm == "wen" else 1, enc, K, hidden=hidden)
        self.mu = nn.Linear(hidden, 1)
        self.v1 = nn.Linear(hidden, attn_hidden, bias=False)
        self.v2 = nn.Linear(attn_hidden, 1, bias=False)
        if loss == "mix":
            self.sig = nn.Linear(hidden, 1)
        if norm == "wen":
            self.beta = nn.Linear(hidden, 1)
        if norm == "revin":
            self.gamma = nn.Parameter(torch.ones(1))
            self.beta_r = nn.Parameter(torch.zeros(1))
        self.register_buffer("S", torch.tensor(float(S)))
        w = torch.arange(1, K, dtype=torch.float32)                   # hazard prior: uniform run length at init
        self.register_buffer("h_off", torch.logit(1.0 / (K - w + 1)))

    def means(self, x):
        """Window-specific forecast means and scales (B, L), window-size order 1..L, plus encodings."""
        x = x[:, -self.window:]
        if self.norm_kind == "revin":
            mu = x.mean(1, keepdim=True)
            sd = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5)
            f = ((x - mu) / sd * self.gamma + self.beta_r).flip(1).unsqueeze(-1)
        elif self.norm_kind == "last":
            last = x[:, -1:]
            f = (x - last).flip(1).unsqueeze(-1)
        else:
            f, anchor, m, s = wen_features(x, self.S)
        z = self.enc(f)
        o = self.mu(z).squeeze(-1)
        if self.norm_kind == "revin":
            g = self.gamma + 1e-5
            mean_w, scale_w = (o - self.beta_r) / g * sd + mu, sd / g.abs()
        elif self.norm_kind == "last":
            mean_w, scale_w = o + last, self.S
        else:
            b = torch.sigmoid(self.beta(z).squeeze(-1))
            mean_w, scale_w = anchor + b * (m - anchor) + s * o, s
        sig_w = (F.softplus(self.sig(z).squeeze(-1)) + 1e-3) * scale_w if self.loss_kind == "mix" else None
        return mean_w, sig_w, z

    def log_weights(self, z):
        q = self.v2(F.relu(self.v1(z))).squeeze(-1)
        if self.gate == "softmax":
            return torch.log_softmax(q, -1)
        q = q[:, :-1] + self.h_off[: q.shape[1] - 1]
        log_h, log_1mh = -F.softplus(-q), -F.softplus(q)
        cum = torch.cumsum(log_1mh, 1)
        return torch.cat([log_h[:, :1], log_h[:, 1:] + cum[:, :-1], cum[:, -1:]], 1)

    def forward(self, x, return_attention=False):
        mean_w, _, z = self.means(x)
        a = self.log_weights(z).exp()
        y = (a * mean_w).sum(-1)
        return (y, a.flip(-1)) if return_attention else y     # attention in MWM row order (size K..1), as v4

    def loss(self, x, y):
        mean_w, sig_w, z = self.means(x)
        log_a = self.log_weights(z)
        yhat = (log_a.exp() * mean_w).sum(-1)
        mse = ((yhat - y) ** 2).mean()
        if self.loss_kind == "mse":
            return mse
        ll = log_a - torch.log(sig_w) - 0.5 * ((y[:, None] - mean_w) / sig_w) ** 2
        return -torch.logsumexp(ll, 1).mean() + mse / (2 * self.S ** 2)


CONFIGS = {
    "v4":          None,                                            # v4 proposed (RevIN, softmax, MSE, C-LSTM)
    "v4_last":     None,                                            # v4 proposed with last-value normalisation
    "wen":         dict(norm="wen"),
    "hazard":      dict(gate="hazard"),
    "mix":         dict(loss="mix"),
    "lagattn":     dict(enc="lagattn"),
    "wen_haz_mix": dict(norm="wen", gate="hazard", loss="mix"),
    "all4":        dict(norm="wen", gate="hazard", loss="mix", enc="lagattn"),
}


def build_cfg(cfg, K, S):
    if cfg == "v4":
        return build_model("proposed", K)
    if cfg == "v4_last":
        return build_model("proposed_lastnorm", K)
    return MWMv5(K, S=S, **CONFIGS[cfg])


def train_v5(model, Xtr, ytr, Xva, yva, lr, batch_size, epochs, patience, seed):
    """As v4 train_model, but uses model.loss when the model has one. Early stopping on validation MSE of the
    point forecast for every configuration."""
    set_seed(seed)
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt, yt, Xv, yv = _tensor(Xtr), _tensor(ytr), _tensor(Xva), _tensor(yva)
    gen = torch.Generator().manual_seed(seed)
    best_state, best_val, best_epoch, bad, epoch = None, float("inf"), 0, 0, -1
    lossf = getattr(model, "loss", None)
    _sync()
    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen).to(DEVICE)
        for i in range(0, len(Xt), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = lossf(Xt[idx], yt[idx]) if lossf else F.mse_loss(model(Xt[idx]), yt[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = sum(F.mse_loss(model(Xv[j:j + 4096]), yv[j:j + 4096], reduction="sum").item()
                    for j in range(0, len(Xv), 4096)) / len(Xv)
        if not np.isfinite(v):
            break
        if v < best_val:
            best_val, best_epoch, bad = v, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    _sync()
    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, dict(train_time=train_time, best_epoch=best_epoch, epochs_run=epoch + 1, val_mse=best_val,
                       n_params=n_params(model))


def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = stats.rankdata(np.concatenate([pos, neg]))
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def evaluate(model, name, sd):
    """Validation-only metrics. h=8 uses only validation origins whose 8th step is still before the test split."""
    va = sd.rows("val")
    t0 = sd.target_idx[va]
    raw = sd.series_raw
    p1 = sd.scaler.inverse(predict(model, sd.X[va]))
    rel1 = rmse(raw[t0], p1) / rmse(raw[t0], raw[t0 - 1])
    ok = t0 + 7 < sd.test_start
    P8 = recursive_forecast(lambda X: predict(model, X), sd.X[va][ok], 8)[:, 7]
    p8 = sd.scaler.inverse(P8)
    rel8 = rmse(raw[t0[ok] + 7], p8) / rmse(raw[t0[ok] + 7], raw[t0[ok] - 1])
    A = attention_weights(model, sd.X[va])                    # (N, K), column i = window size K - i
    sizes = np.arange(A.shape[1], 0, -1)
    ent = float(np.mean(-(A * np.log(np.clip(A, 1e-12, None))).sum(1)) / np.log(A.shape[1]))
    eff = (A * sizes).sum(1)
    out = dict(val_rel1=rel1, val_rel8=rel8, val_rmse1=rmse(raw[t0], p1), n_val=len(va), n_val8=int(ok.sum()),
               gate_entropy=ent, eff_window_mean=float(eff.mean()))
    if name in SYN_META:
        reg = SYN_META[name]["regime"][t0]
        out.update(eff_w_regime0=float(eff[reg == 0].mean()), eff_w_regime1=float(eff[reg == 1].mean()),
                   auc_regime=auc(eff[reg == 1], eff[reg == 0]))
    return out


# ---------------------------------------------------------------- unit test
def unit_test():
    torch.manual_seed(0)
    K, B = 20, 4
    x = torch.rand(B, K)
    S = 0.05
    print("config        max|z_w(full) - z_w(alone)|  max|mean_w(full) - mean_w(alone)|  sum(a)-1   loss")
    for cfg, kw in CONFIGS.items():
        if kw is None:
            continue
        m = MWMv5(K, S=S, **kw).eval()
        with torch.no_grad():
            mean_w, sig_w, z = m.means(x)
            if m.norm_kind == "wen":
                f = wen_features(x, m.S)[0]
                ez = max((m.enc(wen_features(x[:, -w:], m.S)[0])[:, -1] - z[:, w - 1]).abs().max().item()
                         for w in range(1, K + 1))
                em = max((m.means(x[:, -w:])[0][:, -1] - mean_w[:, w - 1]).abs().max().item()
                         for w in range(1, K + 1))
            else:                                            # RevIN mixes windows by design: test the encoder only
                xn = ((x - x.mean(1, keepdim=True)) / torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5))
                f = xn.flip(1).unsqueeze(-1)
                zf = m.enc(f)
                ez = max((m.enc(f[:, :w])[:, -1] - zf[:, w - 1]).abs().max().item() for w in range(1, K + 1))
                em = float("nan")
            a = m.log_weights(z).exp()
            es = (a.sum(-1) - 1).abs().max().item()
        m.train()
        L = m.loss(x, x[:, -1] + 0.01)
        L.backward()
        print(f"{cfg:12s}  {ez:.1e}                     {em:.1e}                        {es:.1e}   {L.item():.3f}")
    # hazard prior: uniform run-length distribution when the learned logits are zero
    m = MWMv5(K, gate="hazard")
    with torch.no_grad():
        q = torch.zeros(1, K - 1) + m.h_off
        log_h, log_1mh = -F.softplus(-q), -F.softplus(q)
        cum = torch.cumsum(log_1mh, 1)
        a0 = torch.cat([log_h[:, :1], log_h[:, 1:] + cum[:, :-1], cum[:, -1:]], 1).exp()
    print(f"hazard prior with zero logits: min {a0.min():.4f} max {a0.max():.4f} (uniform = {1 / K:.4f})")


# ---------------------------------------------------------------- pilot
RESULT_COLS = ["dataset", "K", "config", "seed", "S", "train_time", "best_epoch", "epochs_run", "val_mse", "n_params",
               "val_rel1", "val_rel8", "val_rmse1", "n_val", "n_val8", "gate_entropy", "eff_window_mean",
               "eff_w_regime0", "eff_w_regime1", "auc_regime"]
_EXTRA = ["eff_w_regime0", "eff_w_regime1", "auc_regime"]


def read_results(out):
    """Read every pilot_*.csv in out. Tolerates files written before RESULT_COLS was fixed, where synthetic rows
    carry the 3 regime columns at the end and other rows do not."""
    rows = []
    for f in sorted(Path(out).glob("pilot_*.csv")):
        with open(f, newline="", encoding="utf-8") as fh:
            rd = csv.reader(fh)
            hdr = next(rd, None)
            if hdr is None:
                continue
            base = [h for h in hdr if h not in _EXTRA]
            for r in rd:
                if not r:
                    continue
                d = dict(zip(base, r[:len(base)]))
                d.update(zip(_EXTRA, r[len(base):]))
                rows.append(d)
    df = pd.DataFrame(rows).reindex(columns=RESULT_COLS)
    for c in RESULT_COLS:
        if c not in ("dataset", "config"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def main():
    out = Path(ARGS.out)
    out.mkdir(parents=True, exist_ok=True)
    datasets = ARGS.datasets.split(",")
    Ks = [int(k) for k in ARGS.K.split(",")]
    seeds = [int(s) for s in ARGS.seeds.split(",")]
    cfgs = list(CONFIGS) if ARGS.configs == "all" else ARGS.configs.split(",")
    weight = {"electricity": 6, "etth2": 3, "syn_switch": 3, "exchange": 2, "sp500": 1, "saugeen_0": 3}
    tasks = [(d, K, c, s) for d in datasets for K in Ks for c in cfgs for s in seeds]
    tasks.sort(key=lambda t: -(weight.get(t[0], 2) * t[1] * (2 if t[2] in ("lagattn", "all4") else 1)))
    mine = tasks[ARGS.worker::ARGS.n_workers]
    d = read_results(out)
    done = set(zip(d.dataset, d.K.astype(int), d.config, d.seed.astype(int))) if len(d) else set()
    path = out / f"pilot_r{ARGS.worker}.csv"
    todo = [t for t in mine if t not in done]
    print(f"worker {ARGS.worker}: {len(mine)} tasks, {len(todo)} to run", flush=True)
    for i, (name, K, cfg, seed) in enumerate(todo):
        try:
            sd = SplitData(SERIES[name][0], K)
            tr, va = sd.rows("train"), sd.rows("val")
            S = max(float(np.std(np.diff(sd.series[:sd.val_start]))), 1e-4)
            model = build_cfg(cfg, K, S)
            model, info = train_v5(model, sd.X[tr], sd.y[tr], sd.X[va], sd.y[va], lr=LR,
                                   batch_size=BATCH_SIZE[size_of(name)], epochs=EPOCHS, patience=PATIENCE, seed=seed)
            row = dict(dataset=name, K=K, config=cfg, seed=seed, S=S, **info, **evaluate(model, name, sd))
            pd.DataFrame([row]).reindex(columns=RESULT_COLS).to_csv(path, mode="a", header=not path.exists(),
                                                                    index=False)
            print(f"[{i + 1}/{len(todo)}] {name} K={K} {cfg:12s} s{seed}  valRel1 {row['val_rel1']:.4f}  "
                  f"valRel8 {row['val_rel8']:.4f}  ent {row['gate_entropy']:.2f}  {info['train_time']:.0f}s "
                  f"ep {info['epochs_run']}", flush=True)
        except Exception:
            print(f"[error] {name} K={K} {cfg} s{seed}", flush=True)
            traceback.print_exc()
            sys.stdout.flush()


if __name__ == "__main__":
    if ARGS.unit_test:
        unit_test()
    else:
        main()
