"""BackScan v6 experiments. Executed by run_v6.py after the code cells of mwm_experiments_v5.ipynb, in the same
namespace, so every v5 function, setting and results folder (results_v5) is reused. New runs are appended to the
same runs*.csv files under new method names; runs already done are skipped.

Phases (environment variable MWM_PHASES6, comma-separated, run in this order):
  e1        single-window and few-window controls on the main series
            nlinear      NLinear (last-value anchor + one linear layer)
            bs1w{w}      BackScan encoder and window-exact normalization, one window of size w (w < K);
                         with abl_last (w = K) this gives a validation-selected single window per (series, K, seed)
            bs_sub4      BackScan with a softmax over four nested windows {K/8, K/4, K/2, K} (MLF/RAVEN-type)
  e2        normalization decomposition on the main series, K in {20, 100}, hazard gate and longest window:
            n_anchor*    last-value anchor only, scale S
            n_anchstd*   anchor + prefix standard deviation (2 channels)
            n_global3*   the three channels of Eq. (4) computed from full-window statistics (not window-exact)
            abl_noH_ck   softmax gate at K = 100 with saved checkpoints (contrast for the locality check)
  e3        synthetic switching processes on independent generated paths (SYN_PATH_SEEDS), with two
            statistical controls: lagsel (lag-1 / lag-p choice by recent squared error) and msar (two-regime
            Markov-switching regression on lags 1 and p)
  e5        longest-window-only and softmax gate on the 23 extended series
  locality  inference only, from checkpoints: Proposition 3 check (out-of-window replacement) and evaluation of
            the K = 100 model on truncated inputs
  analysis  aggregation into tables/v6_*.csv (geometric means, paired block-bootstrap tests with Holm, path-level
            Wilcoxon tests for the synthetic paths, error by time since the last regime change)
Later phases: e6/analysis7 (v7), e8/analysis8 (v8), e9/analysis9 (v9_plan.md), and e10/analysis10, the case study
on two private server-workload series (v10_plan.md; run only when MWM_PRIVATE_DIR is set, see private_series.py).
"""
import statsmodels.api as sm

PHASES6 = os.environ.get("MWM_PHASES6", "e1,e2,e3,e5").split(",")
V6_SEEDS = ABL_SEEDS
NORM_WINDOWS = [20, 100] if not QUICK else WINDOWS
SYN_MP_KINDS = ["syn_switch", "syn_switch_drift"]
SYN_PATH_SEEDS = [7, 11, 13, 17, 19, 23, 29, 31, 37, 41] if not QUICK else [7, 11]
SYN_MP_SEEDS = 3 if not QUICK else 1
SYN_MP_METHODS = ["naive", "oracle", "lagsel", "msar", "patchtst", "timemixer", "proposed", "proposed_clstm",
                  "abl_last", "abl_uniform", "abl_noH", "patchtst_anc", "timemixer_anc"]
LOC_K = 100 if not QUICK else WINDOWS[-1]
LOC_KS = [1, 2, 5, 10, 20, 50] if not QUICK else [1, 2, 5, 10]
TRUNC_KS = [20, 50] if not QUICK else [5, 10]
METHOD_LR["nlinear"] = 1e-2                     # as DLinear
DETERMINISTIC |= {"lagsel", "msar"}
CKPT_METHODS |= {"abl_noH_ck"}


class NLinear(nn.Module):
    """NLinear (Zeng et al., 2023): subtract the last value, one linear layer over the window, add it back."""

    def __init__(self, K):
        super().__init__()
        self.window = K
        self.lin = nn.Linear(K, 1)

    def forward(self, x):
        x = x[:, -self.window:]
        last = x[:, -1:]
        return (self.lin(x - last) + last).squeeze(-1)


class MWMv6(MWMv5):
    """MWMv5 with three more input normalizations and a softmax gate over a fixed subset of windows.
    norm 'anchor': (r_i - r_1) / S, mean_w = r_1 + S f(z_w)                       (window-exact, 1 channel)
    norm 'anchor_std': ((r_i - r_1) / s_i, log(s_i / S)), mean_w = r_1 + s_w f(z_w)  (window-exact, 2 channels)
    norm 'global3': Eq. (4) with the mean and std of the full window; mean_w as Eq. (5)  (not window-exact)
    gate 'subset': softmax of the gate scores over windows {K//8, K//4, K//2, K}."""

    IN_CH = {"wen": 3, "revin": 1, "anchor": 1, "anchor_std": 2, "global3": 3, "wen_newest": 3}

    def __init__(self, K, norm="wen", gate="hazard", enc="lagattn", **kw):
        super().__init__(K, norm="wen" if norm in ("anchor", "anchor_std", "global3", "wen_newest") else norm,
                         gate=gate, enc=enc, **kw)
        self.norm_kind = norm
        if norm in ("anchor", "anchor_std", "global3"):
            self.enc = PrefixEncoder(self.IN_CH[norm], enc, K, hidden=kw.get("hidden", 64),
                                     n_layers=kw.get("n_layers", 2), n_heads=kw.get("n_heads", 4),
                                     d_ff=kw.get("d_ff", 128), dropout=kw.get("dropout", 0.1))
        sizes = sorted({max(1, K // 8), max(1, K // 4), max(1, K // 2), K})
        self.register_buffer("subset_mask", torch.full((K,), -1e9).index_fill_(0, torch.tensor(sizes) - 1, 0.0))

    def means(self, x):
        if self.norm_kind in ("wen", "revin"):
            return super().means(x)
        x = x[:, -self.window:]
        r = x.flip(1) if self.direction == "bwd" else x
        anchor = r[:, :1]
        rc = r - anchor
        if self.norm_kind == "wen_newest":                     # Eq. (4) in reading order, anchored at x_{t-1}
            anchor = x[:, -1:]
            rc = r - anchor
            n = torch.arange(1, r.shape[1] + 1, device=r.device, dtype=r.dtype)
            mc = torch.cumsum(rc, 1) / n
            v = (torch.cumsum(rc * rc, 1) / n - mc * mc).clamp_min(0.0)
            s = torch.sqrt(v + self.S * self.S)
            f = torch.stack([rc / s, mc / s, torch.log(s / self.S)], -1)
        elif self.norm_kind == "anchor":
            s = self.S.expand_as(rc)
            f = (rc / self.S).unsqueeze(-1)
        elif self.norm_kind == "anchor_std":
            f3, anchor, m, s = wen_features(r, self.S)
            f = f3[..., [0, 2]]
        else:                                                    # global3
            mc = rc.mean(1, keepdim=True)
            v = ((rc * rc).mean(1, keepdim=True) - mc * mc).clamp_min(0.0)
            s = torch.sqrt(v + self.S * self.S).expand_as(rc)
            mc = mc.expand_as(rc)
            f = torch.stack([rc / s, mc / s, torch.log(s / self.S)], -1)
        z = self.enc(f)
        o = self.mu(z).squeeze(-1)
        if self.norm_kind in ("global3", "wen_newest"):
            b = torch.sigmoid(self.beta(z).squeeze(-1))
            mean_w = anchor + b * mc + s * o
        else:
            mean_w = anchor + s * o
        sig_w = (F.softplus(self.sig(z).squeeze(-1)) + 1e-3) * s if self.loss_kind == "mix" else None
        return mean_w, sig_w, z

    def log_weights(self, z):
        if self.gate != "subset":
            return super().log_weights(z)
        q = self.v2(F.relu(self.v1(z))).squeeze(-1)
        return torch.log_softmax(q + self.subset_mask[: z.shape[1]], -1)


class AnchorNorm(nn.Module):
    """RevIN with the window mean replaced by the newest value: x -> (x - x_{t-1}) / sd(x), y -> y sd(x) + x_{t-1}."""

    def __init__(self, model):
        super().__init__()
        self.model, self.window = model, model.window

    def forward(self, x):
        x = x[:, -self.window:]
        last = x[:, -1:]
        sd = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5)
        return self.model((x - last) / sd) * sd.squeeze(1) + last.squeeze(1)


class TimeMixerAnc(TimeMixer):
    """TimeMixer with its instance normalization centred on the newest value instead of the window mean."""

    def forward(self, x):
        x = x[:, -self.window:]
        mu = x[:, -1:]
        sd = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5)
        xs = [(x - mu) / sd]
        for _ in self.lens[1:]:
            xs.append(F.avg_pool1d(xs[-1].unsqueeze(1), 2, 2).squeeze(1))
        zs = [self.embed(v.unsqueeze(-1)) for v in xs]
        for blk in self.blocks:
            zs = blk(zs)
        y = sum(self.proj(p(z.transpose(1, 2)).transpose(1, 2)).reshape(-1) for p, z in zip(self.pred, zs))
        return y * sd.squeeze(1) + mu.squeeze(1)


V6_VARIANTS = {"bs_sub4": dict(gate="subset"),
               "n_anchor": dict(norm="anchor"), "n_anchor_last": dict(norm="anchor", gate="last"),
               "n_anchstd": dict(norm="anchor_std"), "n_anchstd_last": dict(norm="anchor_std", gate="last"),
               "n_global3": dict(norm="global3"), "n_global3_last": dict(norm="global3", gate="last"),
               "abl_noH_ck": dict(gate="softmax"),
               "proposed_clstm_big": dict(enc="clstm", hidden=132),      # about 75 k parameters, as BackScan
               "abl_fwd_anc": dict(direction="fwd", norm="wen_newest")}
NEW_METHOD_LR["timemixer_anc"] = method_lr("timemixer")
METHOD_LR["patchtst_anc"] = method_lr("patchtst")
_build_model_v5 = build_model


def build_model(method, K):
    if method == "nlinear":
        return NLinear(K)
    m = re.fullmatch(r"bs1w(\d+)", method)
    if m:
        return MWMv6(int(m.group(1)), gate="last", **V5)
    if method in V6_VARIANTS:
        kw = dict(V5)
        kw.update(V6_VARIANTS[method])
        return MWMv6(K, **kw)
    if method == "patchtst_anc":
        return AnchorNorm(PatchTST(K))
    if method == "timemixer_anc":
        return TimeMixerAnc(K, **TIMEMIXER)
    if method == "nhits_anc":
        return AnchorNorm(NHiTS(K))
    if method == "clstm_anc":
        return AnchorNorm(CLSTM(K))
    return _build_model_v5(method, K)


# ---------------- v8: the last-value anchor in three more baselines ----------------
class CycleNetAnc(CycleNet):
    """CycleNet with its instance normalization centred on the newest value instead of the window mean."""

    def forward(self, x):
        if x.shape[1] == self.window + 1:
            ph, x = x[:, -1].round().long(), x[:, :-1]
        else:
            ph, x = torch.zeros(len(x), dtype=torch.long, device=x.device), x[:, -self.window:]
        mu = x[:, -1:]
        sd = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5)
        L = x.shape[1]
        idx = (ph[:, None] + torch.arange(L, device=x.device)) % self.W
        y = self.backbone((x - mu) / sd - self.Q[idx]).squeeze(-1) + self.Q[(ph + L) % self.W]
        return y * sd.squeeze(1) + mu.squeeze(1)


METHOD_LR["nhits_anc"] = method_lr("nhits")
METHOD_LR["clstm_anc"] = method_lr("clstm_revin")
NEW_METHOD_LR["cyclenet_anc"] = method_lr("cyclenet")


def cyclenet_anc_run(ctx, method, seed):
    """As cyclenet_run of the v5 notebook, with CycleNetAnc."""
    sd = ctx.sd
    W = select_cycle(sd.series[:sd.val_start])
    aug = lambda X, start: np.column_stack([X, start % W]).astype(np.float32)
    model, info = train_model(CycleNetAnc(ctx.K, W), aug(sd.X[ctx.tr], ctx.tr), sd.y[ctx.tr], aug(sd.X[ctx.va], ctx.va),
                              sd.y[ctx.va], lr=method_lr(method), batch_size=ctx.bs, epochs=EPOCHS,
                              patience=PATIENCE, seed=seed)
    window, preds = np.array(ctx.Xte, dtype=np.float32, copy=True), []
    for s_ in range(ctx.hmax):
        p = predict(model, aug(window, ctx.te + s_)).astype(np.float32)
        preds.append(p)
        window = np.concatenate([window[:, 1:], p[:, None]], axis=1)
    return np.stack(preds, axis=1), info, f"cycle={W}"


# ---------------- statistical controls for the synthetic paths ----------------
STAT_CACHE = {}


def _lag_p(y, val_start, K):
    d = np.diff(y[:val_start])
    d = d - d.mean()
    return max(range(2, K - 3), key=lambda j: float(d[j:] @ d[:-j]))


def lagsel_forecast(sd, K, va_t, te_t):
    """Lag-1 or lag-p persistence, whichever had the smaller squared error over the last m observations.
    p: largest autocovariance of training first differences, 2 <= p <= K - 4; m chosen on validation, p + m <= K."""
    y = sd.series
    p = _lag_p(y, sd.val_start, K)

    def pred(t, m):
        past = t[:, None] - np.arange(1, m + 1)
        l1 = ((y[past] - y[past - 1]) ** 2).sum(1)
        lp = ((y[past] - y[past - p]) ** 2).sum(1)
        return y[t - np.where(lp < l1, p, 1)]
    grid = [m for m in (4, 8, 16, 32, 64) if p + m <= K]
    m = min(grid, key=lambda m: float(np.mean((pred(va_t, m) - y[va_t]) ** 2)))
    return pred(te_t, m), f"p={p} m={m}"


def msar_forecast(sd, K, va_t, te_t):
    """Two-regime Markov-switching regression y_t = c_s + a_s y_{t-1} + b_s y_{t-p} + e_s, fitted on the training
    period; one-step forecasts weight the regime means by P(s_t | y_1..y_{t-1}) under the fitted parameters."""
    y = sd.series
    p = _lag_p(y, sd.val_start, max(K, 20))
    key = (sd.val_start, len(y), p, float(y[:50].sum()))
    if key not in STAT_CACHE:
        t_all = np.arange(p, len(y))
        X = np.column_stack([y[t_all - 1], y[t_all - p]])
        tr = t_all < sd.val_start
        res = None
        for start in range(3):                               # a few starts; keep the best likelihood
            np.random.seed(start)
            try:
                r_ = sm.tsa.MarkovRegression(y[t_all][tr], k_regimes=2, exog=X[tr], switching_variance=True).fit(
                    disp=False, search_reps=10 if start else 0, maxiter=200)
                if res is None or r_.llf > res.llf:
                    res = r_
            except Exception:
                traceback.print_exc()
        full = sm.tsa.MarkovRegression(y[t_all], k_regimes=2, exog=X, switching_variance=True)
        f = full.filter(res.params)
        yhat = np.full(len(y), np.nan)
        yhat[t_all] = f.predict(probabilities="predicted")
        STAT_CACHE[key] = (yhat, f"p={p} llf={res.llf:.1f}")
    yhat, note = STAT_CACHE[key]
    return yhat[te_t], note


_run_method_v5 = run_method


def run_method(ctx, method, seed, phase):
    if method == "cyclenet_anc":
        if not mine() or (ctx.name, ctx.K, method, seed) in DONE:
            return
        Ps, info, note = cyclenet_anc_run(ctx, method, seed)
        r = save_run(ctx, method, seed, ctx.sd.scaler.inverse(Ps.astype(np.float64)), info, phase, note)
        print(f"  [{phase}] {ctx.name} K={ctx.K} {method:20s} seed {seed}  RMSE(h=1) {r:.5g}  "
              f"time {info.get('train_time', 0):7.1f}s  {note}", flush=True)
        return
    if method not in ("lagsel", "msar"):
        return _run_method_v5(ctx, method, seed, phase)
    if not mine() or (ctx.name, ctx.K, method, seed) in DONE:
        return
    sd = ctx.sd
    t0 = time.perf_counter()
    fn = lagsel_forecast if method == "lagsel" else msar_forecast
    p1, note = fn(sd, ctx.K, sd.target_idx[ctx.va], sd.target_idx[ctx.te])
    P = np.full((len(ctx.te), ctx.hmax), np.nan)
    P[:, 0] = sd.scaler.inverse(np.asarray(p1, np.float64))
    r = save_run(ctx, method, seed, P, {"train_time": time.perf_counter() - t0}, phase, note)
    print(f"  [{phase}] {ctx.name} K={ctx.K} {method:20s} seed {seed}  RMSE(h=1) {r:.5g}  {note}", flush=True)


# ---------------- synthetic paths ----------------
def register_synthetic_paths():
    for kind in SYN_MP_KINDS:
        for ps in SYN_PATH_SEEDS:
            name = f"{kind}_p{ps}"
            cache = DATA_DIR / f"{name}_L{SYN_LEN}.csv"
            if not cache.exists():
                y, reg, orc = make_synthetic(kind, SYN_LEN, seed=ps)
                pd.DataFrame({"date": pd.NaT, "value": y, "regime": reg, "oracle": orc}).to_csv(cache, index=False)
            df = pd.read_csv(cache)
            SERIES[name] = (df["value"].to_numpy(float), None)
            SYN_META[name] = dict(regime=df["regime"].to_numpy(), oracle=df["oracle"].to_numpy())
            DATASET_INFO[name] = dict(DATASET_INFO[kind], path_seed=ps)


def syn_path_names():
    return [f"{k}_p{ps}" for ps in SYN_PATH_SEEDS for k in SYN_MP_KINDS]


# ---------------- phases ----------------
def phase_e1():
    run_grid(MAIN_DATASETS, WINDOWS, ["nlinear", "bs_sub4"], V6_SEEDS, "v6_e1")
    for name in MAIN_DATASETS:
        if name not in SERIES:
            continue
        for K in WINDOWS:
            ctx = make_ctx(name, K)
            for w in FIXED_W_GRID:
                if w >= K:
                    continue
                for seed in range(V6_SEEDS):
                    try:
                        run_method(ctx, f"bs1w{w}", seed, "v6_e1")
                    except Exception:
                        print(f"[error] {name} K={K} bs1w{w} seed {seed}")
                        traceback.print_exc()


NORM_METHODS = ["n_anchor", "n_anchor_last", "n_anchstd", "n_anchstd_last", "n_global3", "n_global3_last"]


def phase_e2():
    run_grid(MAIN_DATASETS, NORM_WINDOWS, NORM_METHODS, V6_SEEDS, "v6_e2")
    run_grid(MAIN_DATASETS, [LOC_K], ["abl_noH_ck"], V6_SEEDS, "v6_e2")


def phase_e3():
    register_synthetic_paths()
    run_grid(syn_path_names(), WINDOWS, SYN_MP_METHODS, SYN_MP_SEEDS, "v6_e3")


def phase_e5():
    run_grid(EXT_DATASETS, EXT_WINDOWS, ["abl_last", "abl_noH"], EXT_SEEDS, "v6_e5")


E6_MAIN_NEW = ["patchtst_anc", "timemixer_anc", "proposed_clstm_big", "abl_fwd_anc"]


def phase_e6():
    run_grid(MAIN_DATASETS, WINDOWS, E6_MAIN_NEW, V6_SEEDS, "v7_e6")
    run_grid(EXT_DATASETS, EXT_WINDOWS, ["patchtst_anc", "timemixer_anc"], EXT_SEEDS, "v7_e6")


E8_NEW = ["nhits_anc", "clstm_anc", "cyclenet_anc"]
ANC_PAIRS = [("patchtst_anc", "patchtst"), ("timemixer_anc", "timemixer"), ("nhits_anc", "nhits"),
             ("clstm_anc", "clstm_revin"), ("cyclenet_anc", "cyclenet")]


def phase_e8():
    run_grid(MAIN_DATASETS, WINDOWS, E8_NEW, V6_SEEDS, "v8_e8")
    run_grid(EXT_DATASETS, EXT_WINDOWS, E8_NEW, EXT_SEEDS, "v8_e8")


@torch.no_grad()
def _forecast_parts(model, X):
    mean_w, _, z = model.means(_tensor(X))
    a = model.log_weights(z).exp()
    return mean_w, a, (a * mean_w).sum(-1)


@torch.no_grad()
def _truncated_forecast(model, X):
    """K-trained hazard model applied to the k newest values: weights a_w (w < k) as trained, residual mass to w = k."""
    mean_w, _, z = model.means(_tensor(X))
    k = z.shape[1]
    q = model.v2(F.relu(model.v1(z))).squeeze(-1)[:, :k - 1] + model.h_off[:k - 1]
    log_h, log_1mh = -F.softplus(-q), -F.softplus(q)
    cum = torch.cumsum(log_1mh, 1)
    log_a = torch.cat([log_h[:, :1], log_h[:, 1:] + cum[:, :-1], cum[:, -1:]], 1)
    return (log_a.exp() * mean_w).sum(-1)


def phase_locality():
    """Run in one process after the training phases. Writes tables/locality.csv and tables/truncation.csv."""
    loc_rows, tr_rows = [], []
    for name in MAIN_DATASETS:
        if name not in SERIES:
            continue
        sd = SplitData(SERIES[name][0], LOC_K)
        te = sd.rows("test")
        X = sd.X[te].astype(np.float32)
        y = sd.series_raw[sd.target_idx[te]]
        naive = sd.scaler.inverse(X[:, -1].astype(np.float64))
        rm_naive = rmse(y, naive)
        rng_scale = float(sd.scaler.inverse(np.array([1.0]))[0] - sd.scaler.inverse(np.array([0.0]))[0])
        for method in ("proposed", "abl_noH_ck"):
            for seed in range(V6_SEEDS):
                ck = CKPT_DIR / name / f"K{LOC_K}" / f"{method}_s{seed}.pt"
                if not ck.exists():
                    continue
                model = build_model(method, LOC_K)
                model.load_state_dict(torch.load(ck, map_location="cpu"))
                model.to(DEVICE).eval()
                mw, a, f0 = _forecast_parts(model, X)
                rng = np.random.default_rng(1000 + seed)
                for k in LOC_KS:
                    alt = X[rng.permutation(len(X))]
                    Xp = X.copy()
                    cut = LOC_K - k                                    # columns 0..cut-1 are older than the k newest
                    Xp[:, :cut] = alt[:, :cut] + (X[:, cut - 1] - alt[:, cut - 1])[:, None]
                    mw2, a2, f1 = _forecast_parts(model, Xp)
                    R = (1 - a[:, :k].sum(1))
                    R2 = (1 - a2[:, :k].sum(1))
                    U = torch.maximum(mw[:, k:].max(1).values, mw2[:, k:].max(1).values)
                    L = torch.minimum(mw[:, k:].min(1).values, mw2[:, k:].min(1).values)
                    bound = torch.maximum(R, R2) * (U - L)
                    d = (f0 - f1).abs()
                    loc_rows.append(dict(
                        dataset=name, K=LOC_K, method=method, seed=seed, k=k,
                        R_median=float(R.median()), R_mean=float(R.mean()),
                        weight_diff_max=float((a[:, :k] - a2[:, :k]).abs().max()),
                        mean_diff_max=float((mw[:, :k] - mw2[:, :k]).abs().max()),
                        delta_median_rel=float(d.median()) * rng_scale / rm_naive,
                        delta_p95_rel=float(d.quantile(0.95)) * rng_scale / rm_naive,
                        bound_median_rel=float(bound.median()) * rng_scale / rm_naive,
                        frac_violation=float((d > bound + 1e-5).float().mean())))
                if method == "proposed":
                    for k in TRUNC_KS:
                        ft = _truncated_forecast(model, X[:, -k:]).cpu().numpy()
                        pt = sd.scaler.inverse(ft.astype(np.float64))
                        tr_rows.append(dict(dataset=name, K=LOC_K, k=k, seed=seed, rel_rmse=rmse(y, pt) / rm_naive,
                                            rel_rmse_full=rmse(y, sd.scaler.inverse(f0.cpu().numpy().astype(np.float64)))
                                            / rm_naive))
                print(f"  [locality] {name} {method} seed {seed} done", flush=True)
    pd.DataFrame(loc_rows).to_csv(TAB_DIR / "locality.csv", index=False)
    pd.DataFrame(tr_rows).to_csv(TAB_DIR / "truncation.csv", index=False)
    print(f"[locality] {len(loc_rows)} rows -> {TAB_DIR / 'locality.csv'}; {len(tr_rows)} rows -> truncation.csv")


# ---------------- aggregation (phase "analysis", one process, after all runs) ----------------
E1_METHODS = ["abl_last", "bs1w_valsel", "bs_sub4", "nlinear", "abl_noH", "abl_uniform"]
E2_METHODS = NORM_METHODS + ["abl_last"]


def _all_runs():
    R = pd.concat([pd.read_csv(f) for f in all_runs_files()], ignore_index=True)
    R = R.dropna(subset=["dataset", "K", "method", "seed", "horizon"])
    for c in ("K", "seed", "horizon"):
        R[c] = R[c].astype(int)
    R = R.drop_duplicates(["dataset", "K", "method", "seed", "horizon"], keep="last")
    nv = R[R.method == "naive"][["dataset", "K", "horizon", "RMSE"]].rename(columns={"RMSE": "naive_RMSE"})
    R = R.merge(nv.drop_duplicates(["dataset", "K", "horizon"]), on=["dataset", "K", "horizon"], how="left")
    R["RelRMSE"] = R.RMSE / R.naive_RMSE
    return R


def _valsel(R):
    """Single BackScan window chosen per (series, K, seed) by validation MSE among bs1w{w} (w < K) and abl_last."""
    c = R[(R.horizon == 1) & (R.method.str.fullmatch(r"bs1w\d+") | (R.method == "abl_last"))]
    pick = c.loc[c.groupby(["dataset", "K", "seed"]).val_mse.idxmin()]
    sel = {(r.dataset, r.K, r.seed): r.method for r in pick.itertuples()}
    rows = R[R.set_index(["dataset", "K", "seed", "method"]).index.isin(
        [(d, k, s, m) for (d, k, s), m in sel.items()])].copy()
    rows["note"] = rows.method
    rows["method"] = "bs1w_valsel"
    return pd.concat([R, rows], ignore_index=True), sel


def _losses(ds, K, method, sel, h=1):
    pdir = PRED_DIR / ds / f"K{K}"
    tf = pdir / "truth.npz"
    if not tf.exists():
        return None, None
    Y = np.load(tf)["Y"][:, h - 1]
    out = {}
    if method == "bs1w_valsel":
        for (d, k, s), m in sel.items():
            f = pdir / f"{m}_s{s}.npz"
            if d == ds and k == K and f.exists():
                out[s] = (Y - np.load(f)["P"][:, h - 1]) ** 2
    else:
        for f in pdir.glob(f"{method}_s*.npz"):
            mm = re.fullmatch(rf"{re.escape(method)}_s(\d+)\.npz", f.name)
            if mm:
                out[int(mm.group(1))] = (Y - np.load(f)["P"][:, h - 1]) ** 2
    return out, Y


def _test(ds, K, A, B, sel):
    la, _ = _losses(ds, K, A, sel)
    lb, _ = _losses(ds, K, B, sel)
    if not la or not lb:
        return None
    common = sorted(set(la) & set(lb)) if len(la) > 1 and len(lb) > 1 else None
    LA = np.stack([la[s] for s in (common or sorted(la))])
    LB = np.stack([lb[s] for s in (common or sorted(lb))])
    ok = ~np.isnan(LA).any(0) & ~np.isnan(LB).any(0)
    if ok.sum() < 30:
        return None
    mean, lo, hi, p, b = block_bootstrap(LA[:, ok], LB[:, ok], 1)
    rel = mean / LB[:, ok].mean()
    return dict(dataset=ds, K=K, A=A, B=B, seeds=len(common) if common else min(len(LA), len(LB)), n_eff=int(ok.sum()),
                mean_loss_diff=mean, ci_lo=lo, ci_hi=hi, rel_mse_diff=rel, p_boot=p)


def _family_tests(datasets, Ks, methods, sel):
    rows = []
    for ds in datasets:
        for K in Ks:
            fam = [t for t in (_test(ds, K, "proposed", B, sel) for B in methods) if t]
            for t, a in zip(fam, holm([t["p_boot"] for t in fam])):
                t["p_holm"] = a
                t["verdict"] = "better" if a < ALPHA and t["mean_loss_diff"] < 0 else (
                    "worse" if a < ALPHA else "n.s.")
                rows.append(t)
    return pd.DataFrame(rows)


def _gm_table(R, datasets, Ks, methods, T, name):
    d = R[(R.horizon == 1) & R.dataset.isin(datasets) & R.K.isin(Ks) & R.method.isin(methods + ["proposed"])]
    m = d.groupby(["K", "dataset", "method"]).RelRMSE.mean().unstack("method")
    rows = []
    for K in Ks:
        mk = m.loc[K] if K in m.index.get_level_values(0) else None
        if mk is None:
            continue
        for meth in ["proposed"] + methods:
            if meth not in mk or mk[meth].isna().any() or len(mk) < len(datasets):
                continue
            row = dict(K=K, method=meth, gm=float(np.exp(np.log(mk[meth]).mean())))
            if meth != "proposed" and len(T):
                t = T[(T.K == K) & (T.B == meth)]
                row.update(better=int((t.verdict == "better").sum()), ns=int((t.verdict == "n.s.").sum()),
                           worse=int((t.verdict == "worse").sum()))
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TAB_DIR / f"{name}.csv", index=False)
    print(f"\n{name}\n" + out.round(4).to_string(index=False))
    return out


def _since_change(reg, t):
    ch = np.flatnonzero(np.diff(reg)) + 1
    last = np.searchsorted(ch, t, side="right") - 1
    return np.where(last >= 0, t - ch[np.maximum(last, 0)] + 1, t + 1)


def phase_analysis():
    R, sel = _valsel(_all_runs())
    pd.DataFrame([dict(dataset=d, K=k, seed=s, method=m) for (d, k, s), m in sel.items()]).to_csv(
        TAB_DIR / "v6_bs1w_valsel_choices.csv", index=False)
    # E1, E2 on the main series
    T1 = _family_tests(MAIN_DATASETS, WINDOWS, E1_METHODS, sel)
    T2 = _family_tests(MAIN_DATASETS, NORM_WINDOWS, E2_METHODS, sel)
    pd.concat([T1.assign(exp="e1"), T2.assign(exp="e2")]).to_csv(TAB_DIR / "v6_stat_tests.csv", index=False)
    _gm_table(R, MAIN_DATASETS, WINDOWS, E1_METHODS, T1, "v6_e1_main")
    _gm_table(R, MAIN_DATASETS, NORM_WINDOWS, E2_METHODS, T2, "v6_e2_norm")
    # E5 on the extended series
    T5 = _family_tests(EXT_DATASETS, EXT_WINDOWS, ["abl_last", "abl_noH"], sel)
    T5.to_csv(TAB_DIR / "v6_e5_stat_tests.csv", index=False)
    _gm_table(R, EXT_DATASETS, EXT_WINDOWS, ["abl_last", "abl_noH"], T5, "v6_e5_extended")
    # E3 synthetic paths: path is the unit
    register_synthetic_paths()
    names = syn_path_names()
    d = R[(R.horizon == 1) & R.dataset.isin(names) & R.method.isin(SYN_MP_METHODS)].copy()
    d["kind"] = d.dataset.str.replace(r"_p\d+$", "", regex=True)
    d["path"] = d.dataset.str.extract(r"_p(\d+)$", expand=False).astype(int)
    per_path = d.groupby(["kind", "path", "K", "method"]).RelRMSE.mean().reset_index()
    per_path.to_csv(TAB_DIR / "v6_e3_paths.csv", index=False)
    rows = []
    for (kind, K), g in per_path.groupby(["kind", "K"]):
        w = g.pivot(index="path", columns="method", values="RelRMSE")
        if "proposed" not in w:
            continue
        ps, res = [], []
        for meth in [c for c in w.columns if c != "proposed"]:
            x = w[["proposed", meth]].dropna()
            lr = np.log(x.proposed / x[meth])
            p = stats.wilcoxon(lr).pvalue if len(x) >= 5 and (lr != 0).any() else np.nan
            res.append(dict(kind=kind, K=K, method=meth, n_paths=len(x), relrmse_mean=float(x[meth].mean()),
                            relrmse_sd=float(x[meth].std()), backscan_mean=float(x.proposed.mean()),
                            mean_log_ratio=float(lr.mean()), paths_backscan_better=int((lr < 0).sum()),
                            p_wilcoxon=p))
            ps.append(p)
        for r_, a in zip(res, holm(ps)):
            r_["p_holm"] = a
            rows.append(r_)
    S3 = pd.DataFrame(rows)
    S3.to_csv(TAB_DIR / "v6_e3_summary.csv", index=False)
    print("\nv6_e3_summary\n" + S3.round(4).to_string(index=False))
    # E3 error by time since the last regime change (1-16, 17-50, 51+ steps)
    bins = [(1, 16), (17, 50), (51, 10**9)]
    rows = []
    for name in names:
        reg = SYN_META[name]["regime"]
        for K in WINDOWS:
            pdir = PRED_DIR / name / f"K{K}"
            if not (pdir / "truth.npz").exists():
                continue
            tz = np.load(pdir / "truth.npz")
            Y, tidx = tz["Y"][:, 0], tz["target_idx"]
            since = _since_change(reg, tidx)
            for meth in SYN_MP_METHODS:
                errs = []
                for f in pdir.glob(f"{meth}_s*.npz"):
                    if re.fullmatch(rf"{re.escape(meth)}_s\d+\.npz", f.name):
                        errs.append((Y - np.load(f)["P"][:, 0]) ** 2)
                if not errs:
                    continue
                e = np.mean(errs, 0)
                for lo, hi in bins:
                    mk = (since >= lo) & (since <= hi)
                    rows.append(dict(dataset=name, K=K, method=meth, bin=f"{lo}-{hi if hi < 10**9 else 'end'}",
                                     n=int(mk.sum()), mse=float(e[mk].mean()) if mk.any() else np.nan))
    B = pd.DataFrame(rows)
    if len(B):
        nv = B[B.method == "naive"][["dataset", "K", "bin", "mse"]].rename(columns={"mse": "naive_mse"})
        B = B.merge(nv, on=["dataset", "K", "bin"])
        B["rel_rmse"] = np.sqrt(B.mse / B.naive_mse)
        B["kind"] = B.dataset.str.replace(r"_p\d+$", "", regex=True)
        Bs = B.groupby(["kind", "K", "bin", "method"]).rel_rmse.mean().unstack("method")
        Bs.to_csv(TAB_DIR / "v6_e3_postswitch.csv")
        print("\nv6_e3_postswitch\n" + Bs.round(3).to_string())
    # locality and truncation
    for f in ("locality", "truncation"):
        p = TAB_DIR / f"{f}.csv"
        if p.exists():
            L = pd.read_csv(p)
            if f == "locality":
                Ls = L.groupby(["method", "k"]).agg(R_median=("R_median", "median"), weight_diff_max=("weight_diff_max", "max"),
                                                  delta_median_rel=("delta_median_rel", "median"),
                                                  bound_median_rel=("bound_median_rel", "median"),
                                                  frac_violation=("frac_violation", "mean"))
            else:
                Ls = L.groupby(["dataset", "k"])[["rel_rmse", "rel_rmse_full"]].mean()
            Ls.to_csv(TAB_DIR / f"v6_{f}_summary.csv")
            print(f"\nv6_{f}_summary\n" + Ls.round(4).to_string())


E6_COMPARE = ["patchtst", "patchtst_anc", "timemixer", "timemixer_anc", "proposed_clstm", "proposed_clstm_big",
              "abl_fwd", "abl_fwd_anc"]


def phase_analysis7():
    """Tables for the extra controls: BackScan against anchored baselines, the size-matched C-LSTM and forward
    reading with the last-value anchor (main series), anchored against original baselines (main and extended)."""
    R, sel = _valsel(_all_runs())
    T = _family_tests(MAIN_DATASETS, WINDOWS, E6_COMPARE, sel)
    T.to_csv(TAB_DIR / "v7_stat_tests_main.csv", index=False)
    _gm_table(R, MAIN_DATASETS, WINDOWS, E6_COMPARE, T, "v7_main")
    TX = _family_tests(EXT_DATASETS, EXT_WINDOWS, ["patchtst", "patchtst_anc", "timemixer", "timemixer_anc"], sel)
    TX.to_csv(TAB_DIR / "v7_stat_tests_extended.csv", index=False)
    _gm_table(R, EXT_DATASETS, EXT_WINDOWS, ["patchtst", "patchtst_anc", "timemixer", "timemixer_anc"], TX, "v7_extended")
    rows = []
    for group, dsets, Ks in (("main", MAIN_DATASETS, WINDOWS), ("extended", EXT_DATASETS, EXT_WINDOWS)):
        for ds in dsets:
            for K in Ks:
                fam = [t for t in (_test(ds, K, a, b, sel) for a, b in (("patchtst_anc", "patchtst"),
                                                                        ("timemixer_anc", "timemixer"))) if t]
                for t, adj in zip(fam, holm([t["p_boot"] for t in fam])):
                    t.update(group=group, p_holm=adj, verdict="anchored better" if adj < ALPHA and t["mean_loss_diff"] < 0
                             else ("anchored worse" if adj < ALPHA else "n.s."))
                    rows.append(t)
    A = pd.DataFrame(rows)
    A.to_csv(TAB_DIR / "v7_anchor_vs_original.csv", index=False)
    if len(A):
        print("\nv7_anchor_vs_original\n" + A.groupby(["group", "A", "verdict"]).size().unstack(fill_value=0).to_string())
    phase_analysis()                                        # refreshes the v6 tables, E3 summary now with abl_noH


def phase_analysis8():
    """The last-value anchor in five baselines: anchored against original (Holm within each series and K over the
    five pairs), and BackScan against every anchored and original baseline (main and extended)."""
    R, sel = _valsel(_all_runs())
    meths = [m for pair in ANC_PAIRS for m in pair]
    for group, dsets, Ks in (("main", MAIN_DATASETS, WINDOWS), ("extended", EXT_DATASETS, EXT_WINDOWS)):
        T = _family_tests(dsets, Ks, meths, sel)
        T.to_csv(TAB_DIR / f"v8_stat_tests_{group}.csv", index=False)
        _gm_table(R, dsets, Ks, meths, T, f"v8_{group}")
    rows = []
    for group, dsets, Ks in (("main", MAIN_DATASETS, WINDOWS), ("extended", EXT_DATASETS, EXT_WINDOWS)):
        for ds in dsets:
            for K in Ks:
                fam = [t for t in (_test(ds, K, a, b, sel) for a, b in ANC_PAIRS) if t]
                for t, adj in zip(fam, holm([t["p_boot"] for t in fam])):
                    t.update(group=group, p_holm=adj, verdict="anchored better" if adj < ALPHA and t["mean_loss_diff"] < 0
                             else ("anchored worse" if adj < ALPHA else "n.s."))
                    rows.append(t)
    A = pd.DataFrame(rows)
    A.to_csv(TAB_DIR / "v8_anchor_vs_original.csv", index=False)
    if len(A):
        print("\nv8_anchor_vs_original\n" + A.groupby(["group", "A", "K", "verdict"]).size().unstack(fill_value=0).to_string())


def _v6_checks():
    """Numerical checks of Propositions 1-3 for the v6 variants (CPU, random weights)."""
    torch.manual_seed(0)
    x = torch.rand(8, 40)
    with torch.no_grad():
        for meth in ["proposed", "n_anchor", "n_anchstd", "bs_sub4"]:
            m = build_model(meth, 40).set_scale(0.05).eval()
            mean_w, _, z = m.means(x)
            e1 = max((m.means(x[:, -w:])[0][:, -1] - mean_w[:, w - 1]).abs().max().item() for w in range(1, 41))
            print(f"[v6 check] {meth}: window-wise means vs one pass, max |diff| = {e1:.1e}")
        m = build_model("n_global3", 40).set_scale(0.05).eval()
        x2 = x.clone()
        x2[:, :10] += 1.0
        e = (m.means(x)[0][:, :20] - m.means(x2)[0][:, :20]).abs().max().item()
        print(f"[v6 check] n_global3 is not window-exact: change of short-window means = {e:.2e} (expected > 0)")
        for meth in ["proposed", "abl_noH_ck"]:
            m = build_model(meth, 40).set_scale(0.05).eval()
            a1 = m.log_weights(m.means(x)[2]).exp()
            a2 = m.log_weights(m.means(x2)[2]).exp()
            print(f"[v6 check] {meth}: weights of windows <= 30 after changing the 10 oldest values, "
                  f"max |diff| = {(a1[:, :30] - a2[:, :30]).abs().max().item():.1e}")
        m = build_model("bs_sub4", 40).eval()
        a = m.log_weights(m.means(x)[2]).exp()
        print(f"[v6 check] bs_sub4 windows with weight > 0: {(a[0] > 1e-6).nonzero().flatten().add(1).tolist()}")
        print(f"[v6 check] nlinear output shape {tuple(NLinear(40)(x).shape)}; bs1w5 window {build_model('bs1w5', 40).window}")
        for meth in ["patchtst_anc", "timemixer_anc", "proposed_clstm_big", "abl_fwd_anc"]:
            m = build_model(meth, 40).eval()
            if isinstance(m, MWMv5):
                m.set_scale(0.05)
            n = sum(p.numel() for p in m.parameters())
            print(f"[v7 check] {meth}: output {tuple(m(x).shape)}, parameters {n}")
        m = build_model("patchtst_anc", 40).eval()
        print(f"[v7 check] patchtst_anc shift equivariance |f(x+1)-f(x)-1| = {(m(x + 1) - m(x) - 1).abs().max().item():.1e}")
        for meth in ["nhits_anc", "clstm_anc"]:
            m = build_model(meth, 40).eval()
            n = sum(p.numel() for p in m.parameters())
            print(f"[v8 check] {meth}: output {tuple(m(x).shape)}, parameters {n}, "
                  f"shift equivariance {(m(x + 1) - m(x) - 1).abs().max().item():.1e}")
        m, xp = CycleNetAnc(40, 24).eval(), torch.cat([x, torch.full((8, 1), 3.0)], 1)
        xs = xp.clone()
        xs[:, :-1] += 1
        print(f"[v8 check] cyclenet_anc: output {tuple(m(xp).shape)}, parameters {sum(p.numel() for p in m.parameters())}, "
              f"shift equivariance {(m(xs) - m(xp) - 1).abs().max().item():.1e}")


_v6_checks()
PHASE_FN6 = {"e1": phase_e1, "e2": phase_e2, "e3": phase_e3, "e5": phase_e5, "locality": phase_locality,
             "analysis": phase_analysis, "e6": phase_e6, "analysis7": phase_analysis7, "e8": phase_e8,
             "analysis8": phase_analysis8}
# ---------------- v9: separate the centre from RevIN's affine parameters (plan: v9_plan.md) ----------------
class MeanNorm(nn.Module):
    """RevIN without affine parameters: x -> (x - mean(x)) / sd(x), y -> y sd(x) + mean(x)."""

    def __init__(self, model):
        super().__init__()
        self.model, self.window = model, model.window

    def forward(self, x):
        x = x[:, -self.window:]
        mu = x.mean(1, keepdim=True)
        sd = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5)
        return self.model((x - mu) / sd) * sd.squeeze(1) + mu.squeeze(1)


E9_NEW = ["patchtst_meannoaff", "nhits_meannoaff", "clstm_meannoaff"]
E9_TRIPLES = [("patchtst", "patchtst_meannoaff", "patchtst_anc"), ("nhits", "nhits_meannoaff", "nhits_anc"),
              ("clstm_revin", "clstm_meannoaff", "clstm_anc")]
METHOD_LR["patchtst_meannoaff"] = method_lr("patchtst")
METHOD_LR["nhits_meannoaff"] = method_lr("nhits")
METHOD_LR["clstm_meannoaff"] = method_lr("clstm_revin")
_build_model_v8 = build_model


def build_model(method, K):
    if method == "patchtst_meannoaff":
        return MeanNorm(PatchTST(K))
    if method == "nhits_meannoaff":
        return MeanNorm(NHiTS(K))
    if method == "clstm_meannoaff":
        return MeanNorm(CLSTM(K))
    return _build_model_v8(method, K)


def phase_e9():
    run_grid(MAIN_DATASETS, WINDOWS, E9_NEW, V6_SEEDS, "v9_e9")
    run_grid(EXT_DATASETS, EXT_WINDOWS, E9_NEW, EXT_SEEDS, "v9_e9")


def phase_analysis9():
    """Affine contrast (mean centre without against with affine parameters) and centre contrast (last value against
    mean, both without affine parameters); Holm within each series and K over the three architectures."""
    R, sel = _valsel(_all_runs())
    meths = [m for tr in E9_TRIPLES for m in tr]
    rows = []
    for group, dsets, Ks in (("main", MAIN_DATASETS, WINDOWS), ("extended", EXT_DATASETS, EXT_WINDOWS)):
        _gm_table(R, dsets, Ks, meths, pd.DataFrame(), f"v9_{group}")
        for ds in dsets:
            for K in Ks:
                for contrast, (ia, ib) in (("affine", (1, 0)), ("centre", (2, 1))):
                    fam = [t for t in (_test(ds, K, tr[ia], tr[ib], sel) for tr in E9_TRIPLES) if t]
                    for t, adj in zip(fam, holm([t["p_boot"] for t in fam])):
                        t.update(group=group, contrast=contrast, p_holm=adj,
                                 verdict="A better" if adj < ALPHA and t["mean_loss_diff"] < 0
                                 else ("A worse" if adj < ALPHA else "n.s."))
                        rows.append(t)
    A = pd.DataFrame(rows)
    A.to_csv(TAB_DIR / "v9_affine_vs_centre.csv", index=False)
    if len(A):
        print("\nv9_affine_vs_centre\n" + A.groupby(["group", "contrast", "A", "verdict"]).size().unstack(fill_value=0).to_string())


with torch.no_grad():
    _x = torch.rand(8, 40)
    for _m in E9_NEW:
        _mod = build_model(_m, 40).eval()
        print(f"[v9 check] {_m}: output {tuple(_mod(_x).shape)}, parameters {sum(p.numel() for p in _mod.parameters())}, "
              f"shift equivariance {(_mod(_x + 1) - _mod(_x) - 1).abs().max().item():.1e}")
PHASE_FN6.update(e9=phase_e9, analysis9=phase_analysis9)


# ---------------- v10: case study on two private server-workload series (plan: v10_plan.md) ----------------
from scipy import stats as _stats  # noqa: E402


def _local_module(name):
    """Import <name>.py from the working folder (the folder with data/ and results_v5/), whatever sys.path holds."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, Path(f"{name}.py").resolve())
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


private_series = _local_module("private_series")      # reads the series only when MWM_PRIVATE_DIR is set

WORK_DATASETS = []
for _name, _v in private_series.load_private().items():
    SERIES[_name] = (_v[-MAX_SERIES_LEN:] if QUICK else _v, None)
    DATASET_INFO[_name] = dict(src="private", domain=private_series.WORK[_name], freq="5 min")
    WORK_DATASETS.append(_name)
    print(f"{_name:18s} L={len(SERIES[_name][0]):6d}  (private, v10)")
E10_METHODS = (["naive", "arima", "dlinear", "patchtst", "nst", "nhits", "clstm_revin", "mwm_v4", "cyclenet",
                "timemixer", "proposed", "proposed_clstm", "abl_fwd", "abl_last", "abl_noH"]
               + [a for a, _ in ANC_PAIRS] + E9_NEW)
if os.environ.get("MWM_E10_ONLY"):                      # short check runs only
    E10_METHODS = [m for m in E10_METHODS if m in os.environ["MWM_E10_ONLY"].split(",")]
E10_B1 = ["naive", "arima", "dlinear", "patchtst", "nst", "nhits", "cyclenet", "timemixer", "clstm_revin", "mtw",
          "mwm_v4", "abl_fwd", "proposed_clstm", "chronos_bolt", "timesfm25"]   # the extended-series table
E10_B2 = [m for pair in ANC_PAIRS for m in pair]
E10_CP = ["patchtst_anc", "timemixer_anc", "abl_last", "patchtst", "timemixer"]
E10_GATE_K = max(EXT_WINDOWS)


def phase_e10():
    run_grid(WORK_DATASETS, EXT_WINDOWS, E10_METHODS, EXT_SEEDS, "v10_e10")
    if os.environ.get("MWM_E10_ONLY"):
        return
    for name in WORK_DATASETS:
        ctx = make_ctx(name, 20)
        for seed in range(MTW_PLAN["extended"][20] if not QUICK else 1):
            run_mtw(ctx, seed, "v10_e10")


def _verdict(t, adj):
    return "A better" if adj < ALPHA and t["mean_loss_diff"] < 0 else ("A worse" if adj < ALPHA else "n.s.")


def _cp_steps(x, t, pen_mult):
    """Steps since the latest detected change for test targets t (-1 before the first change), and the changes."""
    cps = _local_module("changepoint_v8").binseg(np.diff(x), pen_mult * np.log(len(x) - 1)) + 1
    if not len(cps):
        return np.full(len(t), -1), cps
    last = np.searchsorted(cps, t, side="right") - 1
    return np.where(last >= 0, t - cps[np.maximum(last, 0)] + 1, -1), cps


CP_BINS = [(1, 16, "1-16"), (17, 50, "17-50"), (51, 10**9, "51+")]


def phase_analysis10():
    """A-E of v10_plan.md on the workload series. Writes tables/v10_work_*.csv (aggregates only)."""
    if not WORK_DATASETS:
        print("[v10] MWM_PRIVATE_DIR not set: nothing to analyse")
        return
    R, sel = _valsel(_all_runs())
    ds_, Ks = WORK_DATASETS, EXT_WINDOWS
    # RelRMSE of every method (mean and sd over seeds), rank among BackScan and the comparators of B1
    d = R[R.dataset.isin(ds_) & (R.method != "bs1w_valsel")]
    g = d.groupby(["dataset", "K", "horizon", "method"]).RelRMSE
    M = pd.concat([g.mean().rename("RelRMSE"), g.std().rename("sd"), g.size().rename("seeds")], axis=1).reset_index()
    rk = M[M.method.isin(E10_B1 + ["proposed"])].copy()
    rk["rank"] = rk.groupby(["dataset", "K", "horizon"]).RelRMSE.rank()
    M = M.merge(rk[["dataset", "K", "horizon", "method", "rank"]], how="left")
    M.to_csv(TAB_DIR / "v10_work_relrmse.csv", index=False)
    # A: anchor against original (Holm over five), affine and centre contrasts (Holm over three each)
    rows = []
    fams = {"anchor": ANC_PAIRS, "affine": [(tr[1], tr[0]) for tr in E9_TRIPLES],
            "centre": [(tr[2], tr[1]) for tr in E9_TRIPLES]}
    for ds in ds_:
        for K in Ks:
            for fam_name, pairs in fams.items():
                fam = [t for t in (_test(ds, K, a, b, sel) for a, b in pairs) if t]
                for t, adj in zip(fam, holm([t["p_boot"] for t in fam])):
                    t.update(contrast=fam_name, p_holm=adj, verdict=_verdict(t, adj))
                    rows.append(t)
    A = pd.DataFrame(rows)
    A.to_csv(TAB_DIR / "v10_work_anchor.csv", index=False)
    # B: BackScan against the extended-series comparators (B1) and the ten architecture versions (B2)
    for tag, meths in (("b1", E10_B1), ("b2", E10_B2)):
        T = _family_tests(ds_, Ks, meths, sel)
        T.to_csv(TAB_DIR / f"v10_work_{tag}.csv", index=False)
    # C: errors after detected changes (changepoint_plan.md), primary and secondary tests with penalty 3 ln n
    bins, chg, tests = [], [], []
    for pen in (3.0, 6.0):
        for ds in ds_:
            x = SERIES[ds][0]
            for K in Ks:
                tz = np.load(PRED_DIR / ds / f"K{K}" / "truth.npz")
                Y, t = tz["Y"][:, 0], tz["target_idx"]
                assert np.allclose(x[t], Y, equal_nan=True), ds
                s, cps = _cp_steps(x, t, pen)
                chg.append(dict(penalty=pen, dataset=ds, K=K, n_changes=len(cps),
                                n_changes_test=int(((cps >= t.min()) & (cps <= t.max())).sum()),
                                frac_before_first=float((s < 0).mean())))
                L = {m: _losses(ds, K, m, sel)[0] for m in ["naive", "proposed"] + E10_CP}
                e_nv = np.mean(list(L["naive"].values()), 0)
                for lo, hi, lab in CP_BINS:
                    mk = (s >= lo) & (s <= hi)
                    if mk.sum() < 10:
                        continue
                    for m in ["proposed"] + E10_CP:
                        if not L[m]:
                            continue
                        e = np.mean(list(L[m].values()), 0)
                        bins.append(dict(penalty=pen, dataset=ds, K=K, method=m, bin=lab, n=int(mk.sum()),
                                         seeds=len(L[m]), rel=float(np.sqrt(e[mk].mean() / e_nv[mk].mean()))))
                    if pen != 3.0 or not L["proposed"]:
                        continue
                    fam = []
                    for m in E10_CP:
                        common = sorted(set(L["proposed"]) & set(L[m]))
                        if not common:
                            continue
                        LA = np.stack([L["proposed"][q] for q in common])[:, mk]
                        LB = np.stack([L[m][q] for q in common])[:, mk]
                        mean, lo_, hi_, p, b = block_bootstrap(LA, LB, 1)
                        fam.append(dict(dataset=ds, K=K, bin=lab, A="proposed", B=m, seeds=len(common), n=int(mk.sum()),
                                        mean_loss_diff=mean, ci_lo=lo_, ci_hi=hi_, rel_mse_diff=mean / LB.mean(),
                                        p_boot=p, block_len=b))
                    for f_, adj in zip(fam, holm([f_["p_boot"] for f_ in fam])):
                        f_.update(p_holm_family=adj, verdict=_verdict(f_, adj))
                        tests.append(f_)
    pd.DataFrame(bins).to_csv(TAB_DIR / "v10_work_cp_bins.csv", index=False)
    pd.DataFrame(chg).to_csv(TAB_DIR / "v10_work_cp_changes.csv", index=False)
    CT = pd.DataFrame(tests)
    if len(CT):
        prim = (CT.B == "patchtst_anc") & (CT.bin == "17-50")
        CT.loc[prim, "p_holm_primary"] = holm(CT.loc[prim, "p_boot"].values)
    CT.to_csv(TAB_DIR / "v10_work_cp_tests.csv", index=False)
    # D: mechanism (v9_plan.md part B), descriptive
    rows = []
    for ds in ds_:
        x = SERIES[ds][0]
        for K in Ks:
            tz = np.load(PRED_DIR / ds / f"K{K}" / "truth.npz")
            Y, t = tz["Y"][:, 0], tz["target_idx"]
            W = np.lib.stride_tricks.sliding_window_view(x, K)[t - K]
            mu, s2 = W.mean(1), W.var(1) + 1e-12
            off = np.abs(x[t - 1] - mu) / np.sqrt(s2)
            for anc, orig in ANC_PAIRS:
                eo, ea = _losses(ds, K, orig, sel)[0], _losses(ds, K, anc, sel)[0]
                common = sorted(set(eo) & set(ea))
                if not common:
                    continue
                D = (np.mean([eo[q] for q in common], 0) - np.mean([ea[q] for q in common], 0)) / s2
                ok = np.isfinite(D) & np.isfinite(off)
                q = np.quantile(off[ok], [0.2, 0.8])
                rows.append(dict(dataset=ds, K=K, arch=orig, seeds=len(common), n=int(ok.sum()),
                                 rho=float(_stats.spearmanr(off[ok], D[ok]).statistic),
                                 d_top_minus_bottom=float(D[ok][off[ok] >= q[1]].mean() - D[ok][off[ok] <= q[0]].mean()),
                                 mean_offset=float(off[ok].mean()), mean_D=float(D[ok].mean())))
    pd.DataFrame(rows).to_csv(TAB_DIR / "v10_work_mechanism.csv", index=False)
    # E: the gate at the largest K, from the saved checkpoints, by change-point bin (penalty 3 ln n)
    rows, K = [], E10_GATE_K
    ws = np.arange(1, K + 1)
    for ds in ds_:
        sd = SplitData(SERIES[ds][0], K)
        te = sd.rows("test")
        X = sd.X[te].astype(np.float32)
        tz = np.load(PRED_DIR / ds / f"K{K}" / "truth.npz")
        A_ = []
        for seed in range(EXT_SEEDS):
            ck = CKPT_DIR / ds / f"K{K}" / f"proposed_s{seed}.pt"
            if not ck.exists():
                continue
            model = build_model("proposed", K)
            model.load_state_dict(torch.load(ck, map_location="cpu"))
            model.to(DEVICE).eval()
            _, a, f0 = _forecast_parts(model, X)
            P = np.load(PRED_DIR / ds / f"K{K}" / f"proposed_s{seed}.npz")["P"][:, 0]
            gap = np.abs(sd.scaler.inverse(f0.cpu().numpy().astype(np.float64)) - P).max()
            assert gap < 1e-3 * (np.abs(P).max() + 1), (ds, seed, gap)   # checkpoint reproduces the saved forecast
            A_.append(a.cpu().numpy())
        if not A_:
            continue
        a = np.mean(A_, 0)
        cum = np.cumsum(a, 1)
        vals = {"R10": 1 - cum[:, 9], "R20": 1 - cum[:, 19], "R50": 1 - cum[:, min(49, K - 1)], "eff": a @ ws}
        s, _ = _cp_steps(SERIES[ds][0], tz["target_idx"], 3.0)
        for lo, hi, lab in [(-1, -1, "before first")] + CP_BINS + [(-10**9, 10**9, "all")]:
            mk = (s >= lo) & (s <= hi)
            if mk.sum() < 10:
                continue
            row = dict(dataset=ds, K=K, seeds=len(A_), bin=lab, n=int(mk.sum()))
            for k_, v in vals.items():
                qs = np.quantile(v[mk], [0.05, 0.25, 0.5, 0.75, 0.95])
                row.update({f"{k_}_q{int(100 * p_)}": float(qq) for p_, qq in zip([0.05, 0.25, 0.5, 0.75, 0.95], qs)})
                row[f"{k_}_mean"] = float(v[mk].mean())
            rows.append(row)
    pd.DataFrame(rows).to_csv(TAB_DIR / "v10_work_gate.csv", index=False)
    # printed summary (aggregates only)
    print("\n[v10] one-step RelRMSE\n" + M[(M.horizon == 1)].pivot_table(index="method", columns=["dataset", "K"],
                                                                        values="RelRMSE").round(4).to_string())
    if len(A):
        print("\n[v10] A\n" + A.groupby(["dataset", "K", "contrast", "A", "verdict"]).size().unstack(fill_value=0).to_string())
    if len(CT):
        print("\n[v10] C tests\n" + CT.round(4).to_string(index=False))
    print(f"[v10] tables -> {TAB_DIR}/v10_work_*.csv")


PHASE_FN6.update(e10=phase_e10, analysis10=phase_analysis10)


# ---------------- v11: locality with exactly the k newest observations shared (review of draft 16) ----------------
def phase_locality11():
    """As phase_locality, with two replacements of the observations older than k: "level" (as before; the replaced
    part is shifted so that the (k+1)-th newest value is kept, so k+1 values are shared) and "plain" (the older part of
    another test window as it is, so exactly the k newest values are shared). Reports, per run, the largest change in
    the weights, means and scales of the windows up to size k, the share of test windows that violate the bound of
    Proposition 3, and medians over test windows. Writes tables/locality_v11.csv. Forward passes only."""
    rows = []
    for name in MAIN_DATASETS:
        if name not in SERIES:
            continue
        sd = SplitData(SERIES[name][0], LOC_K)
        te = sd.rows("test")
        X = sd.X[te].astype(np.float32)
        y = sd.series_raw[sd.target_idx[te]]
        rm_naive = rmse(y, sd.scaler.inverse(X[:, -1].astype(np.float64)))
        rng_scale = float(sd.scaler.span)
        for method in ("proposed", "abl_noH_ck"):
            for seed in range(V6_SEEDS):
                ck = CKPT_DIR / name / f"K{LOC_K}" / f"{method}_s{seed}.pt"
                if not ck.exists():
                    continue
                model = build_model(method, LOC_K)
                model.load_state_dict(torch.load(ck, map_location="cpu"))
                model.to(DEVICE).eval()
                with torch.no_grad():
                    mw, sw, z = model.means(_tensor(X))
                    a = model.log_weights(z).exp()
                f0 = (a * mw).sum(-1)
                rng = np.random.default_rng(1000 + seed)
                for k in LOC_KS:
                    alt = X[rng.permutation(len(X))]
                    cut = LOC_K - k
                    for kind in ("level", "plain"):
                        Xp = X.copy()
                        Xp[:, :cut] = alt[:, :cut] + ((X[:, cut - 1] - alt[:, cut - 1])[:, None] if kind == "level" else 0)
                        with torch.no_grad():
                            mw2, sw2, z2 = model.means(_tensor(Xp))
                            a2 = model.log_weights(z2).exp()
                        f1 = (a2 * mw2).sum(-1)
                        R, R2 = 1 - a[:, :k].sum(1), 1 - a2[:, :k].sum(1)
                        U = torch.maximum(mw[:, k:].max(1).values, mw2[:, k:].max(1).values)
                        L = torch.minimum(mw[:, k:].min(1).values, mw2[:, k:].min(1).values)
                        bound = torch.maximum(R, R2) * (U - L)
                        d = (f0 - f1).abs()
                        rows.append(dict(
                            dataset=name, K=LOC_K, method=method, seed=seed, k=k, replacement=kind,
                            shared_newest=k + 1 if kind == "level" else k,
                            weight_diff_max=float((a[:, :k] - a2[:, :k]).abs().max()),
                            mean_diff_max=float((mw[:, :k] - mw2[:, :k]).abs().max()),
                            scale_diff_max=float((sw[:, :k] - sw2[:, :k]).abs().max()) if sw is not None else np.nan,
                            R_median=float(R.median()),
                            delta_median_rel=float(d.median()) * rng_scale / rm_naive,
                            bound_median_rel=float(bound.median()) * rng_scale / rm_naive,
                            frac_violation=float((d > bound + 1e-5).float().mean())))
                print(f"  [locality11] {name} {method} seed {seed} done", flush=True)
    pd.DataFrame(rows).to_csv(TAB_DIR / "locality_v11.csv", index=False)
    print(f"[locality11] {len(rows)} rows -> {TAB_DIR / 'locality_v11.csv'}")


PHASE_FN6.update(locality11=phase_locality11)

if N_WORKERS <= 1:
    repair_results()
load_done()
t_start6 = time.time()
for phase in PHASES6:
    if phase in ("", "none", "repair"):
        continue
    print(f"\n######## v6 phase: {phase} (worker {WORKER}/{N_WORKERS}) ########", flush=True)
    t0 = time.time()
    try:
        PHASE_FN6[phase]()
    except Exception:
        traceback.print_exc()
    print(f"######## {phase} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
print(f"\nv6 phases finished in {(time.time() - t_start6) / 60:.1f} min")
