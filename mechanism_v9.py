"""Does the last-value anchor help more when the last value is far from the window mean? (plan: v9_plan.md, part B)

Run from the folder that holds results_v5/ and logs_v6/series_v8.npz (the series exactly as the experiments read
them, written by dump_series_v8.py):
    python mechanism_v9.py
Uses only saved predictions (results_v5/preds/<series>/K<K>/<method>_s<seed>.npz) and writes
results_v5/tables/v9_mechanism_rho.csv (one row per series, K and architecture) and v9_mechanism_summary.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
PRED, TAB = HERE / "results_v5" / "preds", HERE / "results_v5" / "tables"
MAIN = ["sp500", "kospi", "exchange", "etth1", "etth2", "electricity"]
PAIRS = [("PatchTST", "patchtst", "patchtst_anc"), ("TimeMixer", "timemixer", "timemixer_anc"),
         ("N-HiTS", "nhits", "nhits_anc"), ("C-LSTM", "clstm_revin", "clstm_anc"), ("CycleNet", "cyclenet", "cyclenet_anc")]
SEEDS = range(5)


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def seed_sq_err(ds, K, meth, Y):
    out = {}
    for s in SEEDS:
        f = PRED / ds / f"K{K}" / f"{meth}_s{s}.npz"
        if f.exists():
            out[s] = (Y - np.load(f)["P"][:, 0]) ** 2
    return out


def main():
    S = np.load(HERE / "logs_v6" / "series_v8.npz")
    rows = []
    for ds in S.files:
        x = S[ds]
        for K in ((20, 50, 100) if ds in MAIN else (20, 100)):
            tz = np.load(PRED / ds / f"K{K}" / "truth.npz")
            Y, t = tz["Y"][:, 0], tz["target_idx"]
            assert np.allclose(x[t], Y, equal_nan=True), ds
            W = np.lib.stride_tricks.sliding_window_view(x, K)[t - K]          # x_{t-K}, ..., x_{t-1}
            mu, s2 = W.mean(1), W.var(1) + 1e-12
            off = np.abs(x[t - 1] - mu) / np.sqrt(s2)
            for arch, orig, anc in PAIRS:
                eo, ea = seed_sq_err(ds, K, orig, Y), seed_sq_err(ds, K, anc, Y)
                common = sorted(set(eo) & set(ea))
                if not common:
                    continue
                D = (np.mean([eo[s] for s in common], 0) - np.mean([ea[s] for s in common], 0)) / s2
                ok = np.isfinite(D) & np.isfinite(off)
                rho = stats.spearmanr(off[ok], D[ok]).statistic
                q = np.quantile(off[ok], [0.2, 0.8])
                top, bot = D[ok][off[ok] >= q[1]].mean(), D[ok][off[ok] <= q[0]].mean()
                rows.append(dict(dataset=ds, group="main" if ds in MAIN else "extended", K=K, arch=arch,
                                 seeds=len(common), n=int(ok.sum()), rho=float(rho), d_top_minus_bottom=float(top - bot),
                                 mean_offset=float(off[ok].mean()), mean_D=float(D[ok].mean())))
    R = pd.DataFrame(rows)
    R.to_csv(TAB / "v9_mechanism_rho.csv", index=False)
    summ = []
    for K, g in R.groupby("K"):
        fam = []
        for arch, _, _ in PAIRS:
            h = g[g.arch == arch]
            if not len(h):
                continue
            k = int((h.rho > 0).sum())
            p = stats.binomtest(k, len(h), 0.5).pvalue
            fam.append(dict(K=K, arch=arch, n_series=len(h), n_rho_pos=k, median_rho=float(h.rho.median()),
                            median_top_minus_bottom=float(h.d_top_minus_bottom.median()), p_sign=p))
        for d, a in zip(fam, holm([d["p_sign"] for d in fam])):
            d["p_holm"] = a
            summ.append(d)
    Sm = pd.DataFrame(summ)
    Sm.to_csv(TAB / "v9_mechanism_summary.csv", index=False)
    print(Sm.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
