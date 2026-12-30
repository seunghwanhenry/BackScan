"""Sensitivity of the pre-specified mechanism analysis (mechanism_v9.py, v9_plan.md part B) to its denominator.

mechanism_v9.py divides by the raw-unit window variance plus 1e-12. Eq. (2) of the paper normalizes the min-max-scaled
window, adding 1e-5 to its variance, which in raw units is Var(W) + 1e-5 * span^2 with span = max - min of the
training and validation part used to fit the scaler. This script repeats the analysis
  plan       : as pre-specified (Var(W) + 1e-12), for reference
  eq2        : the denominator of Eq. (2) for both the offset and the error reduction
  eq2_noflat : eq2 without the flat windows, those with Var(W) <= 1e-5 * span^2
  raw        : offset as in eq2, error reduction in raw squared units (no division)
  eq2_terc   : eq2 within terciles of the window variance (median of the three correlations)
against the original versions (baseline "orig") and, for the three architectures with such a control, against the
mean-centred versions without affine parameters (baseline "meannoaff").

Run from the folder that holds results_v5/ and logs_v6/series_v8.npz (written by dump_series_v8.py):
    python mechanism_v11.py
With MWM_PRIVATE_DIR set (private_series.py), the two workload series are added as descriptive rows.
Writes results_v5/tables/v11_mechanism_rho.csv and v11_mechanism_summary.csv. Uses saved predictions only.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
PRED, TAB = HERE / "results_v5" / "preds", HERE / "results_v5" / "tables"
MAIN = ["sp500", "kospi", "exchange", "etth1", "etth2", "electricity"]
PAIRS = [("PatchTST", "patchtst", "patchtst_anc", "patchtst_meannoaff"),
         ("TimeMixer", "timemixer", "timemixer_anc", None),
         ("N-HiTS", "nhits", "nhits_anc", "nhits_meannoaff"),
         ("C-LSTM", "clstm_revin", "clstm_anc", "clstm_meannoaff"),
         ("CycleNet", "cyclenet", "cyclenet_anc", None)]
SEEDS = range(5)
EPS = 1e-5                                   # added to the variance of the scaled window in Eq. (2)
VAL_RATIO, TEST_RATIO = 0.1, 0.2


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


def scaler_span(x):
    """span of the min-max scaler of SplitData, fitted on the part before the validation start."""
    L = len(x)
    test_start = L - int(round(TEST_RATIO * L))
    val_start = test_start - int(round(VAL_RATIO * L))
    lo, hi = float(np.min(x[:val_start])), float(np.max(x[:val_start]))
    return hi - lo if hi > lo else 1.0


def series():
    S = np.load(HERE / "logs_v6" / "series_v8.npz")
    out = {ds: (S[ds], "main" if ds in MAIN else "extended") for ds in S.files}
    spec = importlib.util.spec_from_file_location("private_series", HERE / "private_series.py")
    if spec and spec.loader and (HERE / "private_series.py").exists():
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        out.update({ds: (v, "workload") for ds, v in mod.load_private().items()})
    return out


def rho(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(stats.spearmanr(a[ok], b[ok]).statistic) if ok.sum() > 10 else np.nan


def main():
    rows = []
    for ds, (x, group) in series().items():
        span = scaler_span(x)
        for K in ((20, 50, 100) if ds in MAIN else (20, 100)):
            tz = PRED / ds / f"K{K}" / "truth.npz"
            if not tz.exists():
                continue
            tz = np.load(tz)
            Y, t = tz["Y"][:, 0], tz["target_idx"]
            assert np.allclose(x[t], Y, equal_nan=True), ds
            W = np.lib.stride_tricks.sliding_window_view(x, K)[t - K]
            mu, v = W.mean(1), W.var(1)
            gap = np.abs(x[t - 1] - mu)
            s2 = {"plan": v + 1e-12, "eq2": v + EPS * span ** 2}
            flat = v <= EPS * span ** 2
            terc = np.digitize(v, np.quantile(v, [1 / 3, 2 / 3]))
            for arch, orig, anc, mna in PAIRS:
                ea = seed_sq_err(ds, K, anc, Y)
                for base, bm in (("orig", orig), ("meannoaff", mna)):
                    if bm is None:
                        continue
                    eb = seed_sq_err(ds, K, bm, Y)
                    common = sorted(set(eb) & set(ea))
                    if not common:
                        continue
                    d = np.mean([eb[s] for s in common], 0) - np.mean([ea[s] for s in common], 0)
                    off_p, off_e = gap / np.sqrt(s2["plan"]), gap / np.sqrt(s2["eq2"])
                    res = {"plan": rho(off_p, d / s2["plan"]), "eq2": rho(off_e, d / s2["eq2"]),
                           "eq2_noflat": rho(off_e[~flat], (d / s2["eq2"])[~flat]), "raw": rho(off_e, d),
                           "eq2_terc": float(np.nanmedian([rho(off_e[terc == j], (d / s2["eq2"])[terc == j])
                                                           for j in range(3)]))}
                    for var, r in res.items():
                        rows.append(dict(dataset=ds, group=group, K=K, arch=arch, baseline=base, variant=var,
                                         seeds=len(common), n=int(len(t)), n_flat=int(flat.sum()), rho=r))
    R = pd.DataFrame(rows)
    R.to_csv(TAB / "v11_mechanism_rho.csv", index=False)
    summ = []
    pub = R[R.group != "workload"]
    for (K, base, var), g in pub.groupby(["K", "baseline", "variant"]):
        fam = []
        for arch, *_ in PAIRS:
            h = g[(g.arch == arch) & g.rho.notna()]
            if not len(h):
                continue
            k = int((h.rho > 0).sum())
            fam.append(dict(K=K, baseline=base, variant=var, arch=arch, n_series=len(h), n_rho_pos=k,
                            median_rho=float(h.rho.median()), p_sign=stats.binomtest(k, len(h), 0.5).pvalue))
        for dct, a in zip(fam, holm([dct["p_sign"] for dct in fam])):
            dct["p_holm"] = a
            summ.append(dct)
    Sm = pd.DataFrame(summ)
    Sm.to_csv(TAB / "v11_mechanism_summary.csv", index=False)
    with pd.option_context("display.width", 200):
        print(Sm[Sm.K == 100].round(4).to_string(index=False))
        flat = R.drop_duplicates(["dataset", "K"])[["dataset", "group", "K", "n", "n_flat"]]
        print("\nflat windows (Var(W) <= 1e-5 span^2):", int(flat.n_flat.sum()), "of", int(flat.n.sum()),
              "| series-K cells with any:", int((flat.n_flat > 0).sum()))
        print(flat[flat.n_flat > 0].to_string(index=False))


if __name__ == "__main__":
    main()
