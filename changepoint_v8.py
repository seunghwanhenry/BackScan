"""Errors after detected changes in the 29 real series (pre-specified plan: changepoint_plan.md).

Run from the folder that holds the v5 notebook, data/ and results_v5/ after the v5-v8 phases:
    python changepoint_v8.py
Writes results_v5/tables/v8_cp_changes.csv, v8_cp_bins.csv, v8_cp_summary.csv, v8_cp_primary.csv and the
same with the doubled penalty (v8_cp_changes_pen6.csv, v8_cp_summary_pen6.csv).
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["MWM_PHASES"] = "none"
os.environ.setdefault("MWM_QUICK", "0")
HERE = Path(__file__).resolve().parent
PRED, TAB = HERE / "results_v5" / "preds", HERE / "results_v5" / "tables"
METHODS = ["proposed", "patchtst_anc", "timemixer_anc", "abl_last", "patchtst", "timemixer"]
BINS = [(1, 16, "1-16"), (17, 50, "17-50"), (51, 10**9, "51+")]


def load_series():
    """The series exactly as the experiments read them (v5 notebook loader, extended series truncated)."""
    cells = [c for c in json.load(open(HERE / "mwm_experiments_v5.ipynb", encoding="utf-8"))["cells"]
             if c["cell_type"] == "code"]
    G = {"__name__": "__main__", "display": lambda x: None}
    for c in cells:
        src = "\n".join(l for l in "".join(c["source"]).split("\n") if not l.lstrip().startswith(("%", "!")))
        if "for phase in PHASES" in src:
            break
        exec(compile(src, "<nb>", "exec"), G)
    return {name: np.asarray(G["load_dataset"](name)[0], float) for name in G["MAIN_DATASETS"] + G["EXT_DATASETS"]}


def binseg(d, pen, min_len=50):
    """Binary segmentation, Gaussian cost with per-segment mean and variance; split kept if gain > pen."""
    n = len(d)
    floor = 1e-8 * d.var()
    S1 = np.concatenate([[0.0], np.cumsum(d)])
    S2 = np.concatenate([[0.0], np.cumsum(d * d)])

    def cost(a, b):
        m = b - a
        v = np.maximum((S2[b] - S2[a]) / m - ((S1[b] - S1[a]) / m) ** 2, floor)
        return m * np.log(v)
    cps, stack = [], [(0, n)]
    while stack:
        a, b = stack.pop()
        if b - a < 2 * min_len:
            continue
        k = np.arange(a + min_len, b - min_len + 1)
        gain = cost(np.array(a), np.array(b)) - cost(np.full_like(k, a), k) - cost(k, np.full_like(k, b))
        i = int(np.argmax(gain))
        if gain[i] > pen:
            cps.append(int(k[i]))
            stack += [(a, int(k[i])), (int(k[i]), b)]
    return np.array(sorted(cps), dtype=int)          # difference index where the new segment starts


def seed_mse(ds, K, meth, Y):
    fs = [f for f in (PRED / ds / f"K{K}").glob(f"{meth}_s*.npz") if re.fullmatch(rf"{re.escape(meth)}_s\d+\.npz", f.name)]
    if not fs:
        return None, 0
    return np.mean([(Y - np.load(f)["P"][:, 0]) ** 2 for f in fs], 0), len(fs)


def run(S, pen_mult):
    rows, chg = [], []
    for ds, x in S.items():
        cps = binseg(np.diff(x), pen_mult * np.log(len(x) - 1)) + 1   # series index where the new segment starts
        for K in (20, 100):
            tz = np.load(PRED / ds / f"K{K}" / "truth.npz")
            Y, t = tz["Y"][:, 0], tz["target_idx"]
            assert np.allclose(x[t], Y, equal_nan=True), ds
            if len(cps):
                last = np.searchsorted(cps, t, side="right") - 1
                s = np.where(last >= 0, t - cps[np.maximum(last, 0)] + 1, -1)
            else:
                s = np.full(len(t), -1)
            if K == 20:
                chg.append(dict(dataset=ds, n=len(x), n_changes=len(cps),
                                n_changes_test=int(((cps >= t.min()) & (cps <= t.max())).sum()),
                                frac_before_first=float((s < 0).mean())))
            e_nv, _ = seed_mse(ds, K, "naive", Y)
            for meth in METHODS:
                e, ns = seed_mse(ds, K, meth, Y)
                if e is None:
                    continue
                for lo, hi, lab in BINS:
                    mk = (s >= lo) & (s <= hi)
                    if mk.sum() >= 10:
                        rows.append(dict(dataset=ds, K=K, method=meth, bin=lab, n=int(mk.sum()), seeds=ns,
                                         rel=float(np.sqrt(e[mk].mean() / e_nv[mk].mean()))))
    return pd.DataFrame(rows), pd.DataFrame(chg)


def holm(p):
    p = np.asarray(p, float)
    adj, run_ = np.empty(len(p)), 0.0
    for r, i in enumerate(np.argsort(p)):
        run_ = max(run_, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run_
    return adj


def summarize(B):
    out = []
    for (K, lab), g in B.groupby(["K", "bin"]):
        w = g.pivot(index="dataset", columns="method", values="rel")
        res = []
        for m in [c for c in METHODS if c != "proposed"]:
            x = w[["proposed", m]].dropna()
            lr = np.log(x.proposed / x[m])
            res.append(dict(K=K, bin=lab, comparator=m, n_series=len(x),
                            gm_backscan=float(np.exp(np.log(x.proposed).mean())),
                            gm_comp=float(np.exp(np.log(x[m]).mean())),
                            pct_comp_above=float(100 * (np.exp(-lr.mean()) - 1)),
                            series_backscan_better=int((lr < 0).sum()),
                            p=stats.wilcoxon(lr).pvalue if len(x) >= 6 else np.nan))
        for r_, a in zip(res, holm([r["p"] for r in res])):
            r_["p_holm_family"] = a
        out += res
    return pd.DataFrame(out)


if __name__ == "__main__":
    S = load_series()
    B, C = run(S, 3.0)
    T3 = summarize(B)
    prim = T3[(T3.comparator == "patchtst_anc") & (T3.bin == "17-50")].copy()
    prim["p_holm_primary"] = holm(prim.p.values)
    B.to_csv(TAB / "v8_cp_bins.csv", index=False)
    C.to_csv(TAB / "v8_cp_changes.csv", index=False)
    T3.to_csv(TAB / "v8_cp_summary.csv", index=False)
    prim.to_csv(TAB / "v8_cp_primary.csv", index=False)
    print(prim.round(4).to_string(index=False))
    B2, C2 = run(S, 6.0)
    summarize(B2).to_csv(TAB / "v8_cp_summary_pen6.csv", index=False)
    C2.to_csv(TAB / "v8_cp_changes_pen6.csv", index=False)
