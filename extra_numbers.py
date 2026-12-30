"""Recompute the numbers of the paper that no table file holds directly, from the per-run results.

usage: python extra_numbers.py [RESULTS_DIR] [OUT_DIR]
RESULTS_DIR holds runs*.csv and tables/ (default: paper_results); OUT_DIR receives the CSVs (default: RESULTS_DIR/tables).

Writes and prints
  extra_table3_gm_5seeds.csv  geometric-mean one-step RelRMSE of the five architectures with and without the
                              last-value anchor over seeds 0-4 (Table 3; same values as v8_table3_gm_5seeds.csv)
  extra_extended_groups.csv   geometric means on the extended series: series without signal, and all series
                              without the three FRED-MD series (Section 5.5)
  extra_clstm_valsel.csv      geometric mean of C-LSTM+RevIN (val. w) on the main series per K (Fig. 2, Section 5.3),
                              from table_ablation_mean.csv
  extra_financial_by_K.csv    RelRMSE on the S&P 500 and KOSPI by K for last-value-centred models (Section 6.1)
  extra_v9_triple_gm.csv      geometric means over seeds 0-4 of PatchTST, N-HiTS and C-LSTM with RevIN, with RevIN
                              without affine parameters, and with the last-value anchor (Table 3, rows marked with a
                              dagger; same values as v9_triple_gm_5seeds.csv)
  extra_anchor_main_cells.csv one-step RelRMSE of the original and anchored versions per main-series cell (seeds 0-4) with
                              the block-bootstrap verdict (Table B.5; same values as v8_anchor_main_cells.csv)
  extra_v9_holm3_counts.csv   verdicts of the anchored against the original versions of these three architectures with
                              Holm adjustment over the three instead of five architectures (Section 5.1)
  extra_ext_all_ranks.csv     geometric mean and mean rank on the extended series of the methods of Table 6, and the mean
                              rank among these methods together with the five anchored versions and BackScan's longest
                              window (Table 6, column Rank*)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("paper_results")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RES / "tables"
OUT.mkdir(parents=True, exist_ok=True)

MAIN = ["sp500", "kospi", "exchange", "etth1", "etth2", "electricity"]
PAIRS = [("patchtst", "patchtst_anc"), ("timemixer", "timemixer_anc"), ("nhits", "nhits_anc"),
         ("clstm_revin", "clstm_anc"), ("cyclenet", "cyclenet_anc")]

files = sorted(p for p in RES.glob("runs*.csv") if "_backup_" not in p.name)
if not files:
    files = sorted(p for p in (RES / "runs").glob("runs*.csv") if "_backup_" not in p.name)
runs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
h1 = runs[runs.horizon == 1].drop_duplicates(["dataset", "K", "method", "seed", "horizon"], keep="last")
naive = h1[h1.method == "naive"].groupby(["dataset", "K"]).RMSE.mean().rename("naive")
h1 = h1.join(naive, on=["dataset", "K"])
h1["rel"] = h1.RMSE / h1.naive
ov = pd.read_csv(RES / "tables" / "datasets_overview.csv")
EXT = ov[ov.group == "extended"].dataset.tolist()
NOSIG = ov[(ov.group == "extended") & (~ov.signal.astype(bool))].dataset.tolist()


def gm(x):
    return float(np.exp(np.log(np.asarray(x, float)).mean()))


def seed_mean(method, datasets, K, seeds=None):
    d = h1[(h1.method == method) & h1.dataset.isin(datasets) & (h1.K == K)]
    if seeds is not None:
        d = d[d.seed.isin(seeds)]
    return d.groupby("dataset").rel.mean()


rows = []
for group, dsets, Ks in (("main", MAIN, (20, 50, 100)), ("extended", EXT, (20, 100))):
    for orig, anc in PAIRS:
        for K in Ks:
            for which, m in (("orig", orig), ("anc", anc)):
                s = seed_mean(m, dsets, K, seeds=range(5))
                rows.append(dict(group=group, pair=orig, which=which, method=m, K=K, gm_seeds0to4=gm(s),
                                 n_series=len(s)))
t3 = pd.DataFrame(rows)
t3.to_csv(OUT / "extra_table3_gm_5seeds.csv", index=False)
print(t3.pivot_table(index=["group", "pair", "which"], columns="K", values="gm_seeds0to4").round(3))

rows = []
for K in (20, 100):
    for m in sorted(h1[h1.dataset.isin(EXT) & (h1.K == K)].method.unique()):
        s_all = seed_mean(m, EXT, K)
        s_nos = seed_mean(m, NOSIG, K)
        s_nof = seed_mean(m, [d for d in EXT if not d.startswith("fred_md")], K)
        rows.append(dict(K=K, method=m, gm_all=gm(s_all) if len(s_all) == len(EXT) else np.nan,
                         gm_no_signal=gm(s_nos) if len(s_nos) == len(NOSIG) else np.nan,
                         gm_without_fred=gm(s_nof) if len(s_nof) == len(EXT) - 3 else np.nan))
eg = pd.DataFrame(rows)
eg.to_csv(OUT / "extra_extended_groups.csv", index=False)
print("no-signal series:", NOSIG)
print(eg[eg.method.isin(["proposed", "timemixer"])].round(3).to_string(index=False))

am = pd.read_csv(RES / "tables" / "table_ablation_mean.csv")   # per-series means; window chosen on validation data
cv = pd.DataFrame([dict(K=K, gm=gm(am[am.K == K]["C-LSTM+RevIN (val. w)"])) for K in (20, 50, 100)])
cv.to_csv(OUT / "extra_clstm_valsel.csv", index=False)
print(cv.round(3).to_string(index=False))

fin = (h1[h1.dataset.isin(["sp500", "kospi"]) & h1.seed.isin(range(5))
          & h1.method.isin(["nlinear", "cyclenet_anc", "nhits_anc", "patchtst_anc", "timemixer_anc", "clstm_anc"])]
       .groupby(["dataset", "method", "K"]).rel.mean().unstack("K"))
fin.to_csv(OUT / "extra_financial_by_K.csv")
print(fin.round(3))

# v9: the affine control (RevIN centred at the window mean, without affine parameters)
TRIPLES = [("patchtst", "patchtst_meannoaff", "patchtst_anc"), ("nhits", "nhits_meannoaff", "nhits_anc"),
           ("clstm_revin", "clstm_meannoaff", "clstm_anc")]
rows = []
for group, dsets, Ks in (("main", MAIN, (20, 50, 100)), ("extended", EXT, (20, 100))):
    for orig, noaff, anc in TRIPLES:
        for K in Ks:
            r = dict(group=group, arch=orig, K=K)
            for lab, m in (("orig", orig), ("meannoaff", noaff), ("anc", anc)):
                s5 = seed_mean(m, dsets, K, seeds=range(5))
                r[lab] = gm(s5) if len(s5) == len(dsets) else np.nan
                r["n_" + lab] = len(s5)
            rows.append(r)
tg = pd.DataFrame(rows)
tg.to_csv(OUT / "extra_v9_triple_gm.csv", index=False)
print(tg.round(3).to_string(index=False))


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


av = pd.read_csv(RES / "tables" / "v8_anchor_vs_original.csv")
av = av[av.A.isin([t[2] for t in TRIPLES])].copy()
av["p_holm3"] = av.groupby(["group", "dataset", "K"]).p_boot.transform(holm)
av["verdict3"] = np.where(av.p_holm3 >= 0.05, "n.s.", np.where(av.mean_loss_diff < 0, "anchored better", "anchored worse"))
hc = av.groupby(["group", "verdict3"]).size().unstack(fill_value=0)
hc.to_csv(OUT / "extra_v9_holm3_counts.csv")
print(hc)


# draft 12: per-cell anchored vs original on the main series (Table B.5)
PAIRS = [("patchtst", "patchtst_anc"), ("timemixer", "timemixer_anc"), ("nhits", "nhits_anc"),
         ("clstm_revin", "clstm_anc"), ("cyclenet", "cyclenet_anc")]
av8 = pd.read_csv(RES / "tables" / "v8_anchor_vs_original.csv")
cells = []
for ds in MAIN:
    for K in (20, 50, 100):
        for o, a in PAIRS:
            ro = h1[(h1.method == o) & (h1.dataset == ds) & (h1.K == K) & h1.seed.isin(range(5))].rel
            ra = h1[(h1.method == a) & (h1.dataset == ds) & (h1.K == K) & h1.seed.isin(range(5))].rel
            v = av8[(av8.dataset == ds) & (av8.K == K) & (av8.A == a)].iloc[0]
            cells.append(dict(dataset=ds, K=K, arch=o, orig=ro.mean(), anc=ra.mean(), verdict=v.verdict, p_holm=v.p_holm))
cells = pd.DataFrame(cells)
cells.to_csv(OUT / "extra_anchor_main_cells.csv", index=False)
print(cells.verdict.value_counts().to_dict())


# Table 6: mean rank among all methods, the anchored versions and the longest window included
T6 = ["naive", "arima", "dlinear", "patchtst", "nst", "nhits", "cyclenet", "timemixer", "clstm_revin", "mtw", "mwm_v4",
      "abl_fwd", "proposed_clstm", "chronos_bolt", "timesfm25", "proposed"]
ADD = ["patchtst_anc", "timemixer_anc", "nhits_anc", "clstm_anc", "cyclenet_anc", "abl_last"]
rk = []
for K in (20, 100):
    d = h1[h1.dataset.isin(EXT) & (h1.K == K)].groupby(["dataset", "method"]).rel.mean().unstack()
    base = d[[m for m in T6 if m in d.columns]]
    full = d[[m for m in T6 + ADD if m in d.columns]]
    for m in full.columns:
        rk.append(dict(K=K, method=m, gm=gm(full[m]), rank_table6=base.rank(axis=1)[m].mean() if m in base else np.nan,
                       rank_all=full.rank(axis=1)[m].mean(), n_methods_all=full.shape[1]))
rk = pd.DataFrame(rk)
rk.to_csv(OUT / "extra_ext_all_ranks.csv", index=False)
print(rk.pivot_table(index="method", columns="K", values=["gm", "rank_all"]).round(3))
