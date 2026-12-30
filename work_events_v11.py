"""Robustness of the primary after-change comparison of the workload case study (v10_plan.md, analysis C).

The planned test resamples, in moving blocks, the loss differences of the targets 17-50 steps after a detected change,
concatenated in time order, so one block can join two separate changes. This script repeats the comparison of
BackScan with anchored PatchTST in two ways that keep the time axis:
  event : the 17-50-step segments are resampled whole, one per detected change (with the seeds, as in the plan)
  axis  : moving blocks of the full test period are resampled with the bin indicator, and the statistic is the mean
          loss difference over the resampled targets that fall in the bin
5,000 replicates each, the p-value as in the planned test. Changes come from binary segmentation of the whole series,
so these are post hoc interval comparisons, not online detection.

Run from the folder that holds results_v5/, with MWM_PRIVATE_DIR set (private_series.py):
    python work_events_v11.py
Writes results_v5/tables/v11_work_events.csv. Uses saved predictions only.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRED, TAB = HERE / "results_v5" / "preds", HERE / "results_v5" / "tables"
B, SEEDS, LO, HI = 5000, range(5), 17, 50


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def losses(ds, K, meth, Y):
    out = {}
    for s in SEEDS:
        f = PRED / ds / f"K{K}" / f"{meth}_s{s}.npz"
        if f.exists():
            out[s] = (Y - np.load(f)["P"][:, 0]) ** 2
    return out


def pval(stat):
    stat = np.asarray(stat)
    return min(1.0, 2 * min((1 + (stat <= 0).sum()) / (len(stat) + 1), (1 + (stat >= 0).sum()) / (len(stat) + 1)))


def main():
    binseg = load("changepoint_v8").binseg
    series = load("private_series").load_private()
    rows = []
    for ds, x in series.items():
        cps = binseg(np.diff(x), 3.0 * np.log(len(x) - 1)) + 1
        for K in (20, 100):
            tz = np.load(PRED / ds / f"K{K}" / "truth.npz")
            Y, t = tz["Y"][:, 0], tz["target_idx"]
            last = np.searchsorted(cps, t, side="right") - 1
            steps = np.where(last >= 0, t - cps[np.maximum(last, 0)] + 1, -1)
            inbin = (steps >= LO) & (steps <= HI)
            la, lb = losses(ds, K, "proposed", Y), losses(ds, K, "patchtst_anc", Y)
            common = sorted(set(la) & set(lb))
            D = np.stack([la[s] for s in common]) - np.stack([lb[s] for s in common])     # seeds x targets
            ev = last[inbin]
            events = np.unique(ev)
            idx_by_event = [np.where(inbin)[0][ev == e] for e in events]
            rng = np.random.default_rng(2026 + K)
            obs = D[:, inbin].mean()
            st_ev, st_ax = np.empty(B), np.empty(B)
            T = len(t)
            ell = int(np.ceil(T ** (1 / 3)))
            for b in range(B):
                sd = rng.integers(0, len(common), len(common))
                pick = np.concatenate([idx_by_event[i] for i in rng.integers(0, len(events), len(events))])
                st_ev[b] = D[np.ix_(sd, pick)].mean()
                starts = rng.integers(0, T, int(np.ceil(T / ell)))
                ix = ((starts[:, None] + np.arange(ell)[None, :]) % T).ravel()[:T]
                m = inbin[ix]
                st_ax[b] = D[np.ix_(sd, ix[m])].mean() if m.any() else 0.0
            rows.append(dict(dataset=ds, K=K, n_targets=int(inbin.sum()), n_events=len(events), seeds=len(common),
                             mean_loss_diff=float(obs), rel_mse_diff=float(obs / np.stack([lb[s] for s in common])[:, inbin].mean()),
                             p_event=pval(st_ev), p_axis=pval(st_ax), block_len_axis=ell))
    R = pd.DataFrame(rows)
    for c in ("p_event", "p_axis"):
        p = R[c].values
        order = np.argsort(p)
        adj, run = np.empty(len(p)), 0.0
        for r, i in enumerate(order):
            run = max(run, min(1.0, (len(p) - r) * p[i]))
            adj[i] = run
        R[c + "_holm"] = adj
    R.to_csv(TAB / "v11_work_events.csv", index=False)
    print(R.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
