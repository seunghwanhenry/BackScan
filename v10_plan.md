# v10 plan: case study on server workload series (fixed before any v10 run)

Fixed on 2026-12-29, about 10:30 KST, after the results of v5–v9 were known and before any model was trained or any
forecast was made on the series below. All results go into the manuscript as computed, whatever the outcome.

## Data

* Source: monitoring data of the VMware private cloud of a semiconductor manufacturer that runs its manufacturing and
  management information systems (Kim, Song et al., IEEE Trans. Cloud Comput. 12(2), 2024, doi:10.1109/TCC.2024.3400859).
  One virtual machine, 10,877 consecutive 5-minute steps (about 37.8 days); the agent's 20-second samples were
  aggregated to 5 minutes by the operator.
* Two univariate series: `work_cpu` (CPU workload, %) and `work_mem` (memory workload, %) of that machine.
* Raw values: no anomaly handling, no interpolation, no truncation (the series are shorter than the 15,000 limit of the
  extended series). This differs from the TCC paper, which removed anomalies before forecasting.
* The data are confidential. They and every file that holds their values (predictions, truth, checkpoints) stay on
  the machine that ran the experiments; only aggregated tables leave it. The public code reads them only when the
  environment variable `MWM_PRIVATE_DIR` names their folder (`private_series.py`).

## Runs (phase e10 of v6_ext.py, fm_v5.py for the two zero-shot models)

* Protocol of the extended series, unchanged: 70/10/20 split in time, min-max scaling fitted on the training part,
  K in {20, 100}, one-step targets with recursive 2–16-step forecasts, the same hyperparameters, learning rates,
  epochs and early stopping. Nothing is tuned on these series.
* Methods (the 27 of every extended series): naive, ARIMA, DLinear, PatchTST, NS-Transformer, N-HiTS, CycleNet,
  TimeMixer, C-LSTM+RevIN, MWM-Att, MTW and MTW without weights (K = 20, seeds 0–2), BackScan, w/o A (C-LSTM encoder),
  forward reading, longest window only, softmax gate, the five anchored versions (PatchTST, TimeMixer, N-HiTS, C-LSTM,
  CycleNet), the three mean-centred versions without affine parameters (PatchTST, N-HiTS, C-LSTM), Chronos-Bolt-Base and
  TimesFM 2.5 (zero-shot, context 512).
* Seeds 0–4 for every trained model; naive, ARIMA and the zero-shot models are deterministic. 2 series x 224 runs.
* BackScan checkpoints are kept (for E).

## Analyses (one-step forecasts; seed-paired two-level block bootstrap with 5,000 replicates and
## l = max(h, ceil(T^(1/3))), alpha = 0.05, as in Section 4.3)

A. Anchor. (A1) Each anchored version against its original, per series and K, Holm over the five architectures.
   (A2) The affine contrast (mean centre without against with affine parameters) and the centre contrast (anchor
   against mean centre, both without affine parameters), per series and K, each Holm over the three architectures.
   Reported: RelRMSE (mean over seeds 0–4) of every version and the verdict of each test.

B. BackScan against the other methods. (B1) Against the 15 comparators of the extended-series table (MTW at K = 20 only),
   Holm within each series and K over the comparators. (B2) Against the ten architecture versions (five originals,
   five anchored), Holm within each series and K over the ten. Reported: RelRMSE, rank among the methods, verdicts.

C. Errors after detected changes, exactly as in changepoint_plan.md: binary segmentation of the first differences
   of the whole series, Gaussian cost with per-segment mean and variance, penalty 3 ln n, minimum segment 50;
   steps since the latest change binned 1–16, 17–50, 51+; RelRMSE in a bin = sqrt(MSE / naive MSE in the bin), seeds
   averaged; a bin is reported only with at least 10 test targets. Methods: BackScan, PatchTST and TimeMixer with the
   anchor, longest window only, PatchTST, TimeMixer.
   Primary test: BackScan against anchored PatchTST in bin 17–50, per series and K: the seed-paired block bootstrap on the
   loss differences of the targets in that bin, in time order; Holm over the four (series, K) tests.
   Secondary: every bin and comparator, Holm within each (series, K, bin) over the five comparators.
   Sensitivity: the number of changes and the bin RelRMSE with the penalty doubled (6 ln n), descriptive.
   With two series there is no test across series.

D. Mechanism, as in v9_plan.md part B: for each series, K and the five pairs, the Spearman correlation rho between the
   offset o_t = |x_{t-1} - window mean| / s_t and the error reduction D_t of the anchored version, and the difference
   of mean D between the top and bottom quintiles of o_t. Descriptive (two series, no sign test).

E. The gate on the workload series: from the BackScan checkpoints at K = 100 (seeds 0–4), for every test target the
   residual weights R_10, R_20, R_50 and the effective window sum_w w a_w, averaged over seeds; their medians by
   change-point bin of C (and before the first change). Expected from the hazard gate: a shorter effective window
   (smaller R_20) in bin 1–16 than in bin 51+. Descriptive.

## Reading fixed in advance

Two series of one machine form a case study, not a benchmark. The manuscript reports A–E as computed and does not
generalize from them beyond saying whether the patterns of the public series recur on these series.
