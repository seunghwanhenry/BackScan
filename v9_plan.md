# v9 plan (fixed before any v9 run or mechanism computation)

Fixed on 2026-12-21, about 22:50 KST, after the results of v5–v8 were known and before any of the runs or computations
below. Two analyses answer referee requests on the last-value anchor.

## A. Is the gain from the centre or from dropping RevIN's affine parameters?

For PatchTST, N-HiTS and C-LSTM the anchored versions (Eq. (2)) both move the centre to the last value and drop RevIN's
affine parameters. A third version separates the two:

* `patchtst_meannoaff`, `nhits_meannoaff`, `clstm_meannoaff` = `MeanNorm(model)`:
  x -> (x - mean) / sd, y -> y * sd + mean, sd = sqrt(biased variance + 1e-5), no affine parameters.
  Learning rates as for the original models. Everything else as in v8.
* Grid: main series (6) x K in {20, 50, 100} x seeds 0-4; extended series (23) x K in {20, 100} x seeds 0-4;
  3 x (18 + 46) x 5 = 960 runs.
* Tests (seed-paired two-level block bootstrap as in v8, alpha = 0.05). Within each series and K, two families,
  each Holm-adjusted over the three architectures:
  - affine contrast: `*_meannoaff` against the original (RevIN with affine parameters, mean centre);
  - centre contrast: anchored (`*_anc`) against `*_meannoaff` (no affine parameters in either).
* Reported: counts of significantly more accurate / n.s. / less accurate per contrast, architecture and group
  (main, extended), and geometric-mean RelRMSE over seeds 0-4.
* Reading fixed in advance: the centre contrast measures the effect of the last-value centre alone; the affine
  contrast measures the effect of dropping the affine parameters alone.

## B. Does the anchor help more when the last value is far from the window mean? (saved predictions, CPU)

* Pairs: the five architectures, original against anchored (PatchTST, TimeMixer, N-HiTS, C-LSTM, CycleNet).
* For each real series (29), K (main: 20, 50, 100; extended: 20, 100) and pair, using seeds 0-4 of both versions:
  for each test target t,
  - D_t = mean over seeds of the squared error of the original minus that of the anchored version, divided by
    s_t^2, where s_t^2 is the biased variance of x_{t-K}, ..., x_{t-1};
  - o_t = |x_{t-1} - mean(x_{t-K}, ..., x_{t-1})| / s_t (the offset in the units the network sees).
  - rho = Spearman correlation of o_t and D_t over the test targets.
* Primary test: at K = 100, for each pair, a two-sided sign test over the 29 series of rho > 0, Holm-adjusted over
  the five pairs. The mechanism of Section 3.2 predicts rho > 0.
* Secondary: the same at K = 20 (29 series) and K = 50 (6 main series); the median over series of
  mean(D | top quintile of o) - mean(D | bottom quintile of o).
* CycleNet's anchored version adds its cycle back at the output and is not exactly Eq. (2); it is reported with
  that note.
