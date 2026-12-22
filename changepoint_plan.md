# Change-point analysis on the real series (fixed 2026-12-21 10:00 KST, before any segment error was computed)

Series: 6 main + 23 extended. K = 20 and 100 (the bounds both sets share). Horizon 1.
Detection: binary segmentation on the first differences of the whole series (training, validation and test periods);
Gaussian cost with a separate mean and variance per segment; a split is kept when it lowers the cost by more than
3 ln(n), n = number of differences; minimum segment length 50 differences; variances floored at 1e-8 times the
variance of all differences. A change at difference index j starts a new segment at series index c = j + 1.
Steps since change for a test target t: s = t - c + 1 for the latest change c <= t (s = 1 is the first value of the new segment).
Bins: s in 1-16, 17-50, >= 51 (as on the synthetic paths). Targets before the first detected change are left out.
Error: per-step squared error averaged over seeds, averaged within the bin; RelRMSE = sqrt(MSE / MSE of the naive
forecast in the same bin). A series enters a bin only with at least 10 test targets there.
Methods: BackScan (proposed), PatchTST + newest anchor, TimeMixer + newest anchor, longest window (abl_last),
PatchTST, TimeMixer; naive as the reference.
Primary test: BackScan against PatchTST + newest anchor in bin 17-50, at K = 20 and at K = 100: two-sided Wilcoxon
signed-rank test on the per-series log ratio of RelRMSE (series as unit), Holm over the two K.
Secondary: every bin and comparator, Holm within each (K, bin) family over the comparators; reported whatever the outcome.
Sensitivity: the same with the penalty doubled (6 ln n).
All results go into the manuscript as computed.
