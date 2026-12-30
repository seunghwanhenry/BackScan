# BackScan

Code and result files for the paper

> J.W. Kim, S. Song, J.-G. Baek, *Last-value anchored instance normalization and single-pass multi-window encoding for nonstationary time series*, manuscript in preparation.

Last-value anchored instance normalization centres each look-back window at its last value instead of its mean (class `AnchorNorm` in `v6_ext.py`, a drop-in replacement for RevIN; it equals RevIN with the `subtract_last` option of the PatchTST code and without affine parameters, and NLinear uses the same centre). BackScan, the model of the paper, applies the anchor window by window: it reads the look-back window backwards, newest observation first, with a prefix-causal encoder, so that one pass yields exact encodings of all nested windows $1, \ldots, K$. Window-exact normalization makes each window-specific forecast independent of observations outside its window, and a stick-breaking hazard gate mixes the window-specific Gaussian forecasts.

## Contents

| File | Purpose |
|:--|:--|
| `mwm_experiments_v4.ipynb` | Stage 1: data download and the baselines naive, ARIMA, DLinear, PatchTST, PatchTST-L, NS-Transformer, N-HiTS, C-LSTM(+RevIN) with fixed windows, the MTW ensemble and MWM-Att (called `proposed` in this notebook). Writes `results_v4/`. |
| `mwm_experiments_v5.ipynb` | Stage 2: BackScan, its ablations, CycleNet and TimeMixer; imports the stage-1 runs; analysis cells for all tables and tests of the paper. Writes `results_v5/`. |
| `run_v5.py` | Runs the stage-2 notebook without Jupyter, optionally split over several processes. |
| `v6_ext.py`, `run_v6.py`, `launch_v6.ps1` | Stage 3: control experiments (single-window and few-window read-outs, NLinear, input-normalization variants), ten independent synthetic paths with two statistical controls, read-out controls on the extended series, the locality check of Proposition 3, the anchor in five architectures (PatchTST, TimeMixer, N-HiTS, C-LSTM and CycleNet centred at the last value), forward reading with the last-value anchor and a C-LSTM encoder of BackScan's size. Appends to `results_v5/`. |
| `changepoint_v8.py`, `changepoint_plan.md` | Errors after changes detected in the 29 real series, by the plan fixed before these errors were computed. |
| `fm_v5.py` | Zero-shot Chronos-Bolt-Base and TimesFM 2.5 baselines; adds their runs to `results_v5/`. |
| `private_series.py`, `v10_plan.md` | Case study on two server-workload series (CPU and memory of one virtual machine of a semiconductor manufacturer), phases `e10` and `analysis10` of `v6_ext.py`, by the plan fixed before any run. The data are confidential and not included (see Data). |
| `dump_series_v8.py` | Writes `logs_v6/series_v8.npz`, the public series as the experiments read them, which the mechanism scripts need. |
| `mechanism_v11.py`, `work_events_v11.py` | Post hoc sensitivity analyses: the mechanism test with the denominator of Eq. (2) and other variants (Appendix A.5), and the workload after-change comparison with whole change segments or full-axis blocks resampled (Section 5.6). Phase `locality11` of `v6_ext.py` repeats the locality check with exactly the *k* newest values shared (Section 5.7). |
| `pilot_v5.py` | Validation-set pilot that fixed the BackScan configuration before the main study. |
| `make_figs.py` | Figures 1–7 and B.1 of the paper from the result tables. Options: `1` Fig. 1, `A` Fig. 2, `C` Fig. 3, `2` Fig. 4, `3` Fig. 5, `D` Fig. 6, `W` Fig. 7, `4` Fig. B.1. |
| `mechanism_v9.py` | Test of the mechanism of Section 3.2 on the saved predictions: does the anchor's gain grow with the offset of the last value from the window mean? (plan: `v9_plan.md`, `v9_plan_note.md`) |
| `extra_numbers.py` | Numbers that no table file holds directly: the five-seed means of Table 3, the extended-series subgroups of Section 5.4 and Appendix A.6, C-LSTM+RevIN (val. *w*) per *K*, the financial-series RelRMSE by *K* of Appendix A.6, the three-version means and Holm counts of the affine control (Table 3, Section 5.1), the per-cell anchor results of Table B.5, and the mean ranks of Table 6 with the anchored versions and the longest window (Rank\*). |
| `paper_results/` | Per-run metrics (`runs/`) and every table and test file (`tables/`) behind the numbers in the paper, including those of the workload case study (`work_cpu`, `work_mem`; tables `v10_work_*.csv`). |

Comments and Markdown cells in the notebooks are in Korean; code, variable names and outputs are in English.

## Setup

Python 3.12. Install PyTorch for your CUDA version first (https://pytorch.org/get-started/locally/), then

```
pip install -r requirements.txt
```

The zero-shot baselines need their own environment:

```
python -m venv .venv_fm
.venv_fm/bin/pip install -r requirements-fm.txt        # Windows: .venv_fm\Scripts\pip
```

Their weights (`amazon/chronos-bolt-base`, `google/timesfm-2.5-200m-pytorch`) are downloaded from Hugging Face on first use.

## Data

All series are public and are downloaded by the notebooks into `data/`: S&P 500 and KOSPI daily closes (2015–2025) through Yahoo Finance, ETTh1/ETTh2 from https://github.com/zhouhaoyi/ETDataset, Exchange and Electricity from https://github.com/laiguokun/multivariate-time-series-data, and the Monash series from Zenodo (https://forecastingdata.org). The three synthetic processes are generated with a fixed seed. If a download is blocked, the notebooks print the address to fetch by hand.

The two server-workload series of the case study (Kim, Song et al., IEEE Trans. Cloud Comput. 12(2), 2024, https://doi.org/10.1109/TCC.2024.3400859) are confidential data of the semiconductor manufacturer and are available from the corresponding author on reasonable request, subject to the data owner's approval. With the files `work_cpu.csv` and `work_mem.csv` (columns `step`, `value`) in a folder, set `MWM_PRIVATE_DIR` to that folder; without it the case-study phases do nothing. Their per-run metrics and tables are in `paper_results/`.

## Reproducing the paper

1. **Stage 1.** Run `mwm_experiments_v4.ipynb` top to bottom with `QUICK = False` (set `QUICK = True` first for a short check run).
2. **Stage 2.** From the same folder, import stage 1 and run the experiments:

   ```
   MWM_PHASES=import python run_v5.py
   MWM_PHASES=main,extended,synthetic,rolling,sensitivity MWM_N_WORKERS=4 MWM_WORKER=k python run_v5.py   # k = 0..3, one process each
   ```

   Runs already recorded are skipped, so an interrupted process can simply be started again.
3. **Zero-shot baselines.** `python fm_v5.py` in the `.venv_fm` environment.
4. **Analysis.** `MWM_PHASES=efficiency,attention MWM_ANALYSIS=1 python run_v5.py` writes all tables and tests to `results_v5/tables/`.
5. **Stage 3.** `MWM_PHASES6=e1,e2,e3,e5 MWM_N_WORKERS=6 MWM_WORKER=k python run_v6.py` (k = 0..5), then `MWM_PHASES6=locality,analysis python run_v6.py`; `launch_v6.ps1` does both on Windows. The anchor controls follow with `MWM_PHASES6=e3,e6,e8` on the same workers and `MWM_PHASES6=analysis7,analysis8` once they finish; `python changepoint_v8.py` then writes the change-point tables. The control that separates the centre from RevIN's affine parameters runs with `MWM_PHASES6=e9` and `MWM_PHASES6=analysis9`; `python mechanism_v9.py` writes the mechanism test. The tables `v6_*.csv` to `v9_*.csv`, `locality.csv` and `truncation.csv` are written to `results_v5/tables/`. The workload case study runs, with `MWM_PRIVATE_DIR` set, as `MWM_PHASES6=e10` on the same workers, `python fm_v5.py --datasets work_cpu,work_mem` in the `.venv_fm` environment and `MWM_PHASES6=analysis10`, which writes `v10_work_*.csv`.
6. **Figures.** `python make_figs.py . figures 1AC23DW4`. `FIG_EXT=pdf` writes vector files. `python extra_numbers.py paper_results` recomputes the remaining numbers.

On Windows, set the variables with `set NAME=value` (cmd) or `$env:NAME="value"` (PowerShell). The stage-2 phases took about 7 h with four worker processes on one NVIDIA RTX 5090 (PyTorch 2.11, CUDA 12.8).

## Method names in the result files

| Name in files | Name in the paper |
|:--|:--|
| `proposed` | BackScan, i.e. `MWMv5(norm="wen", gate="hazard", loss="mix", enc="lagattn")` |
| `proposed_clstm` | w/o A (C-LSTM encoder) |
| `abl_noW`, `abl_noH`, `abl_noM` | w/o W (RevIN), w/o H (softmax gate), w/o M (MSE loss) |
| `abl_fwd`, `abl_uniform`, `abl_last` | Forward reading, Uniform weights, Longest window only |
| `mwm_v4` | MWM-Att |
| `clstm_valsel` | C-LSTM+RevIN (val. *w*), chosen among the fixed-window runs `cw2` … `cw100` |
| `mtw`, `mtw_noweight` | MTW ensemble, weighted / unweighted |
| `chronos_bolt`, `timesfm25` | Chronos-Bolt-Base, TimesFM 2.5 (zero-shot) |
| `nlinear`, `bs1w{w}`, `bs_sub4` | NLinear; BackScan with one window of size *w*; softmax over four nested windows |
| `n_anchor`, `n_anchstd`, `n_global3` (`_last`) | Input controls: anchor only, anchor + prefix scale, whole-window statistics (with the longest window as read-out) |
| `abl_noH_ck` | Softmax gate at *K* = 100 with saved checkpoints, for the locality check |
| `lagsel`, `msar` | Lag selection and two-regime Markov-switching regression on the synthetic paths `syn_switch*_p{seed}` |
| `patchtst_anc`, `timemixer_anc`, `nhits_anc`, `clstm_anc`, `cyclenet_anc` | PatchTST, TimeMixer, N-HiTS, C-LSTM (*w* = *K*) and CycleNet with the last-value anchor in place of their mean centring |
| `abl_fwd_anc`, `proposed_clstm_big` | Forward reading with the last-value anchor; C-LSTM encoder with hidden size 132 (75 k parameters) |

The saved predictions behind the bootstrap tests (about 1.3 GB) are not included here and are available from the authors.

## License and citation

MIT License (see `LICENSE`). Please cite the paper if you use this code (`CITATION.cff`).
