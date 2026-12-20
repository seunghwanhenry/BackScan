# BackScan

Code and result files for the paper

> J.W. Kim, S. Song, J.-G. Baek, *BackScan: Encoding every look-back window in one backward pass for nonstationary time-series forecasting*, manuscript in preparation.

BackScan reads the look-back window backwards, newest observation first, with a prefix-causal encoder, so that one pass yields exact encodings of all nested windows $1, \ldots, K$. Window-exact normalization makes each window-specific forecast independent of observations outside its window, and a stick-breaking hazard gate mixes the window-specific Gaussian forecasts.

## Contents

| File | Purpose |
|:--|:--|
| `mwm_experiments_v4.ipynb` | Stage 1: data download and the baselines naive, ARIMA, DLinear, PatchTST, PatchTST-L, NS-Transformer, N-HiTS, C-LSTM(+RevIN) with fixed windows, the MTW ensemble and MWM-Att (called `proposed` in this notebook). Writes `results_v4/`. |
| `mwm_experiments_v5.ipynb` | Stage 2: BackScan, its ablations, CycleNet and TimeMixer; imports the stage-1 runs; analysis cells for all tables and tests of the paper. Writes `results_v5/`. |
| `run_v5.py` | Runs the stage-2 notebook without Jupyter, optionally split over several processes. |
| `fm_v5.py` | Zero-shot Chronos-Bolt-Base and TimesFM 2.5 baselines; adds their runs to `results_v5/`. |
| `pilot_v5.py` | Validation-set pilot that fixed the BackScan configuration before the main study. |
| `make_figs.py` | Figures 1–4 of the paper from the result tables. |
| `paper_results/` | Per-run metrics (`runs/`) and every table and test file (`tables/`) behind the numbers in the paper. |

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
5. **Figures.** `python make_figs.py . figures 1234`.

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

The saved predictions behind the bootstrap tests (about 1.3 GB) are not included here and are available from the authors.

## License and citation

MIT License (see `LICENSE`). Please cite the paper if you use this code (`CITATION.cff`).
