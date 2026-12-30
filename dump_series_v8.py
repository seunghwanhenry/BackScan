"""Write logs_v6/series_v8.npz: the 29 public series exactly as the experiments read them (needed by mechanism_v9.py
and mechanism_v11.py). Run from the repository root, after the datasets have been downloaded by the notebook:
    python dump_series_v8.py
It executes the set-up cells of mwm_experiments_v5.ipynb (no training) and saves the raw series of MAIN_DATASETS and
EXT_DATASETS. The private workload series are not included; mechanism_v11.py reads them through private_series.py.
"""
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["MWM_PHASES"] = "none"
os.environ["MWM_QUICK"] = "0"
HERE = Path(__file__).resolve().parent
os.chdir(HERE)
cells = [c for c in json.load(open(HERE / "mwm_experiments_v5.ipynb", encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
G = {"__name__": "__main__", "display": lambda x: None}
for c in cells:
    src = "\n".join(l for l in "".join(c["source"]).split("\n") if not l.lstrip().startswith(("%", "!")))
    if "for phase in PHASES" in src:
        break
    exec(compile(src, "<nb>", "exec"), G)
out = {}
for name in G["MAIN_DATASETS"] + G["EXT_DATASETS"]:
    v, _ = G["load_dataset"](name)
    out[name] = np.asarray(v, float)
(HERE / "logs_v6").mkdir(exist_ok=True)
np.savez_compressed(HERE / "logs_v6" / "series_v8.npz", **out)
print("dumped", len(out), "series:", ", ".join(out))
