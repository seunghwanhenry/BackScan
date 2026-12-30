"""Private series of the v10 case study (plan: v10_plan.md); the data are not distributed with this code.

Server workload of one virtual machine in the private cloud of a semiconductor manufacturer (Kim, Song et al., IEEE
Trans. Cloud Comput. 12(2), 2024): CPU and memory workload in %, 10,877 consecutive 5-minute steps, raw values.
The series are read only when the environment variable MWM_PRIVATE_DIR names the folder that holds work_cpu.csv and
work_mem.csv (columns step, value). Without it the v10 phases do nothing. The data are available from the
corresponding author on reasonable request, subject to the data owner's approval.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

WORK = {"work_cpu": "Server CPU workload", "work_mem": "Server memory workload"}


def load_private():
    """{name: values} for the private series found under MWM_PRIVATE_DIR; {} when it is not set."""
    folder = os.environ.get("MWM_PRIVATE_DIR")
    out = {}
    if not folder:
        return out
    for name in WORK:
        f = Path(folder) / f"{name}.csv"
        if f.exists():
            v = pd.read_csv(f)["value"].to_numpy(float)
            if np.isnan(v).any():
                raise ValueError(f"{name}: missing values")
            out[name] = v
    return out
