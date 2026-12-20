"""Run mwm_experiments_v5.ipynb without Jupyter, optionally split over several processes.

The notebook's code cells are executed in order. Settings come from environment variables that the notebook reads:
    MWM_PHASES        comma-separated phases, e.g. "main,synthetic"
    MWM_WORKER        index of this process (0-based)          MWM_N_WORKERS   number of processes
    MWM_QUICK         "1" for the short check run              MWM_TORCH_THREADS  CPU threads per process
    MWM_ANALYSIS      "1" to also run the result cells (tables, tests, figures) after the experiment cell

Typical use (from the folder that holds the notebook, data/ and results_v4/):
    MWM_PHASES=import python run_v5.py
    MWM_PHASES=main,synthetic,extended,rolling,sensitivity MWM_N_WORKERS=6 MWM_WORKER=k python run_v5.py   (k = 0..5)
    MWM_PHASES=efficiency,attention MWM_ANALYSIS=1 python run_v5.py
"""
import json
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
if os.name == "nt":   # Windows: opt this process out of background power throttling (EcoQoS), which slows long runs
    try:
        import ctypes
        from ctypes import wintypes

        class _PPT(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
        _s = _PPT(1, 1, 0)
        ctypes.windll.kernel32.SetProcessInformation(ctypes.windll.kernel32.GetCurrentProcess(), 4,
                                                     ctypes.byref(_s), ctypes.sizeof(_s))
    except Exception:
        pass
nb_path = sys.argv[1] if len(sys.argv) > 1 else "mwm_experiments_v5.ipynb"
cells = [c for c in json.load(open(nb_path, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
analysis = os.environ.get("MWM_ANALYSIS", "0") == "1"
G = {"__name__": "__main__", "display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x)}
for c in cells:
    src = "\n".join(l for l in "".join(c["source"]).split("\n") if not l.lstrip().startswith(("%", "!")))
    exec(compile(src, f"<{nb_path} cell>", "exec"), G)
    if "for phase in PHASES" in src and not analysis:
        break
