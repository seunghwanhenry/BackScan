"""Run the v6 experiments (v6_ext.py) on top of mwm_experiments_v5.ipynb, without Jupyter.

The v5 notebook's code cells are executed up to, but not including, its phase loop; v6_ext.py then runs the phases in
MWM_PHASES6. Results are appended to results_v5 (runs*.csv, preds/, ckpt/, tables/) under new method names.
    MWM_PHASES6     comma-separated v6 phases: e1, e2, e3, e5, locality   (default "e1,e2,e3,e5")
    MWM_WORKER      index of this process (0-based)      MWM_N_WORKERS   number of processes
    MWM_QUICK       "1" for the short check run (results_quick_v5)
Typical use (from the folder that holds the notebook, data/ and results_v5/): see launch_v6.ps1.
"""
import json
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MWM_PHASES", "none")
if os.name == "nt":   # Windows: opt this process out of background power throttling (EcoQoS)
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
here = os.path.dirname(os.path.abspath(__file__))
nb_path = os.path.join(here, "mwm_experiments_v5.ipynb")
ext_path = os.path.join(here, "v6_ext.py")
cells = [c for c in json.load(open(nb_path, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
G = {"__name__": "__main__", "display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x)}
for c in cells:
    src = "\n".join(l for l in "".join(c["source"]).split("\n") if not l.lstrip().startswith(("%", "!")))
    if "for phase in PHASES" in src:
        break
    exec(compile(src, f"<{nb_path} cell>", "exec"), G)
exec(compile(open(ext_path, encoding="utf-8").read(), ext_path, "exec"), G)
