"""Zero-shot foundation-model baselines for the v5 experiments: Chronos-Bolt-Base and TimesFM 2.5 (200M).

No training: for every test origin of every dataset, the model gets up to CTX past raw values and forecasts
1..16 steps directly. The test origins and truth are those of the notebook's SplitData, so the results join the
notebook's tables and tests (method names chronos_bolt, timesfm25; one deterministic run, seed 0).

Run from the Paper folder with the Python of .venv_fm:
    .venv_fm\\Scripts\\python.exe fm_v5.py [--models chronos_bolt,timesfm25] [--datasets etth2] [--quick]
"""
import argparse
import json
import os
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="chronos_bolt,timesfm25")
ap.add_argument("--datasets", default="all")
ap.add_argument("--ctx", type=int, default=512)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--quick", action="store_true")
ARGS = ap.parse_args()
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["MWM_QUICK"] = "1" if ARGS.quick else "0"
os.environ["MWM_N_WORKERS"], os.environ["MWM_WORKER"] = "1", "9"          # worker 9: never rewrites config.json

_cells = {i: "".join(c["source"]) for i, c in
          enumerate(json.load(open("mwm_experiments_v5.ipynb", encoding="utf-8"))["cells"]) if c["cell_type"] == "code"}


def _cell_with(text):
    hits = [s for s in _cells.values() if text in s]
    assert len(hits) == 1, text
    return "\n".join(l for l in hits[0].split("\n") if not l.lstrip().startswith(("%", "!")))


for marker in ["import copy, json, math", "QUICK =", "def load_dataset", "class SplitData", "def rmse(y, p)"]:
    exec(_cell_with(marker), globals())

import torch  # noqa: E402  (already imported by the notebook cell)

FM_CSV = RESULTS_DIR / "runs_fm.csv"
CTX, HMAX = ARGS.ctx, max(HORIZONS)


def load_chronos():
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-base", device_map=DEVICE, torch_dtype=torch.float32)

    def fc(contexts):
        q, _ = pipe.predict_quantiles([torch.tensor(c, dtype=torch.float32) for c in contexts],
                                      prediction_length=HMAX, quantile_levels=[0.5])
        return q[..., 0].float().cpu().numpy()
    return fc


def load_timesfm():
    import timesfm
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    model.compile(timesfm.ForecastConfig(max_context=CTX, max_horizon=max(HMAX, 16), normalize_inputs=True,
                                         per_core_batch_size=64, use_continuous_quantile_head=True,
                                         force_flip_invariance=True, infer_is_positive=False,
                                         fix_quantile_crossing=True))

    def fc(contexts):
        point, _ = model.forecast(horizon=HMAX, inputs=[np.asarray(c, dtype=np.float32) for c in contexts])
        return np.asarray(point)[:len(contexts), :HMAX]           # forecast() pads the batch; drop the padding
    return fc


LOADERS = {"chronos_bolt": load_chronos, "timesfm25": load_timesfm}


def dataset_plan():
    plan = [(d, WINDOWS) for d in MAIN_DATASETS + SYN_DATASETS] + [(d, EXT_WINDOWS) for d in EXT_DATASETS]
    import importlib.util                                    # v10 case study: only when MWM_PRIVATE_DIR is set
    spec = importlib.util.spec_from_file_location("private_series", Path("private_series.py").resolve())
    private_series = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(private_series)
    for name, v in private_series.load_private().items():
        SERIES[name] = (v[-MAX_SERIES_LEN:] if QUICK else v, None)
        plan.append((name, EXT_WINDOWS))
    for base in ROLL_DATASETS:
        if base not in SERIES:
            continue
        v = SERIES[base][0]
        for end in ROLL_ENDS:
            name = f"{base}_roll{int(round(end * 100))}"
            SERIES[name] = (v[:int(round(end * len(v)))], None)
            plan.append((name, [ROLL_K]))
        if base not in MAIN_DATASETS:
            plan.append((base, [ROLL_K]))
    out, seen = [], set()
    for d, Ks in plan:
        if d in SERIES and (ARGS.datasets == "all" or d in ARGS.datasets.split(",")):
            Ks = [K for K in Ks if (d, K) not in seen]
            seen |= {(d, K) for K in Ks}
            if Ks:
                out.append((d, Ks))
    return out


def done_keys():
    if not FM_CSV.exists():
        return set()
    r = pd.read_csv(FM_CSV, usecols=["dataset", "K", "method"])
    return set(zip(r.dataset, r.K.astype(int), r.method))


def save_npz(path, **arrays):
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def main():
    done = done_keys()
    plan = dataset_plan()
    print(f"{len(plan)} datasets; context {CTX}; horizon {HMAX}")
    for meth in ARGS.models.split(","):
        fc = None
        for name, Ks in plan:
            todo = [K for K in Ks if (name, K, meth) not in done]
            if not todo:
                continue
            if fc is None:
                t = time.perf_counter()
                fc = LOADERS[meth]()
                print(f"[{meth}] loaded in {time.perf_counter() - t:.0f}s")
            raw = np.asarray(SERIES[name][0], dtype=np.float64)
            sd0 = SplitData(raw, min(todo))
            t0s = sd0.target_idx[sd0.rows("test")]                  # same test targets for every K
            t = time.perf_counter()
            P = np.concatenate([fc([raw[max(0, o - CTX):o] for o in t0s[i:i + ARGS.batch]])
                                for i in range(0, len(t0s), ARGS.batch)])
            secs = time.perf_counter() - t
            for K in todo:
                sd = SplitData(raw, K)
                te = sd.rows("test")
                assert np.array_equal(sd.target_idx[te], t0s)
                Yt = sd.test_truth(HMAX)
                y_train = sd.series_raw[:sd.val_start]
                pdir = PRED_DIR / name / f"K{K}"
                pdir.mkdir(parents=True, exist_ok=True)
                save_npz(pdir / f"{meth}_s0.npz", P=P.astype(np.float32))
                rows = []
                for h in HORIZONS:
                    ok = ~np.isnan(Yt[:, h - 1]) & ~np.isnan(P[:, h - 1])
                    if not ok.any():
                        continue
                    rows.append({"dataset": name, "K": K, "method": meth, "seed": 0, "horizon": h, "n_eff": int(ok.sum()),
                                 **all_metrics(Yt[ok, h - 1], P[ok, h - 1], y_train), "train_time_s": secs,
                                 "pred_std_ratio": float(np.nanstd(P[:, 0]) / np.std(Yt[:, 0])), "phase": "fm",
                                 "note": f"zero-shot, context {CTX}"})
                pd.DataFrame(rows).reindex(columns=RUN_COLUMNS_FM).to_csv(FM_CSV, mode="a", header=not FM_CSV.exists(),
                                                                          index=False)
            r1 = rmse(Yt[:, 0], P[:, 0])
            print(f"[{meth}] {name} K={todo}  n={len(t0s)}  RMSE(h=1) {r1:.5g}  {secs:.1f}s", flush=True)


RUN_COLUMNS_FM = ["dataset", "K", "method", "seed", "horizon", "n_eff", "RMSE", "MAE", "R2", "MAPE", "MASE",
                  "train_time_s", "best_epoch", "epochs_run", "sec_per_epoch", "val_mse", "peak_mem_mb", "n_params",
                  "pred_std_ratio", "phase", "note"]

if __name__ == "__main__":
    main()
