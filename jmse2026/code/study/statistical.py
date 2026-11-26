import argparse
import os
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from acf.predictor import predict_acf
from common.data import IN_LEN, OUT_LEN, load_records
from dmd.predictor import predict_dmd

from .base import LEVELS, noise_record, noisy_history, pooled_r2, target_moments, test_windows

VARIANTS = {
    "ACF_common": (predict_acf, 128, dict(order=64, ridge=1e-3)),
    "DMD_common": (predict_dmd, 128, dict(delay=32, rank=96, stabilize=True)),
    "ACF_long": (predict_acf, 2048, dict(order=128, ridge=1e-3)),
    "DMD_long": (predict_dmd, 1024, dict(delay=8, rank=48, stabilize=True)),
}
_STATE = {}


def _work(task):
    data, variant, level, rows = task
    if "records" not in _STATE:
        _STATE["records"] = load_records(data)
        _STATE["noise"] = {}
    records, cache = _STATE["records"], _STATE["noise"]
    predictor, history, kwargs = VARIANTS[variant]
    error = np.zeros((len(rows), OUT_LEN, 6))
    groups = {}
    for i, (c, t) in enumerate(rows):
        groups.setdefault(min(history, int(t)), []).append(i)
    for length, ids in groups.items():
        past = []
        for i in ids:
            c, t = int(rows[i, 0]), int(rows[i, 1])
            if level > 0 and c not in cache:
                if len(cache) > 8:
                    cache.clear()
                cache[c] = noise_record(c)
            past.append(noisy_history(records, cache.get(c), c, t, length, level))
        future = np.stack([np.asarray(records[rows[i, 0], rows[i, 1]:rows[i, 1] + OUT_LEN], dtype=np.float64) for i in ids])
        error[ids] = np.square(predictor(np.stack(past), OUT_LEN, **kwargs) - future)
    return error


def evaluate(data, variant, level, index, position, num_conditions, workers, chunk=128):
    tasks = [(str(data), variant, level, index[i:i + chunk]) for i in range(0, len(index), chunk)]
    sse = np.zeros((num_conditions, OUT_LEN, 6))
    start = 0
    with ProcessPoolExecutor(workers) as executor:
        for error in executor.map(_work, tasks, chunksize=1):
            np.add.at(sse, position[start:start + len(error)], error)
            start += len(error)
    return sse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--variant", required=True, choices=list(VARIANTS))
    parser.add_argument("--out", required=True)
    parser.add_argument("--levels", default=",".join(str(v) for v in LEVELS))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    levels = [float(v) for v in args.levels.split(",")]
    assert levels[0] == 0
    records = load_records(args.data)
    test, index, position, subset = test_windows(len(records))
    num = len(test)
    started = time.time()
    sse_all = evaluate(args.data, args.variant, 0.0, index, position, num, args.workers)
    print(f"{args.variant} level 0 all windows: {time.time() - started:.0f} s", flush=True)
    sse_sub = np.zeros((len(levels), num, OUT_LEN, 6))
    for i, level in enumerate(levels):
        sse_sub[i] = evaluate(args.data, args.variant, level, index[subset], position[subset], num, args.workers)
        print(f"{args.variant} level {level} subset: {time.time() - started:.0f} s", flush=True)
    total_all, square_all, count_all = target_moments(records, index, position, num)
    total_sub, square_sub, count_sub = target_moments(records, index[subset], position[subset], num)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, variant=args.variant, levels=np.asarray(levels), test_conditions=test, sse_all=sse_all, sse_sub=sse_sub,
                        count_all=count_all, count_sub=count_sub, total_all=total_all, square_all=square_all,
                        total_sub=total_sub, square_sub=square_sub)
    print(f"{args.variant} mean R2 all windows {pooled_r2(sse_all, total_all, square_all, count_all):.6f}; "
          f"subset by level {[round(pooled_r2(s, total_sub, square_sub, count_sub), 4) for s in sse_sub]}", flush=True)


if __name__ == "__main__":
    main()
