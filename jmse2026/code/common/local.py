import json
import os
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import IN_LEN, OUT_LEN, fixed_split, load_records, window_index
from .metrics import MetricAccumulator

_STATE = {}


def _work(task):
    data, predictor, kwargs, history, index = task
    if "records" not in _STATE:
        _STATE["records"] = load_records(data)
    records = _STATE["records"]
    accumulator = MetricAccumulator(OUT_LEN)
    groups = {}
    for i, (c, t) in enumerate(index):
        groups.setdefault(min(history, int(t)), []).append(i)
    for length, ids in groups.items():
        past = np.stack([records[index[i, 0], index[i, 1] - length:index[i, 1]] for i in ids]).astype(np.float64)
        future = np.stack([records[index[i, 0], index[i, 1]:index[i, 1] + OUT_LEN] for i in ids]).astype(np.float64)
        accumulator.update(predictor(past, OUT_LEN, **kwargs), future)
    return accumulator


def evaluate_local(data, predictor, kwargs, history, out_dir, split="test", workers=8, chunk=256, subsample=1):
    records = load_records(data)
    pool, val, test = fixed_split(len(records))
    index = window_index(test if split == "test" else val, in_len=IN_LEN)[::subsample]
    tasks = [(str(data), predictor, kwargs, history, index[i:i + chunk]) for i in range(0, len(index), chunk)]
    total = MetricAccumulator(OUT_LEN)
    started = time.time()
    if workers > 1:
        with ProcessPoolExecutor(workers) as executor:
            for part in executor.map(_work, tasks, chunksize=1):
                total.merge(part)
    else:
        for task in tasks:
            total.merge(_work(task))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total.table().to_csv(out_dir / "test_metrics.csv", index=False)
    total.lead_table().to_csv(out_dir / "lead_time_rmse.csv", index=False)
    summary = dict(total.summary(), split=split, history=history, config=kwargs, seconds=time.time() - started)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return total
