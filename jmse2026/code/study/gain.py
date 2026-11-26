import argparse
import importlib
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from common.data import IN_LEN, OUT_LEN, load_records

from .base import noise_record, noisy_history, test_windows
from .networks import MODELS
from .statistical import VARIANTS

EPSILONS = (1e-9, 1e-8)
PICK = (100, 250, 400, 550)
_STATE = {}


def gain_windows(num_conditions):
    test, index, position, _ = test_windows(num_conditions)
    per_condition = len(index) // len(test)
    keep = np.isin(np.arange(len(index)) % per_condition, PICK)
    return index[keep]


def relative_change(base, changed, scale, epsilon):
    return np.sqrt(np.mean(np.square((changed - base) / scale[:, None, :]), axis=(1, 2))) / epsilon


def _statistical(task):
    data, variant, rows = task
    if "records" not in _STATE:
        _STATE["records"] = load_records(data)
    records = _STATE["records"]
    predictor, history, kwargs = VARIANTS[variant]
    out = np.zeros((len(rows), len(EPSILONS)))
    for i, (c, t) in enumerate(rows):
        c, t = int(c), int(t)
        length = min(history, t)
        noise = noise_record(c)
        scale = np.asarray(records[c, t - IN_LEN:t], dtype=np.float64).std(axis=0)[None]
        base = predictor(noisy_history(records, noise, c, t, length, 0.0)[None], OUT_LEN, **kwargs)
        for e, epsilon in enumerate(EPSILONS):
            changed = predictor(noisy_history(records, noise, c, t, length, epsilon)[None], OUT_LEN, **kwargs)
            out[i, e] = relative_change(base, changed, scale, epsilon)[0]
    return out


def statistical_gain(data, variant, rows, workers):
    tasks = [(str(data), variant, rows[i:i + 16]) for i in range(0, len(rows), 16)]
    with ProcessPoolExecutor(workers) as executor:
        return np.concatenate(list(executor.map(_statistical, tasks, chunksize=1)))


def network_gain(records, model_name, checkpoint, rows, batch=64):
    import torch

    torch.set_num_threads(int(os.environ.get("GAIN_THREADS", "2")))
    module, name = MODELS[model_name]
    module = importlib.import_module(module)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = getattr(module, name)(**module.CONFIG)
    model.load_state_dict(state["model_state_dict"])
    model.double().eval()
    mean = np.asarray(state["data_mean"], dtype=np.float64)
    std = np.asarray(state["data_std"], dtype=np.float64)
    offsets = np.arange(-IN_LEN, 0)
    clean = np.asarray(records[rows[:, 0, None], rows[:, 1, None] + offsets], dtype=np.float64)
    scale = clean.std(axis=1)
    unit = np.stack([noise_record(int(c))[t - IN_LEN:t] for c, t in rows])

    def run(x):
        parts = []
        with torch.no_grad():
            for a in range(0, len(x), batch):
                parts.append(model(torch.from_numpy((x[a:a + batch] - mean) / std)).numpy())
        return np.concatenate(parts) * std + mean

    base = run(clean)
    gain = np.stack([relative_change(base, run(clean + epsilon * scale[:, None, :] * unit), scale, epsilon) for epsilon in EPSILONS], axis=1)
    model.float()
    mean32, std32 = mean.astype(np.float32), std.astype(np.float32)
    parts = []
    with torch.no_grad():
        for a in range(0, len(clean), batch):
            parts.append(model(torch.from_numpy((clean[a:a + batch].astype(np.float32) - mean32) / std32)).numpy())
    single = np.concatenate(parts).astype(np.float64) * std + mean
    return gain, relative_change(base, single, scale, 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--variants", default="")
    parser.add_argument("--network", action="append", default=[], help="label=MODEL:checkpoint")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    records = load_records(args.data)
    rows = gain_windows(len(records))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table = []

    def add(label, gain, single=None):
        for e, epsilon in enumerate(EPSILONS):
            g = gain[:, e]
            table.append(dict(predictor=label, epsilon=epsilon, windows=len(g), gain_median=np.median(g), gain_q25=np.percentile(g, 25),
                              gain_q75=np.percentile(g, 75), gain_q90=np.percentile(g, 90), gain_max=g.max(),
                              single_precision_change_median=np.nan if single is None else np.median(single),
                              single_precision_change_q90=np.nan if single is None else np.percentile(single, 90)))
        pd.DataFrame(table).to_csv(out, index=False)
        print(label, [f"{np.median(gain[:, e]):.3g}" for e in range(len(EPSILONS))], flush=True)

    for variant in [v for v in args.variants.split(",") if v]:
        add(variant, statistical_gain(args.data, variant, rows, args.workers))
    for item in args.network:
        label, rest = item.split("=", 1)
        model_name, checkpoint = rest.split(":", 1)
        add(label, *network_gain(np.asarray(records), model_name, checkpoint, rows))


if __name__ == "__main__":
    main()
