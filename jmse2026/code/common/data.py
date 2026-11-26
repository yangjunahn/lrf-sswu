import re
from pathlib import Path

import numpy as np
import pandas as pd

DOF_NAMES = ["Surge", "Sway", "Heave", "Roll", "Pitch", "Yaw"]
DOF_UNITS = ["m", "m", "m", "deg", "deg", "deg"]
RECORD_LENGTH = 10000
SAMPLING_INTERVAL = 0.5
IN_LEN = 128
OUT_LEN = 64
EVAL_STRIDE = 16
BASE_SEED = 42
TEST_RATIO = 0.15
VAL_RATIO = 0.15


def list_motion_files(data_dir):
    return sorted(p for p in Path(data_dir).glob("*.csv") if not p.name.startswith("Wave_"))


def parse_condition(name):
    m = re.match(r"(\d+)_Tm_([\d.]+)_HS_([\d.]+)_V_([\d.]+)\.csv", name)
    return dict(heading=float(m.group(1)), Tm=float(m.group(2)), Hs=float(m.group(3)), V=float(m.group(4)))


def load_records(data):
    data = Path(data)
    if data.suffix == ".npy":
        records = np.load(data, mmap_mode="r")
        assert records.ndim == 3 and records.shape[1:] == (RECORD_LENGTH, 6)
        return records
    files = list_motion_files(data)
    records = np.empty((len(files), RECORD_LENGTH, 6), dtype=np.float32)
    for i, path in enumerate(files):
        frame = pd.read_csv(path)
        values = frame.iloc[:RECORD_LENGTH, 1:7].to_numpy(dtype=np.float64)
        assert values.shape == (RECORD_LENGTH, 6)
        records[i] = values.astype(np.float32)
    return records


def fixed_split(num_conditions):
    order = np.arange(num_conditions)
    np.random.default_rng(BASE_SEED).shuffle(order)
    n_test = max(1, int(round(num_conditions * TEST_RATIO)))
    n_val = max(1, int(round(num_conditions * VAL_RATIO)))
    test = np.sort(order[:n_test])
    val = np.sort(order[n_test:n_test + n_val])
    pool = np.sort(order[n_test + n_val:])
    return pool, val, test


def run_seed(size, repeat):
    return BASE_SEED + size * 100 + repeat


def select_train_conditions(pool, size, repeat):
    seed = run_seed(size, repeat)
    return np.sort(np.random.default_rng(seed).choice(pool, size=size, replace=False))


def window_index(conditions, in_len=IN_LEN, out_len=OUT_LEN, stride=EVAL_STRIDE):
    starts = [t for t in range(IN_LEN, RECORD_LENGTH - out_len + 1, stride) if t >= in_len]
    return np.asarray([(int(c), t) for c in conditions for t in starts], dtype=np.int64)


def fit_scaler(records, conditions):
    selected = np.concatenate([records[int(c)] for c in conditions], axis=0)
    mean = selected.mean(axis=0).astype(np.float32)
    std = selected.std(axis=0).astype(np.float32)
    std[std == 0] = 1
    return mean, std
