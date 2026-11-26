import numpy as np

from common.data import EVAL_STRIDE, IN_LEN, OUT_LEN, RECORD_LENGTH, fixed_split, window_index

NOISE_SEED = 20261126
LEVELS = (0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
SUBSET = 4


def test_windows(num_conditions):
    _, _, test = fixed_split(num_conditions)
    index = window_index(test, IN_LEN, OUT_LEN, EVAL_STRIDE)
    per_condition = len(index) // len(test)
    position = np.repeat(np.arange(len(test)), per_condition)
    assert np.array_equal(test[position], index[:, 0])
    subset = (np.arange(len(index)) % per_condition) % SUBSET == 0
    return test, index, position, subset


def noise_record(condition):
    return np.random.default_rng([NOISE_SEED, int(condition)]).standard_normal((RECORD_LENGTH, 6))


def noisy_history(records, noise, condition, origin, length, level):
    clean = np.asarray(records[condition, origin - length:origin], dtype=np.float64)
    if level == 0:
        return clean
    scale = np.asarray(records[condition, origin - IN_LEN:origin], dtype=np.float64).std(axis=0)
    return clean + level * scale * noise[origin - length:origin]


def target_moments(records, index, position, num_conditions):
    total = np.zeros((num_conditions, 6))
    square = np.zeros((num_conditions, 6))
    count = np.zeros(num_conditions)
    for (c, t), p in zip(index, position):
        y = np.asarray(records[c, t:t + OUT_LEN], dtype=np.float64)
        total[p] += y.sum(axis=0)
        square[p] += np.square(y).sum(axis=0)
        count[p] += 1
    return total, square, count


def pooled_r2(sse, total, square, count):
    n = count.sum() * OUT_LEN
    err = sse.sum(axis=(0, 1))
    variance = square.sum(axis=0) - total.sum(axis=0) ** 2 / n
    return float((1 - err / variance).mean())
