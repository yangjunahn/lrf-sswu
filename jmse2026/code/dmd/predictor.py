import numpy as np


def delay_states(centered, delay):
    count, length, num_dof = centered.shape
    num_states = length - delay + 1
    stacked = np.stack([centered[:, delay - 1 - j:delay - 1 - j + num_states, :] for j in range(delay)], axis=2)
    return stacked.reshape(count, num_states, delay * num_dof).transpose(0, 2, 1)


def reduced_operator(states, rank):
    x, y = states[:, :, :-1], states[:, :, 1:]
    rank = min(rank, x.shape[1], x.shape[2])
    u, s, vh = np.linalg.svd(x, full_matrices=False)
    u_r, s_r, v_r = u[:, :, :rank], s[:, :rank], vh[:, :rank, :].transpose(0, 2, 1)
    s_inv = 1.0 / np.maximum(s_r, 1e-10 * s_r[:, :1])
    operator = np.einsum("nir,nij,njk->nrk", u_r, y, v_r) * s_inv[:, None, :]
    last = np.einsum("nir,ni->nr", u_r, states[:, :, -1])
    return operator, u_r, last


def stabilize_eigenvalues(eigenvalues):
    magnitude = np.abs(eigenvalues)
    return np.where(magnitude > 1.0, eigenvalues / magnitude, eigenvalues)


def predict_dmd(history, out_len, delay=32, rank=96, stabilize=True):
    count, length, num_dof = history.shape
    mean = history.mean(axis=1, keepdims=True)
    centered = history - mean
    operator, u_r, state = reduced_operator(delay_states(centered, delay), rank)
    prediction = np.zeros((count, out_len, num_dof))
    if stabilize:
        eigenvalues, eigenvectors = np.linalg.eig(operator)
        eigenvalues = stabilize_eigenvalues(eigenvalues)
        amplitude = np.linalg.solve(eigenvectors, state.astype(complex)[..., None])[..., 0]
        modes = np.einsum("nir,nrk->nik", u_r[:, :num_dof, :].astype(complex), eigenvectors)
        for k in range(out_len):
            amplitude = amplitude * eigenvalues
            prediction[:, k, :] = np.einsum("nir,nr->ni", modes, amplitude).real
    else:
        for k in range(out_len):
            state = np.einsum("nrk,nk->nr", operator, state)
            prediction[:, k, :] = np.einsum("nir,nr->ni", u_r[:, :num_dof, :], state)
    prediction = prediction + mean
    limit = 10.0 * np.abs(centered).max(axis=1, keepdims=True) + 1e-9
    prediction = np.where(np.isfinite(prediction), prediction, mean)
    return np.clip(prediction, mean - limit, mean + limit)


def dmd_spectrum(history, delay=32, rank=96, sampling_interval=0.5):
    centered = history - history.mean(axis=1, keepdims=True)
    operator, _, _ = reduced_operator(delay_states(centered, delay), rank)
    eigenvalues = np.linalg.eigvals(operator)
    frequency = np.angle(eigenvalues) / (2 * np.pi * sampling_interval)
    growth = np.log(np.maximum(np.abs(eigenvalues), 1e-300)) / sampling_interval
    return eigenvalues, frequency, growth
