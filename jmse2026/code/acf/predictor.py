import numpy as np


def sample_autocorrelation(centered, max_lag):
    length = centered.shape[1]
    nfft = 1 << int(np.ceil(np.log2(2 * length)))
    spectrum = np.fft.rfft(centered, nfft, axis=1)
    covariance = np.fft.irfft(spectrum * np.conj(spectrum), nfft, axis=1)[:, :max_lag + 1]
    return covariance / np.maximum(covariance[:, :1], 1e-12)


def acf_weights(rho, order, out_len, ridge):
    lags = np.arange(order)
    matrix = rho[:, np.abs(lags[:, None] - lags[None, :])] + ridge * np.eye(order)[None]
    rhs = rho[:, np.arange(1, out_len + 1)[None, :] + lags[:, None]]
    return np.linalg.solve(matrix, rhs)


def predict_acf(history, out_len, order=64, ridge=1e-3):
    count, length, num_dof = history.shape
    order = min(order, length - out_len)
    prediction = np.zeros((count, out_len, num_dof))
    for j in range(num_dof):
        series = history[:, :, j]
        mean = series.mean(axis=1, keepdims=True)
        centered = series - mean
        rho = sample_autocorrelation(centered, order + out_len)
        weights = acf_weights(rho, order, out_len, ridge)
        recent = centered[:, ::-1][:, :order]
        prediction[:, :, j] = np.einsum("np,nph->nh", recent, weights) + mean
    return prediction
