"""Variational Mode Decomposition (Dragomiretskiy & Zosso, 2014), NumPy only.

`causal_vmd_features` decomposes a *trailing* window ending at each time step and
keeps only the last value of each mode. This avoids the look-ahead leakage that
occurs when VMD/EMD/wavelets are applied to the whole series before splitting.
"""

from __future__ import annotations

import numpy as np


def vmd(
    signal: np.ndarray,
    K: int = 4,
    alpha: float = 2000.0,
    tau: float = 0.0,
    tol: float = 1e-7,
    max_iter: int = 300,
) -> np.ndarray:
    """Return modes with shape (K, len(signal))."""
    f = np.asarray(signal, dtype=float)
    T = len(f)
    # mirror-extend to reduce boundary effects
    half = T // 2
    fm = np.concatenate([f[:half][::-1], f, f[half:][::-1]])
    N = len(fm)
    freqs = np.arange(N) / N - 0.5
    f_hat = np.fft.fftshift(np.fft.fft(fm))
    f_hat_plus = f_hat.copy()
    f_hat_plus[: N // 2] = 0

    u_hat = np.zeros((K, N), dtype=complex)
    omega = (0.5 / K) * np.arange(K)
    lam = np.zeros(N, dtype=complex)

    for _ in range(max_iter):
        u_prev = u_hat.copy()
        for k in range(K):
            others = u_hat.sum(axis=0) - u_hat[k]
            u_hat[k] = (f_hat_plus - others - lam / 2) / (1 + 2 * alpha * (freqs - omega[k]) ** 2)
            pw = np.abs(u_hat[k, N // 2 :]) ** 2
            omega[k] = np.sum(freqs[N // 2 :] * pw) / (np.sum(pw) + 1e-12)
        lam = lam + tau * (u_hat.sum(axis=0) - f_hat_plus)
        diff = np.sum(np.abs(u_hat - u_prev) ** 2) / (np.sum(np.abs(u_prev) ** 2) + 1e-12)
        if diff < tol:
            break

    # rebuild full Hermitian spectrum and invert
    full = np.zeros((K, N), dtype=complex)
    full[:, N // 2 :] = u_hat[:, N // 2 :]
    full[:, 1 : N // 2] = np.conj(u_hat[:, N // 2 + 1 :][:, ::-1][:, : N // 2 - 1])
    full[:, 0] = np.conj(full[:, -1])
    u = np.real(np.fft.ifft(np.fft.ifftshift(full, axes=1), axis=1))
    modes = u[:, half : half + T]
    return modes[np.argsort(omega)]  # low → high frequency


def causal_vmd_features(
    series: np.ndarray, window: int = 168, K: int = 4, stride: int = 1, **vmd_kwargs
) -> np.ndarray:
    """(len(series), K) array; row t uses only series[t-window+1 : t+1]. NaN before warm-up."""
    x = np.asarray(series, dtype=float)
    out = np.full((len(x), K), np.nan)
    last = None
    for t in range(window - 1, len(x)):
        if (t - (window - 1)) % stride == 0 or last is None:
            last = vmd(x[t - window + 1 : t + 1], K=K, **vmd_kwargs)[:, -1]
        out[t] = last
    return out
