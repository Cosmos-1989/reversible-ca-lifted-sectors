from __future__ import annotations

import numpy as np


def mode_timeseries(field_history: np.ndarray, mode_number: int) -> np.ndarray:
    spectrum = np.fft.fft(field_history, axis=1)
    return spectrum[:, mode_number] / field_history.shape[1]


def rotate_uv(phi_history: np.ndarray, chi_history: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sqrt2 = np.sqrt(2.0)
    u = (phi_history.astype(np.float64) + chi_history.astype(np.float64)) / sqrt2
    v = (phi_history.astype(np.float64) - chi_history.astype(np.float64)) / sqrt2
    return u, v


def branch_transfer_ratio(u_history: np.ndarray, v_history: np.ndarray) -> np.ndarray:
    u_hat = np.fft.fft(u_history, axis=1)
    v_hat = np.fft.fft(v_history, axis=1)
    u_power = np.sum(np.abs(u_hat) ** 2, axis=1)
    v_power = np.sum(np.abs(v_hat) ** 2, axis=1)
    total = u_power + v_power
    ratio = np.zeros_like(total, dtype=np.float64)
    nonzero = total > 0
    ratio[nonzero] = v_power[nonzero] / total[nonzero]
    return ratio


def centered_mod_difference(a: np.ndarray, b: np.ndarray, modulus: int) -> np.ndarray:
    delta = (a.astype(np.int64) - b.astype(np.int64) + modulus // 2) % modulus - modulus // 2
    return delta.astype(np.int64)


def difference_norm_single(
    phi_a: np.ndarray,
    pi_a: np.ndarray,
    phi_b: np.ndarray,
    pi_b: np.ndarray,
    modulus: int | None = None,
) -> np.ndarray:
    if modulus is None:
        dphi = phi_a - phi_b
        dpi = pi_a - pi_b
    else:
        dphi = centered_mod_difference(phi_a, phi_b, modulus)
        dpi = centered_mod_difference(pi_a, pi_b, modulus)
    return np.abs(dphi) + np.abs(dpi)


def difference_norm_two(
    phi_a: np.ndarray,
    pi_a: np.ndarray,
    chi_a: np.ndarray,
    rho_a: np.ndarray,
    phi_b: np.ndarray,
    pi_b: np.ndarray,
    chi_b: np.ndarray,
    rho_b: np.ndarray,
    modulus: int | None = None,
) -> np.ndarray:
    if modulus is None:
        dphi = phi_a - phi_b
        dpi = pi_a - pi_b
        dchi = chi_a - chi_b
        drho = rho_a - rho_b
    else:
        dphi = centered_mod_difference(phi_a, phi_b, modulus)
        dpi = centered_mod_difference(pi_a, pi_b, modulus)
        dchi = centered_mod_difference(chi_a, chi_b, modulus)
        drho = centered_mod_difference(rho_a, rho_b, modulus)
    return np.abs(dphi) + np.abs(dpi) + np.abs(dchi) + np.abs(drho)


def front_positions(diff_history: np.ndarray, origin: int) -> np.ndarray:
    _, L = diff_history.shape
    positions = np.zeros(diff_history.shape[0], dtype=np.int64)
    dists = periodic_distances(L, origin)
    for t, row in enumerate(diff_history):
        active = np.where(row > 0)[0]
        positions[t] = 0 if active.size == 0 else int(np.max(dists[active]))
    return positions


def periodic_distances(L: int, origin: int) -> np.ndarray:
    idx = np.arange(L)
    return np.minimum((idx - origin) % L, (origin - idx) % L)
