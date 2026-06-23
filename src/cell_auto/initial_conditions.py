from __future__ import annotations

import math

import numpy as np

from .fitting import quasifrequency_theory_locked_v


def single_fourier_mode(
    L: int,
    amplitude: int,
    mode_number: int,
    m0_sq: int = 0,
    phase: float = 0.0,
    direction: str = "forward",
) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(L, dtype=np.float64)
    k = 2.0 * np.pi * mode_number / L
    omega = _single_frequency(k, m0_sq)
    theta = k * x + phase
    phi = amplitude * np.cos(theta)
    if direction == "forward":
        phi_prev = amplitude * np.cos(theta + omega)
    elif direction == "backward":
        phi_prev = amplitude * np.cos(theta - omega)
    else:
        phi_prev = phi.copy()
    phi0 = np.rint(phi).astype(np.int64)
    pi0 = np.rint(phi - phi_prev).astype(np.int64)
    return phi0, pi0


def gaussian_wave_packet(
    L: int,
    amplitude: int,
    center: float,
    width: float,
    carrier_mode: int,
    phase: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(L, dtype=np.float64)
    dx = _periodic_displacement(x, center, L)
    envelope = np.exp(-(dx**2) / (2.0 * width**2))
    k0 = 2.0 * np.pi * carrier_mode / L
    omega = abs(k0)
    phi = amplitude * envelope * np.cos(k0 * dx + phase)
    phi_prev = amplitude * envelope * np.cos(k0 * dx + phase + omega)
    phi0 = np.rint(phi).astype(np.int64)
    pi0 = np.rint(phi - phi_prev).astype(np.int64)
    return phi0, pi0


def compact_support_state(
    L: int,
    site: int,
    amplitude: int,
    width: int = 1,
    field: str = "phi",
) -> tuple[np.ndarray, np.ndarray]:
    phi = np.zeros(L, dtype=np.int64)
    pi = np.zeros(L, dtype=np.int64)
    for offset in range(width):
        idx = (site + offset) % L
        if field == "phi":
            phi[idx] = amplitude
        else:
            pi[idx] = amplitude
    return phi, pi


def locked_branch_mode(
    L: int,
    amplitude: int,
    mode_number: int,
    branch: str,
    eta: int,
    phase: float = 0.0,
    direction: str = "forward",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mass = 0 if branch == "u" else 2 * eta
    q, p = single_fourier_mode(
        L=L,
        amplitude=amplitude,
        mode_number=mode_number,
        m0_sq=mass,
        phase=phase,
        direction=direction,
    )
    if branch == "u":
        return q.copy(), p.copy(), q.copy(), p.copy()
    if branch == "v":
        return q.copy(), p.copy(), -q.copy(), -p.copy()
    if branch == "phi":
        zeros = np.zeros_like(q)
        return q.copy(), p.copy(), zeros, zeros
    if branch == "chi":
        zeros = np.zeros_like(q)
        return zeros, zeros, q.copy(), p.copy()
    raise ValueError(f"Unsupported branch selector: {branch}")


def counter_propagating_packets(
    L: int,
    amplitude: int,
    width: float,
    left_center: float,
    right_center: float,
    carrier_mode: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    left_phi, left_pi = gaussian_wave_packet(
        L=L,
        amplitude=amplitude,
        center=left_center,
        width=width,
        carrier_mode=carrier_mode,
        phase=0.0,
    )
    right_phi, right_pi = gaussian_wave_packet(
        L=L,
        amplitude=amplitude,
        center=right_center,
        width=width,
        carrier_mode=-carrier_mode,
        phase=0.0,
    )
    q = left_phi + right_phi
    p = left_pi + right_pi
    return q.copy(), p.copy(), q.copy(), p.copy()


def locked_branch_packet(
    L: int,
    amplitude: int,
    center: float,
    width: float,
    carrier_mode: int,
    branch: str,
    eta: int,
    phase: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.arange(L, dtype=np.float64)
    dx = _periodic_displacement(x, center, L)
    envelope = np.exp(-(dx**2) / (2.0 * width**2))
    k0 = 2.0 * np.pi * carrier_mode / L
    if branch == "u":
        omega = abs(k0)
    elif branch == "v":
        omega = float(quasifrequency_theory_locked_v(k0, eta))
    else:
        raise ValueError(f"Unsupported locked branch packet selector: {branch}")
    profile = amplitude * envelope * np.cos(k0 * dx + phase)
    profile_prev = amplitude * envelope * np.cos(k0 * dx + phase + omega)
    q = np.rint(profile).astype(np.int64)
    p = np.rint(profile - profile_prev).astype(np.int64)
    if branch == "u":
        return q.copy(), p.copy(), q.copy(), p.copy()
    return q.copy(), p.copy(), -q.copy(), -p.copy()


def locked_branch_packet_spectral(
    L: int,
    amplitude: int,
    center: float,
    width: float,
    carrier_mode: int,
    branch: str,
    eta: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.arange(L, dtype=np.float64)
    modes = np.fft.fftfreq(L) * L
    n0 = float(carrier_mode)
    sigma_n = max(1e-9, L / (2.0 * np.pi * width))
    weights = np.exp(-0.5 * ((modes - n0) / sigma_n) ** 2)
    phases = np.exp(-1j * (2.0 * np.pi * modes / L) * center)
    k = 2.0 * np.pi * modes / L
    if branch == "u":
        omega = np.abs(k)
    elif branch == "v":
        omega = np.asarray(quasifrequency_theory_locked_v(k, eta), dtype=np.float64)
    else:
        raise ValueError(f"Unsupported spectral locked branch selector: {branch}")

    spectrum = weights * phases
    plane = np.exp(1j * np.outer(k, x))
    q0_complex = np.sum(spectrum[:, None] * plane, axis=0)
    q_prev_complex = np.sum((spectrum * np.exp(1j * omega))[:, None] * plane, axis=0)
    q0 = np.real(q0_complex)
    q_prev = np.real(q_prev_complex)
    peak = float(np.max(np.abs(q0)))
    scale = 0.0 if peak == 0.0 else float(amplitude) / peak
    q = np.rint(scale * q0).astype(np.int64)
    p = np.rint(scale * (q0 - q_prev)).astype(np.int64)
    if branch == "u":
        return q.copy(), p.copy(), q.copy(), p.copy()
    return q.copy(), p.copy(), -q.copy(), -p.copy()


def _single_frequency(k: float, m0_sq: int) -> float:
    value = np.clip(np.cos(k) - 0.5 * m0_sq, -1.0, 1.0)
    return float(np.arccos(value))


def _periodic_displacement(x: np.ndarray, center: float, L: int) -> np.ndarray:
    raw = x - center
    return ((raw + L / 2.0) % L) - L / 2.0
