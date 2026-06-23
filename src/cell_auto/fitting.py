from __future__ import annotations

from typing import Any

import numpy as np


def quasifrequency_theory_single(k: np.ndarray | float, m0_sq: int) -> np.ndarray | float:
    values = np.clip(np.cos(k) - 0.5 * m0_sq, -1.0, 1.0)
    return np.arccos(values)


def quasifrequency_theory_locked_v(k: np.ndarray | float, eta: int) -> np.ndarray | float:
    qk = 4.0 * np.sin(np.asarray(k) / 2.0) ** 2
    values = np.clip(1.0 - 0.5 * (2.0 * eta + qk), -1.0, 1.0)
    return np.arccos(values)


def estimate_frequency_phase(
    mode_series: np.ndarray,
    times: np.ndarray,
) -> dict[str, Any]:
    weights = np.abs(mode_series)
    if np.all(weights < 1e-12):
        return {"method": "phase_unwrap", "omega": float("nan")}
    phase = np.unwrap(np.angle(mode_series))
    slope, intercept = np.polyfit(times, phase, deg=1, w=weights + 1e-12)
    return {
        "method": "phase_unwrap",
        "omega": float(abs(slope)),
        "phase_slope": float(slope),
        "phase_intercept": float(intercept),
    }


def estimate_frequency_fft(
    mode_series: np.ndarray,
    dt: float = 1.0,
) -> dict[str, Any]:
    centered = mode_series - np.mean(mode_series)
    spectrum = np.fft.fft(centered)
    freqs = np.fft.fftfreq(centered.size, d=dt)
    nonzero = np.abs(freqs) > 0
    if not np.any(nonzero):
        return {"method": "time_fft", "omega": float("nan")}
    mags = np.abs(spectrum[nonzero])
    freq = freqs[nonzero][int(np.argmax(mags))]
    return {
        "method": "time_fft",
        "omega": float(abs(2.0 * np.pi * freq)),
        "peak_frequency_cycles": float(abs(freq)),
    }


def estimate_frequency_recurrence(
    mode_series: np.ndarray,
) -> dict[str, Any]:
    if mode_series.size < 3:
        return {"method": "recurrence", "omega": float("nan")}
    center = mode_series[1:-1]
    denom = 2.0 * np.vdot(center, center).real
    if abs(denom) < 1e-20:
        return {"method": "recurrence", "omega": float("nan")}
    numer = np.vdot(center, mode_series[2:] + mode_series[:-2]).real
    cosine = float(np.clip(numer / denom, -1.0, 1.0))
    return {
        "method": "recurrence",
        "omega": float(np.arccos(cosine)),
        "cos_omega": cosine,
    }


def reconcile_frequency(*estimates: dict[str, Any]) -> dict[str, Any]:
    values = [item["omega"] for item in estimates if np.isfinite(item.get("omega", np.nan))]
    if not values:
        return {"omega": float("nan"), "spread": float("nan")}
    values = sorted(float(v) for v in values)
    if len(values) >= 2 and values[0] < 0.5 * values[-1]:
        return {"omega": values[-1], "spread": float(values[-1] - values[0])}
    return {
        "omega": float(np.mean(values)),
        "spread": float(np.max(values) - np.min(values)),
    }


def fit_power_law(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    logx = np.log(np.asarray(x, dtype=np.float64))
    logy = np.log(np.asarray(y, dtype=np.float64))
    slope, intercept = np.polyfit(logx, logy, deg=1)
    return {
        "prefactor": float(np.exp(intercept)),
        "exponent": float(-slope),
    }


def fit_continuum_dispersion(k_values: np.ndarray, omega_values: np.ndarray) -> dict[str, Any]:
    x = np.asarray(k_values, dtype=np.float64) ** 2
    y = np.asarray(omega_values, dtype=np.float64) ** 2
    slope, intercept = np.polyfit(x, y, deg=1)
    residual = y - (intercept + slope * x)
    return {
        "m_fit_sq": float(intercept),
        "m_fit": float(np.sqrt(max(intercept, 0.0))),
        "c_fit_sq": float(slope),
        "c_fit": float(np.sqrt(max(slope, 0.0))),
        "residual": residual.tolist(),
    }
