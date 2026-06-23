from __future__ import annotations

import numpy as np

from cell_auto.fitting import estimate_frequency_phase
from cell_auto.initial_conditions import single_fourier_mode
from cell_auto.lifted import simulate_single
from cell_auto.models import SingleSpeciesParams
from cell_auto.observables import mode_timeseries


def test_massless_low_k_frequency_matches_linear_theory() -> None:
    params = SingleSpeciesParams(L=128, N=65537, m0_sq=0)
    phi0, pi0 = single_fourier_mode(L=params.L, amplitude=6, mode_number=1, m0_sq=0)
    result = simulate_single(params, phi0, pi0, steps=256, mode="paired", save_stride=1)
    series = mode_timeseries(result["phi_lifted"].astype(np.float64), 1)
    times = result["times"].astype(np.float64)
    estimate = estimate_frequency_phase(series[32:], times[32:])
    theory = 2.0 * np.pi / params.L
    assert abs(estimate["omega"] - theory) < 0.08
