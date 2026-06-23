from __future__ import annotations

import numpy as np

from cell_auto.fitting import estimate_frequency_fft
from cell_auto.initial_conditions import locked_branch_mode
from cell_auto.lifted import simulate_two_species
from cell_auto.models import TwoSpeciesParams
from cell_auto.observables import mode_timeseries, rotate_uv


def test_locked_heavy_branch_gap_matches_prediction() -> None:
    params = TwoSpeciesParams(
        L=64,
        N=65537,
        m_phi_sq=0,
        m_chi_sq=0,
        eta=1,
        lambda_phi=0,
        lambda_chi=0,
        g=0,
    )
    phi0, pi0, chi0, rho0 = locked_branch_mode(
        L=params.L,
        amplitude=4,
        mode_number=0,
        branch="v",
        eta=params.eta,
    )
    result = simulate_two_species(params, phi0, pi0, chi0, rho0, steps=128, mode="paired", save_stride=1)
    _, v_hist = rotate_uv(result["phi_lifted"].astype(np.float64), result["chi_lifted"].astype(np.float64))
    series = mode_timeseries(v_hist, 0)
    estimate = estimate_frequency_fft(series[8:])
    theory = np.pi / 2.0
    assert abs(estimate["omega"] - theory) < 0.1
