from __future__ import annotations

from cell_auto.initial_conditions import single_fourier_mode
from cell_auto.lifted import simulate_single
from cell_auto.models import SingleSpeciesParams


def test_paired_run_matches_mod_and_passes_nowrap() -> None:
    params = SingleSpeciesParams(L=64, N=65537, m0_sq=0)
    phi0, pi0 = single_fourier_mode(L=params.L, amplitude=4, mode_number=1, m0_sq=0)
    result = simulate_single(params, phi0, pi0, steps=128, mode="paired", save_stride=1)
    assert result["audit"] is not None
    assert result["audit"]["nowrap_pass"] is True
    assert result["audit"]["paired_consistent"] is True
