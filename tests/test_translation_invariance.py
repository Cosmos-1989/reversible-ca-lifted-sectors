from __future__ import annotations

import numpy as np

from cell_auto.models import SingleSpeciesParams, single_step


def test_single_step_commutes_with_spatial_shift() -> None:
    rng = np.random.default_rng(2024)
    params = SingleSpeciesParams(L=40, N=65537, m0_sq=2)
    phi = rng.integers(0, params.N, size=params.L, dtype=np.int64)
    pi = rng.integers(0, params.N, size=params.L, dtype=np.int64)
    shift = 7
    phi_next, pi_next = single_step(phi, pi, params, modulus=params.N)
    r_phi_next, r_pi_next = single_step(np.roll(phi, shift), np.roll(pi, shift), params, modulus=params.N)
    assert np.array_equal(np.roll(phi_next, shift), r_phi_next)
    assert np.array_equal(np.roll(pi_next, shift), r_pi_next)
