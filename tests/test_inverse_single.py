from __future__ import annotations

import numpy as np

from cell_auto.models import SingleSpeciesParams, single_inverse_step, single_step


def test_single_inverse_recovers_state() -> None:
    rng = np.random.default_rng(1234)
    params = SingleSpeciesParams(L=32, N=65537, m0_sq=1)
    phi = rng.integers(0, params.N, size=params.L, dtype=np.int64)
    pi = rng.integers(0, params.N, size=params.L, dtype=np.int64)
    phi_next, pi_next = single_step(phi, pi, params, modulus=params.N)
    phi_prev, pi_prev = single_inverse_step(phi_next, pi_next, params, modulus=params.N)
    assert np.array_equal(phi_prev, phi)
    assert np.array_equal(pi_prev, pi)
