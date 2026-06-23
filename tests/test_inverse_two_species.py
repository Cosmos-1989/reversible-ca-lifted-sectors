from __future__ import annotations

import numpy as np

from cell_auto.models import TwoSpeciesParams, two_species_inverse_step, two_species_step


def test_two_species_inverse_recovers_state() -> None:
    rng = np.random.default_rng(5678)
    params = TwoSpeciesParams(
        L=24,
        N=65537,
        m_phi_sq=0,
        m_chi_sq=0,
        eta=1,
        lambda_phi=1,
        lambda_chi=1,
        g=1,
    )
    phi = rng.integers(0, params.N, size=params.L, dtype=np.int64)
    pi = rng.integers(0, params.N, size=params.L, dtype=np.int64)
    chi = rng.integers(0, params.N, size=params.L, dtype=np.int64)
    rho = rng.integers(0, params.N, size=params.L, dtype=np.int64)
    nxt = two_species_step(phi, pi, chi, rho, params, modulus=params.N)
    prv = two_species_inverse_step(*nxt, params, modulus=params.N)
    for restored, original in zip(prv, (phi, pi, chi, rho)):
        assert np.array_equal(restored, original)
