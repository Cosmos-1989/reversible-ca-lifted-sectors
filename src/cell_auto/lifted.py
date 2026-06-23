from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .clocks import ClockSchedule
from .models import (
    SingleSpeciesParams,
    TwoSpeciesParams,
    reduce_mod,
    single_step,
    two_species_step,
)


@dataclass
class NoWrapAudit:
    N: int
    nowrap_pass: bool
    paired_consistent: bool
    max_abs_phi: int
    max_abs_pi: int
    max_abs_chi: int | None = None
    max_abs_rho: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "N": self.N,
            "nowrap_pass": self.nowrap_pass,
            "paired_consistent": self.paired_consistent,
            "max_abs_phi": self.max_abs_phi,
            "max_abs_pi": self.max_abs_pi,
            "max_abs_chi": self.max_abs_chi,
            "max_abs_rho": self.max_abs_rho,
        }


def simulate_single(
    params: SingleSpeciesParams,
    phi0: np.ndarray,
    pi0: np.ndarray,
    steps: int,
    mode: str = "paired",
    save_stride: int = 1,
) -> dict[str, Any]:
    if mode not in {"mod", "lifted", "paired"}:
        raise ValueError(f"Unsupported mode: {mode}")

    phi0 = np.asarray(phi0, dtype=np.int64)
    pi0 = np.asarray(pi0, dtype=np.int64)
    n_save = steps // save_stride + 1
    times = np.arange(n_save, dtype=np.int64) * save_stride

    store_lifted = mode in {"lifted", "paired"}
    store_mod = mode in {"mod", "paired"}

    phi_hist_lifted = np.zeros((n_save, params.L), dtype=np.int64) if store_lifted else None
    pi_hist_lifted = np.zeros((n_save, params.L), dtype=np.int64) if store_lifted else None
    phi_hist_mod = np.zeros((n_save, params.L), dtype=np.int64) if store_mod else None
    pi_hist_mod = np.zeros((n_save, params.L), dtype=np.int64) if store_mod else None

    lift_phi = phi0.copy()
    lift_pi = pi0.copy()
    mod_phi = reduce_mod(phi0, params.N)
    mod_pi = reduce_mod(pi0, params.N)

    max_abs_phi = int(np.max(np.abs(lift_phi)))
    max_abs_pi = int(np.max(np.abs(lift_pi)))
    paired_consistent = True

    _save_single_state(
        0,
        store_lifted,
        store_mod,
        lift_phi,
        lift_pi,
        mod_phi,
        mod_pi,
        phi_hist_lifted,
        pi_hist_lifted,
        phi_hist_mod,
        pi_hist_mod,
    )

    save_idx = 1
    for step in range(1, steps + 1):
        if store_lifted:
            lift_phi, lift_pi = single_step(lift_phi, lift_pi, params, modulus=None)
            max_abs_phi = max(max_abs_phi, int(np.max(np.abs(lift_phi))))
            max_abs_pi = max(max_abs_pi, int(np.max(np.abs(lift_pi))))
        if store_mod:
            mod_phi, mod_pi = single_step(mod_phi, mod_pi, params, modulus=params.N)
        if mode == "paired":
            paired_consistent &= np.array_equal(reduce_mod(lift_phi, params.N), mod_phi)
            paired_consistent &= np.array_equal(reduce_mod(lift_pi, params.N), mod_pi)
        if step % save_stride == 0:
            _save_single_state(
                save_idx,
                store_lifted,
                store_mod,
                lift_phi,
                lift_pi,
                mod_phi,
                mod_pi,
                phi_hist_lifted,
                pi_hist_lifted,
                phi_hist_mod,
                pi_hist_mod,
            )
            save_idx += 1

    audit = None
    if store_lifted:
        nowrap_pass = max_abs_phi < params.N / 2 and max_abs_pi < params.N / 2
        audit = NoWrapAudit(
            N=params.N,
            nowrap_pass=nowrap_pass,
            paired_consistent=paired_consistent,
            max_abs_phi=max_abs_phi,
            max_abs_pi=max_abs_pi,
        )

    return {
        "times": times,
        "phi_lifted": phi_hist_lifted,
        "pi_lifted": pi_hist_lifted,
        "phi_mod": phi_hist_mod,
        "pi_mod": pi_hist_mod,
        "audit": audit.as_dict() if audit is not None else None,
    }


def simulate_two_species(
    params: TwoSpeciesParams,
    phi0: np.ndarray,
    pi0: np.ndarray,
    chi0: np.ndarray,
    rho0: np.ndarray,
    steps: int,
    mode: str = "paired",
    save_stride: int = 1,
    schedule: ClockSchedule | None = None,
) -> dict[str, Any]:
    if mode not in {"mod", "lifted", "paired"}:
        raise ValueError(f"Unsupported mode: {mode}")

    phi0 = np.asarray(phi0, dtype=np.int64)
    pi0 = np.asarray(pi0, dtype=np.int64)
    chi0 = np.asarray(chi0, dtype=np.int64)
    rho0 = np.asarray(rho0, dtype=np.int64)

    n_save = steps // save_stride + 1
    times = np.arange(n_save, dtype=np.int64) * save_stride
    store_lifted = mode in {"lifted", "paired"}
    store_mod = mode in {"mod", "paired"}

    shape = (n_save, params.L)
    phi_hist_lifted = np.zeros(shape, dtype=np.int64) if store_lifted else None
    pi_hist_lifted = np.zeros(shape, dtype=np.int64) if store_lifted else None
    chi_hist_lifted = np.zeros(shape, dtype=np.int64) if store_lifted else None
    rho_hist_lifted = np.zeros(shape, dtype=np.int64) if store_lifted else None
    phi_hist_mod = np.zeros(shape, dtype=np.int64) if store_mod else None
    pi_hist_mod = np.zeros(shape, dtype=np.int64) if store_mod else None
    chi_hist_mod = np.zeros(shape, dtype=np.int64) if store_mod else None
    rho_hist_mod = np.zeros(shape, dtype=np.int64) if store_mod else None
    phase_hist = np.zeros(n_save, dtype=np.int64) if schedule is not None else None

    lift_phi = phi0.copy()
    lift_pi = pi0.copy()
    lift_chi = chi0.copy()
    lift_rho = rho0.copy()
    mod_phi = reduce_mod(phi0, params.N)
    mod_pi = reduce_mod(pi0, params.N)
    mod_chi = reduce_mod(chi0, params.N)
    mod_rho = reduce_mod(rho0, params.N)

    max_abs_phi = int(np.max(np.abs(lift_phi)))
    max_abs_pi = int(np.max(np.abs(lift_pi)))
    max_abs_chi = int(np.max(np.abs(lift_chi)))
    max_abs_rho = int(np.max(np.abs(lift_rho)))
    paired_consistent = True
    phase = 0

    _save_two_state(
        0,
        store_lifted,
        store_mod,
        lift_phi,
        lift_pi,
        lift_chi,
        lift_rho,
        mod_phi,
        mod_pi,
        mod_chi,
        mod_rho,
        phi_hist_lifted,
        pi_hist_lifted,
        chi_hist_lifted,
        rho_hist_lifted,
        phi_hist_mod,
        pi_hist_mod,
        chi_hist_mod,
        rho_hist_mod,
    )
    if phase_hist is not None:
        phase_hist[0] = phase

    save_idx = 1
    for step in range(1, steps + 1):
        if store_lifted:
            lift_phi, lift_pi, lift_chi, lift_rho = two_species_step(
                lift_phi,
                lift_pi,
                lift_chi,
                lift_rho,
                params,
                modulus=None,
                schedule=schedule,
                phase=phase,
            )
            max_abs_phi = max(max_abs_phi, int(np.max(np.abs(lift_phi))))
            max_abs_pi = max(max_abs_pi, int(np.max(np.abs(lift_pi))))
            max_abs_chi = max(max_abs_chi, int(np.max(np.abs(lift_chi))))
            max_abs_rho = max(max_abs_rho, int(np.max(np.abs(lift_rho))))
        if store_mod:
            mod_phi, mod_pi, mod_chi, mod_rho = two_species_step(
                mod_phi,
                mod_pi,
                mod_chi,
                mod_rho,
                params,
                modulus=params.N,
                schedule=schedule,
                phase=phase,
            )
        if mode == "paired":
            paired_consistent &= np.array_equal(reduce_mod(lift_phi, params.N), mod_phi)
            paired_consistent &= np.array_equal(reduce_mod(lift_pi, params.N), mod_pi)
            paired_consistent &= np.array_equal(reduce_mod(lift_chi, params.N), mod_chi)
            paired_consistent &= np.array_equal(reduce_mod(lift_rho, params.N), mod_rho)
        phase = (phase + 1) % schedule.period if schedule is not None else 0
        if step % save_stride == 0:
            _save_two_state(
                save_idx,
                store_lifted,
                store_mod,
                lift_phi,
                lift_pi,
                lift_chi,
                lift_rho,
                mod_phi,
                mod_pi,
                mod_chi,
                mod_rho,
                phi_hist_lifted,
                pi_hist_lifted,
                chi_hist_lifted,
                rho_hist_lifted,
                phi_hist_mod,
                pi_hist_mod,
                chi_hist_mod,
                rho_hist_mod,
            )
            if phase_hist is not None:
                phase_hist[save_idx] = phase
            save_idx += 1

    audit = None
    if store_lifted:
        nowrap_pass = (
            max_abs_phi < params.N / 2
            and max_abs_pi < params.N / 2
            and max_abs_chi < params.N / 2
            and max_abs_rho < params.N / 2
        )
        audit = NoWrapAudit(
            N=params.N,
            nowrap_pass=nowrap_pass,
            paired_consistent=paired_consistent,
            max_abs_phi=max_abs_phi,
            max_abs_pi=max_abs_pi,
            max_abs_chi=max_abs_chi,
            max_abs_rho=max_abs_rho,
        )

    return {
        "times": times,
        "phi_lifted": phi_hist_lifted,
        "pi_lifted": pi_hist_lifted,
        "chi_lifted": chi_hist_lifted,
        "rho_lifted": rho_hist_lifted,
        "phi_mod": phi_hist_mod,
        "pi_mod": pi_hist_mod,
        "chi_mod": chi_hist_mod,
        "rho_mod": rho_hist_mod,
        "phase_history": phase_hist,
        "audit": audit.as_dict() if audit is not None else None,
    }


def _save_single_state(
    idx: int,
    store_lifted: bool,
    store_mod: bool,
    lift_phi: np.ndarray,
    lift_pi: np.ndarray,
    mod_phi: np.ndarray,
    mod_pi: np.ndarray,
    phi_hist_lifted: np.ndarray | None,
    pi_hist_lifted: np.ndarray | None,
    phi_hist_mod: np.ndarray | None,
    pi_hist_mod: np.ndarray | None,
) -> None:
    if store_lifted:
        phi_hist_lifted[idx] = lift_phi
        pi_hist_lifted[idx] = lift_pi
    if store_mod:
        phi_hist_mod[idx] = mod_phi
        pi_hist_mod[idx] = mod_pi


def _save_two_state(
    idx: int,
    store_lifted: bool,
    store_mod: bool,
    lift_phi: np.ndarray,
    lift_pi: np.ndarray,
    lift_chi: np.ndarray,
    lift_rho: np.ndarray,
    mod_phi: np.ndarray,
    mod_pi: np.ndarray,
    mod_chi: np.ndarray,
    mod_rho: np.ndarray,
    phi_hist_lifted: np.ndarray | None,
    pi_hist_lifted: np.ndarray | None,
    chi_hist_lifted: np.ndarray | None,
    rho_hist_lifted: np.ndarray | None,
    phi_hist_mod: np.ndarray | None,
    pi_hist_mod: np.ndarray | None,
    chi_hist_mod: np.ndarray | None,
    rho_hist_mod: np.ndarray | None,
) -> None:
    if store_lifted:
        phi_hist_lifted[idx] = lift_phi
        pi_hist_lifted[idx] = lift_pi
        chi_hist_lifted[idx] = lift_chi
        rho_hist_lifted[idx] = lift_rho
    if store_mod:
        phi_hist_mod[idx] = mod_phi
        pi_hist_mod[idx] = mod_pi
        chi_hist_mod[idx] = mod_chi
        rho_hist_mod[idx] = mod_rho
