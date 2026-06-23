from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .clocks import ClockSchedule


IntArray = np.ndarray


@dataclass(frozen=True)
class SingleSpeciesParams:
    L: int
    N: int
    m0_sq: int


@dataclass(frozen=True)
class TwoSpeciesParams:
    L: int
    N: int
    m_phi_sq: int
    m_chi_sq: int
    eta: int
    lambda_phi: int
    lambda_chi: int
    g: int


def as_int_array(values: IntArray | list[int]) -> IntArray:
    return np.asarray(values, dtype=np.int64)


def reduce_mod(values: IntArray, modulus: int) -> IntArray:
    return np.mod(values, modulus).astype(np.int64, copy=False)


def laplacian_1d(field: IntArray) -> IntArray:
    field = as_int_array(field)
    return np.roll(field, -1) - 2 * field + np.roll(field, 1)


def single_step(
    phi: IntArray,
    pi: IntArray,
    params: SingleSpeciesParams,
    modulus: int | None = None,
) -> tuple[IntArray, IntArray]:
    phi = as_int_array(phi)
    pi = as_int_array(pi)
    kick = laplacian_1d(phi) - params.m0_sq * phi
    pi_next = pi + kick
    if modulus is not None:
        pi_next = reduce_mod(pi_next, modulus)
    phi_next = phi + pi_next
    if modulus is not None:
        phi_next = reduce_mod(phi_next, modulus)
    return phi_next, pi_next


def single_inverse_step(
    phi: IntArray,
    pi: IntArray,
    params: SingleSpeciesParams,
    modulus: int | None = None,
) -> tuple[IntArray, IntArray]:
    phi = as_int_array(phi)
    pi = as_int_array(pi)
    phi_prev = phi - pi
    if modulus is not None:
        phi_prev = reduce_mod(phi_prev, modulus)
    kick_prev = laplacian_1d(phi_prev) - params.m0_sq * phi_prev
    pi_prev = pi - kick_prev
    if modulus is not None:
        pi_prev = reduce_mod(pi_prev, modulus)
    return phi_prev, pi_prev


def _two_species_forces(
    phi: IntArray,
    chi: IntArray,
    params: TwoSpeciesParams,
    schedule: ClockSchedule | None = None,
    phase: int = 0,
) -> tuple[IntArray, IntArray]:
    phi = as_int_array(phi)
    chi = as_int_array(chi)
    grad_phi = laplacian_1d(phi)
    grad_chi = laplacian_1d(chi)

    grad_phi *= _active(schedule, "gradient_phi", phase)
    grad_chi *= _active(schedule, "gradient_chi", phase)

    m_phi_sq = params.m_phi_sq * _active(schedule, "mass_phi", phase)
    m_chi_sq = params.m_chi_sq * _active(schedule, "mass_chi", phase)
    eta = params.eta * _active(schedule, "eta", phase)
    lambda_phi = params.lambda_phi * _active(schedule, "lambda_phi", phase)
    lambda_chi = params.lambda_chi * _active(schedule, "lambda_chi", phase)
    g = params.g * _active(schedule, "g", phase)

    dphi = (
        m_phi_sq * phi
        + eta * (phi - chi)
        + lambda_phi * phi**3
        + g * phi * chi**2
    )
    dchi = (
        m_chi_sq * chi
        - eta * (phi - chi)
        + lambda_chi * chi**3
        + g * chi * phi**2
    )
    return grad_phi - dphi, grad_chi - dchi


def two_species_step(
    phi: IntArray,
    pi: IntArray,
    chi: IntArray,
    rho: IntArray,
    params: TwoSpeciesParams,
    modulus: int | None = None,
    schedule: ClockSchedule | None = None,
    phase: int = 0,
) -> tuple[IntArray, IntArray, IntArray, IntArray]:
    f_phi, f_chi = _two_species_forces(phi, chi, params, schedule=schedule, phase=phase)
    pi_next = as_int_array(pi) + f_phi
    rho_next = as_int_array(rho) + f_chi
    if modulus is not None:
        pi_next = reduce_mod(pi_next, modulus)
        rho_next = reduce_mod(rho_next, modulus)
    phi_next = as_int_array(phi) + pi_next
    chi_next = as_int_array(chi) + rho_next
    if modulus is not None:
        phi_next = reduce_mod(phi_next, modulus)
        chi_next = reduce_mod(chi_next, modulus)
    return phi_next, pi_next, chi_next, rho_next


def two_species_inverse_step(
    phi: IntArray,
    pi: IntArray,
    chi: IntArray,
    rho: IntArray,
    params: TwoSpeciesParams,
    modulus: int | None = None,
    schedule: ClockSchedule | None = None,
    phase: int = 0,
) -> tuple[IntArray, IntArray, IntArray, IntArray]:
    phi_prev = as_int_array(phi) - as_int_array(pi)
    chi_prev = as_int_array(chi) - as_int_array(rho)
    if modulus is not None:
        phi_prev = reduce_mod(phi_prev, modulus)
        chi_prev = reduce_mod(chi_prev, modulus)
    f_phi, f_chi = _two_species_forces(
        phi_prev,
        chi_prev,
        params,
        schedule=schedule,
        phase=phase,
    )
    pi_prev = as_int_array(pi) - f_phi
    rho_prev = as_int_array(rho) - f_chi
    if modulus is not None:
        pi_prev = reduce_mod(pi_prev, modulus)
        rho_prev = reduce_mod(rho_prev, modulus)
    return phi_prev, pi_prev, chi_prev, rho_prev


def _active(schedule: ClockSchedule | None, channel: str, phase: int) -> int:
    if schedule is None:
        return 1
    return schedule.is_active(channel, phase)
