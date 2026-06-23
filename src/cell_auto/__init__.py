"""Numerical tools for reversible cellular-automaton Lorentz experiments."""

from .clocks import ClockSchedule
from .fitting import (
    estimate_frequency_fft,
    estimate_frequency_phase,
    estimate_frequency_recurrence,
    fit_continuum_dispersion,
    fit_power_law,
    quasifrequency_theory_locked_v,
    quasifrequency_theory_single,
)
from .initial_conditions import (
    compact_support_state,
    counter_propagating_packets,
    single_fourier_mode,
)
from .lifted import simulate_single, simulate_two_species
from .models import SingleSpeciesParams, TwoSpeciesParams

__all__ = [
    "ClockSchedule",
    "SingleSpeciesParams",
    "TwoSpeciesParams",
    "compact_support_state",
    "counter_propagating_packets",
    "estimate_frequency_fft",
    "estimate_frequency_phase",
    "estimate_frequency_recurrence",
    "fit_continuum_dispersion",
    "fit_power_law",
    "quasifrequency_theory_locked_v",
    "quasifrequency_theory_single",
    "simulate_single",
    "simulate_two_species",
    "single_fourier_mode",
]
