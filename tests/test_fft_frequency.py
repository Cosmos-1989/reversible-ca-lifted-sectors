from __future__ import annotations

import numpy as np

from cell_auto.fitting import estimate_frequency_fft, estimate_frequency_phase


def test_frequency_extractors_recover_known_frequency() -> None:
    omega = 0.37
    times = np.arange(256, dtype=np.float64)
    series = np.exp(-1j * omega * times)
    phase_est = estimate_frequency_phase(series, times)
    fft_est = estimate_frequency_fft(series)
    assert abs(phase_est["omega"] - omega) < 1e-3
    assert abs(fft_est["omega"] - omega) < 5e-2
