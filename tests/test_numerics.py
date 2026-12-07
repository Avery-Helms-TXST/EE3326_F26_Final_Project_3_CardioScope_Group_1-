"""
File: tests/test_numerics.py
Project: CardioScope (EE 3326 Final Group Project)
Description: Unit tests for cardioscope.numerics matching the Part C
    notebook checks for filtering, dominant frequency, R-peak detection,
    and HRV metrics.
Authors / Contributors: Samantha Conejo Portugal
"""

import numpy as np
import pytest

from cardioscope.numerics import (
    detect_r_peaks,
    dominant_frequency,
    hrv_metrics,
    moving_average_filter,
    notch_fft,
    remove_baseline,
)

FS = 250
_T = np.arange(0, 4, 1 / FS)


# Author: Samantha Conejo Portugal
def test_c1_moving_average_filter():
    y = moving_average_filter([0, 0, 3, 0, 0], 3)
    assert np.allclose(y, [0, 1, 1, 1, 0], atol=1e-6, rtol=1e-6)
    assert len(moving_average_filter(np.ones(100), 10)) == 100
    with pytest.raises(ValueError):
        moving_average_filter([1, 2], 0)


# Author: Samantha Conejo Portugal
def test_c2_remove_baseline():
    x = 2.0 + 0.5 * np.sin(2 * np.pi * 10 * _T)  # 2 mV offset + 10 Hz signal
    y = remove_baseline(x, FS, window_s=0.2)
    core = y[100:-100]
    assert abs(core.mean()) < 0.01, "offset should be removed"
    assert 0.45 < core.max() < 0.55, "the 10 Hz signal should survive"


# Author: Samantha Conejo Portugal
def test_c3_notch_fft():
    x = np.sin(2 * np.pi * 5 * _T) + 0.8 * np.sin(2 * np.pi * 60 * _T)
    y = notch_fft(x, FS)
    assert y.shape == x.shape and np.isrealobj(y)
    assert np.allclose(y, np.sin(2 * np.pi * 5 * _T), atol=1e-6, rtol=1e-6)


# Author: Samantha Conejo Portugal
def test_c4_dominant_frequency():
    x = 3 + np.sin(2 * np.pi * 12 * _T) + 0.3 * np.sin(2 * np.pi * 40 * _T)
    assert dominant_frequency(x, FS) == pytest.approx(12.0, abs=1e-6, rel=1e-6)


# Author: Samantha Conejo Portugal
def test_c5_detect_r_peaks():
    x = np.zeros(1000)
    x[[100, 300, 500, 700, 900]] = 1.0
    x[510] = 0.9  # too close to 500 -> ignored
    x[[200, 400]] = 0.3  # below the threshold (T waves)
    peaks = detect_r_peaks(x, FS)
    assert isinstance(peaks, np.ndarray) and np.issubdtype(peaks.dtype, np.integer)
    assert peaks.tolist() == [100, 300, 500, 700, 900]


# Author: Samantha Conejo Portugal
def test_c6_hrv_metrics_values():
    m = hrv_metrics([0.8, 0.85, 0.75, 0.8])
    assert m["mean_rr_ms"] == pytest.approx(800.0, abs=1e-6, rel=1e-6)
    assert m["sdnn_ms"] == pytest.approx(40.824829, abs=1e-5, rel=1e-6)
    assert m["rmssd_ms"] == pytest.approx(70.710678, abs=1e-5, rel=1e-6)
    assert m["mean_hr_bpm"] == pytest.approx(75.0, abs=1e-6, rel=1e-6)


# Author: Samantha Conejo Portugal
def test_c7_hrv_metrics_too_few_intervals():
    with pytest.raises(ValueError):
        hrv_metrics([0.8])