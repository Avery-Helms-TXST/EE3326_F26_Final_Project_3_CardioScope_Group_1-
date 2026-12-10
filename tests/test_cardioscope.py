"""
File: tests/test_cardioscope.py
Project: CardioScope (EE 3326 Final Group Project)
Description: 15-test pytest suite covering Parts A-F, edge/error cases,
    OOP polymorphism, and small hand-made DataFrame cleaning (Part T).
Authors / Contributors: Avery Helms assisted by Gemini
Additional Tests: Gisselle Castillo assisted by Gemini
"""

import numpy as np
import pandas as pd
import pytest

from cardioscope.basics import (
    bpm_from_rr,
    classify_heart_rate,
    count_irregular_beats,
    find_peaks_simple,
    max_heart_rate,
    summarize_rhythm,
    target_zone,
)
from cardioscope.cli import build_patients, cohort_report, run_cli
from cardioscope.data_pipeline import clean_ecg, group_comparison
from cardioscope.models import (
    BaselineRemovalFilter,
    ECGSignal,
    Filter,
    FilterPipeline,
    MovingAverageFilter,
    NotchFilter,
    Patient,
    Signal,
)
from cardioscope.numerics import (
    detect_r_peaks,
    dominant_frequency,
    hrv_metrics,
    moving_average_filter,
    notch_fft,
)

# Modified by: Enrique Berlanga
def test_bpm_from_rr_normal_case():
    rr = 0.8
    result = bpm_from_rr(rr)
    assert result == 75.0


# Modified by: Enrique Berlanga
def test_bpm_from_rr_rejects_bad_input():
    invalid_rr = 0
    with pytest.raises(ValueError):
        bpm_from_rr(invalid_rr)


# Modified by: Enrique Berlanga
def test_max_heart_rate_and_target_zone():
    age = 20

    assert max_heart_rate(40) == 180
    assert max_heart_rate(age, formula="tanaka") == pytest.approx(194.0)
    assert target_zone(age) == (100.0, 170.0)

    with pytest.raises(ValueError):
        max_heart_rate(30, "magic")


# Author: Avery Helms assisted by Gemini
# Additional Testing: Gisselle Castillo
def test_classify_heart_rate_boundaries_and_error():
    assert classify_heart_rate(59.9) == "Bradycardia"
    assert classify_heart_rate(60.0) == "Normal"
    assert classify_heart_rate(100.0) == "Normal"
    assert classify_heart_rate(100.1) == "Tachycardia"
    with pytest.raises(ValueError):
        classify_heart_rate(350)
        
    # Test the maximum accepted heart rate
    assert classify_heart_rate(300) == "Tachycardia"
    
    # Test values outside the accepted range
    with pytest.raises(ValueError):
        classify_heart_rate(301)
    with pytest.raises(ValueError):
        classify_heart_rate(0)
    with pytest.raises(ValueError):
        classify_heart_rate(-10)

# Author: Avery Helms assisted by Gemini
# Additional Testing: Gisselle Castillo
def test_find_peaks_simple_edge_and_refractory():
    assert find_peaks_simple([5, 1, 1, 5], 0, 1) == []
    assert find_peaks_simple([0, 1, 0, 3, 0, 0, 2, 0], 0.5, 3) == [3, 6]
    
    # Test empty signals and signals with too few samples
    assert find_peaks_simple([], 0.5, 1) == []
    assert find_peaks_simple([2], 0.5, 1) == []
    assert find_peaks_simple([0, 2], 0.5, 1) == []
    
    # Test a signal containing two distinct peaks
    assert find_peaks_simple([0, 5, 0, 6, 0], 2, 2) == [1, 3]

    # Test a signal with no peaks above the threshold
    assert find_peaks_simple([0, 1, 0], 2, 1) == []


# Author: Avery Helms assisted by Gemini
# Additional Testing: Gisselle Castillo
def test_count_irregular_beats_and_summarize_rhythm():
    assert count_irregular_beats([]) == 0
    assert count_irregular_beats([1.0, 1.0, 1.0, 1.5, 0.5]) == 2
    assert summarize_rhythm([50, 75, 120]) == {
        "Bradycardia": 1,
        "Normal": 1,
        "Tachycardia": 1,
    }

    # Test identical heartbeat intervals
    assert count_irregular_beats([0.8, 0.8, 0.8]) == 0

    # Test a rhythm summary containing only normal heart rates
    assert summarize_rhythm([70, 80, 90]) == {
        "Bradycardia": 0,
        "Normal": 3,
        "Tachycardia": 0,
    }

    # Test an invalid heart rate within a list
    with pytest.raises(ValueError):
        summarize_rhythm([70, 0, 120])

# Author: Aaliyah Salazar
def test_moving_average_filter_normal_and_error():
    assert np.allclose(moving_average_filter([0, 0, 3, 0, 0], 3), [0, 1, 1, 1, 0])
    with pytest.raises(ValueError):
        moving_average_filter([1, 2], 0)


# Author: Aaliyah Salazar
def test_notch_fft_and_dominant_frequency():
    fs = 250
    t = np.arange(0, 4, 1 / fs)
    sig = 3.0 + np.sin(2 * np.pi * 12 * t) + 0.8 * np.sin(2 * np.pi * 60 * t)
    cleaned = notch_fft(sig, fs)
    assert np.allclose(cleaned, 3.0 + np.sin(2 * np.pi * 12 * t), atol=1e-6)
    assert dominant_frequency(cleaned, fs) == pytest.approx(12.0)


# Author: Aaliyah Salazar
def test_detect_r_peaks_and_hrv_metrics():
    sig = np.zeros(1000)
    sig[[100, 300, 500, 700]] = 1.0
    sig[510] = 0.9
    peaks = detect_r_peaks(sig, 250)
    assert peaks.tolist() == [100, 300, 500, 700]

    hrv = hrv_metrics([0.8, 0.85, 0.75, 0.8])
    assert hrv["mean_rr_ms"] == pytest.approx(800.0)
    assert hrv["mean_hr_bpm"] == pytest.approx(75.0)
    with pytest.raises(ValueError):
        hrv_metrics([0.8])

python -m pytest tests/test_cardioscope.py::test_moving_average_filter_normal_and_error tests/test_cardioscope.py::test_notch_fft_and_dominant_frequency tests/test_cardioscope.py::test_detect_r_peaks_and_hrv_metrics -v


# Author: Avery Helms assisted by Gemini
def test_clean_ecg_small_handmade_dataframe():
    small_ecg = pd.DataFrame({
        "patient_id": ["A", "A", "A", "A", "B", "B", "B"],
        "time_s": [0.0, 0.004, 0.008, 0.004, 0.004, 0.0, 0.008],
        "voltage_mv": [0.1, np.nan, 0.3, np.nan, 9.0, 0.2, 0.4],
    })
    cleaned = clean_ecg(small_ecg)
    assert len(cleaned) == 6
    assert cleaned["patient_id"].tolist() == ["A", "A", "A", "B", "B", "B"]
    assert np.allclose(cleaned["voltage_mv"].tolist(), [0.1, 0.2, 0.3, 0.2, 0.3, 0.4])


# Author: Avery Helms assisted by Gemini
def test_group_comparison_rounding():
    summary = pd.DataFrame({
        "activity": ["rest", "rest", "run"],
        "mean_hr_bpm": [60.0, 70.0, 120.04],
        "sdnn_ms": [50.0, 40.0, 20.0],
    })
    grouped = group_comparison(summary, "activity")
    assert grouped.loc["rest", "mean_hr_bpm"] == 65.0
    assert grouped.loc["run", "mean_hr_bpm"] == 120.0


# Author: Avery Helms assisted by Gemini
def test_signal_validation_edge_and_error():
    with pytest.raises(ValueError):
        Signal([], 250)
    with pytest.raises(ValueError):
        Signal([1.0, 2.0], 0)
    with pytest.raises(TypeError):
        Filter()


# Author: Avery Helms assisted by Gemini
def test_filter_polymorphism_across_subclasses():
    fs = 250
    t = np.arange(0, 4, 1 / fs)
    sig = Signal(np.sin(2 * np.pi * 5 * t) + 0.8 * np.sin(2 * np.pi * 60 * t), fs)
    filters = [MovingAverageFilter(5), BaselineRemovalFilter(0.4), NotchFilter()]
    outputs = [flt(sig) for flt in filters]
    assert all(isinstance(out, Signal) and len(out) == len(sig) for out in outputs)
    assert not np.allclose(outputs[0].data, outputs[1].data)
    assert np.allclose(outputs[2].data, np.sin(2 * np.pi * 5 * t), atol=1e-6)


# Author: Avery Helms assisted by Gemini
def test_filter_pipeline_polymorphism_and_type_error():
    fs = 250
    t = np.arange(0, 6, 1 / fs)
    wave = np.zeros_like(t)
    for beat_t in np.arange(0.5, 5.5, 0.8):
        wave += np.exp(-((t - beat_t) ** 2) / (2 * 0.01 ** 2))
    ecg = ECGSignal(wave, fs, "P01")

    base_pipe = FilterPipeline().add(BaselineRemovalFilter()).add(NotchFilter())
    nested_pipe = FilterPipeline().add(base_pipe).add(MovingAverageFilter(3))
    assert isinstance(base_pipe, Filter)
    assert isinstance(nested_pipe(ecg), ECGSignal)
    with pytest.raises(TypeError):
        base_pipe.add("not_a_filter")


# Author: Avery Helms assisted by Gemini
def test_build_patients_cohort_report_and_cli():
    fs = 250
    t = np.arange(0, 6, 1 / fs)
    wave = np.zeros_like(t)
    for beat_t in np.arange(0.5, 5.5, 0.8):
        wave += np.exp(-((t - beat_t) ** 2) / (2 * 0.01 ** 2))

    clean_df = pd.DataFrame({
        "patient_id": ["P01"] * len(t),
        "time_s": t,
        "voltage_mv": wave,
    })
    patients_df = pd.DataFrame({
        "patient_id": ["P01"],
        "age": [34],
        "sex": ["F"],
    })
    pipe = FilterPipeline().add(BaselineRemovalFilter()).add(NotchFilter())
    pts = build_patients(clean_df, patients_df, fs)
    rep = cohort_report(pts, pipe)
    assert rep.loc["P01", "rhythm"] == "Normal"

    answers = iter(["1", "2", "p01", "2", "P99", "bad", "3", "q"])
    hist = run_cli(pts, pipe, input_func=lambda prompt="": next(answers))
    assert hist == ["1", "2", "2", "bad", "3", "q"]

    unattached = Patient("P02", 40, "M")
    with pytest.raises(RuntimeError):
        unattached.report(pipe)
