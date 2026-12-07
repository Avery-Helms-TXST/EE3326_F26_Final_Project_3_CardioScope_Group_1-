"""
File: tests/test_basics.py
Project: CardioScope (EE 3326 Final Group Project)
Description: Unit tests for cardioscope.basics covering normal cases,
    edge cases, and expected error conditions.
Authors / Contributors: Aaliyah Gabrielle Salazar
"""

import pytest
from cardioscope.basics import (
    bpm_from_rr,
    classify_heart_rate,
    count_irregular_beats,
    find_peaks_simple,
    max_heart_rate,
    samples_to_seconds,
    summarize_rhythm,
    target_zone,
)


# Author: Aaliyah Gabrielle Salazar
def test_bpm_from_rr_normal_and_edge():
    assert bpm_from_rr(0.8) == pytest.approx(75.0)
    assert bpm_from_rr(1.0) == pytest.approx(60.0)


# Author: Aaliyah Gabrielle Salazar
def test_bpm_from_rr_invalid():
    with pytest.raises(ValueError):
        bpm_from_rr(0)


# Author: Aaliyah Gabrielle Salazar
def test_samples_to_seconds_normal_and_edge():
    assert samples_to_seconds(5000, 250) == pytest.approx(20.0)
    assert samples_to_seconds(0, 250) == pytest.approx(0.0)


# Author: Aaliyah Gabrielle Salazar
def test_samples_to_seconds_invalid():
    with pytest.raises(ValueError):
        samples_to_seconds(100, 0)
    with pytest.raises(ValueError):
        samples_to_seconds(-1, 250)


# Author: Aaliyah Gabrielle Salazar
def test_max_heart_rate_formulas():
    assert max_heart_rate(40) == 180
    assert max_heart_rate(40, formula="tanaka") == pytest.approx(180.0)
    assert max_heart_rate(20, "tanaka") == pytest.approx(194.0)


# Author: Aaliyah Gabrielle Salazar
def test_max_heart_rate_invalid():
    with pytest.raises(ValueError):
        max_heart_rate(30, "magic")
    with pytest.raises(ValueError):
        max_heart_rate(-5)


# Author: Aaliyah Gabrielle Salazar
def test_target_zone_normal_and_invalid():
    assert target_zone(20) == (100.0, 170.0)
    assert target_zone(45, 60, 80) == (105.0, 140.0)
    with pytest.raises(ValueError):
        target_zone(30, 90, 80)


# Author: Aaliyah Gabrielle Salazar
def test_classify_heart_rate_boundaries_and_invalid():
    for bpm, label in [
        (45, "Bradycardia"),
        (59.9, "Bradycardia"),
        (60, "Normal"),
        (100, "Normal"),
        (100.1, "Tachycardia"),
        (180, "Tachycardia"),
    ]:
        assert classify_heart_rate(bpm) == label
    for bad in [0, -10, 350]:
        with pytest.raises(ValueError):
            classify_heart_rate(bad)


# Author: Aaliyah Gabrielle Salazar
def test_find_peaks_simple_cases():
    assert find_peaks_simple([0, 1, 0, 3, 0, 0, 2, 0], 0.5, 1) == [1, 3, 6]
    assert find_peaks_simple([0, 2, 2, 0], 1, 1) == [1]
    assert find_peaks_simple([5, 1, 1, 5], 0, 1) == []
    assert find_peaks_simple([0, 1, 0, 3, 0, 0, 2, 0], 0.5, 3) == [3, 6]
    assert find_peaks_simple([0, 1, 0, 3, 0, 0, 2, 0], 1.5, 1) == [3, 6]


# Author: Aaliyah Gabrielle Salazar
def test_count_irregular_beats_cases():
    assert count_irregular_beats([1.0, 1.0, 1.0, 1.5, 0.5]) == 2
    assert count_irregular_beats([0.8, 0.82, 0.79]) == 0
    assert count_irregular_beats([]) == 0
    assert count_irregular_beats([1.0, 1.0, 1.0, 1.5, 0.5], tolerance=0.6) == 0


# Author: Aaliyah Gabrielle Salazar
def test_summarize_rhythm_cases():
    assert summarize_rhythm([50, 70, 80, 120]) == {
        "Bradycardia": 1,
        "Normal": 2,
        "Tachycardia": 1,
    }
    assert summarize_rhythm([]) == {
        "Bradycardia": 0,
        "Normal": 0,
        "Tachycardia": 0,
    }