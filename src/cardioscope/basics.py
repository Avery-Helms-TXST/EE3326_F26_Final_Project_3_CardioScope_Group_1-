"""
File: src/cardioscope/basics.py
Project: CardioScope (EE 3326 Final Group Project)
Description: Core physiology helper functions (Part A) and plain-Python loop
    and decision utilities for heart-rate classification, peak finding,
    R-R interval irregularity, and rhythm summaries (Part B).
Authors / Contributors: Aaliyah Gabrielle Salazar
"""

def bpm_from_rr(rr_s):
    """Return the heart rate (beats/min) for an R-R interval in seconds."""
    if rr_s <= 0:
        raise ValueError("R-R interval must be positive")
    return 60.0 / rr_s


def samples_to_seconds(n_samples, fs):
    """Return the duration in seconds of n_samples recorded at fs Hz."""
    if fs <= 0:
        raise ValueError("Sampling frequency must be positive")
    if n_samples < 0:
        raise ValueError("Number of samples cannot be negative")
    return n_samples / fs


def max_heart_rate(age, formula="fox"):
    """Return the age-predicted maximum heart rate in beats/min."""
    if age < 0:
        raise ValueError("Age cannot be negative")
    if formula == "fox":
        return 220 - age
    elif formula == "tanaka":
        return 208 - 0.7 * age
    raise ValueError("formula must be 'fox' or 'tanaka'")


def target_zone(age, low_pct=50, high_pct=85):
    """Return (low, high) heart rate of the training zone in beats/min."""
    if low_pct < 0 or high_pct < low_pct or high_pct > 100:
        raise ValueError("Invalid target-zone percentages")
    hr_max = max_heart_rate(age)
    return (round(hr_max * low_pct / 100, 1), round(hr_max * high_pct / 100, 1))


def classify_heart_rate(bpm):
    """Classify a heart rate as 'Bradycardia', 'Normal' or 'Tachycardia'."""
    if bpm <= 0 or bpm > 300:
        raise ValueError("Heart rate must be in the range (0, 300]")
    if bpm < 60:
        return "Bradycardia"
    elif bpm <= 100:
        return "Normal"
    return "Tachycardia"


def find_peaks_simple(signal, threshold, min_distance):
    """Return indices of local maxima above threshold separated by at least min_distance samples."""
    peaks = []
    for i in range(1, len(signal) - 1):
        value = signal[i]
        is_peak = value > threshold and value > signal[i - 1] and value >= signal[i + 1]
        if is_peak:
            if peaks and i - peaks[-1] < min_distance:
                if value > signal[peaks[-1]]:
                    peaks[-1] = i
            else:
                peaks.append(i)
    return peaks


def count_irregular_beats(rr_list, tolerance=0.15):
    """Count R-R intervals that deviate from the mean by more than tolerance * mean."""
    if len(rr_list) == 0:
        return 0
    total = 0.0
    for rr in rr_list:
        total += rr
    mean = total / len(rr_list)
    count = 0
    for rr in rr_list:
        if abs(rr - mean) > tolerance * mean:
            count += 1
    return count


def summarize_rhythm(bpm_list):
    """Return a dict counting the heart-rate classes in bpm_list."""
    counts = {"Bradycardia": 0, "Normal": 0, "Tachycardia": 0}
    for bpm in bpm_list:
        counts[classify_heart_rate(bpm)] += 1
    return counts