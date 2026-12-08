"""
File: src/cardioscope/basics.py
Project: CardioScope (EE 3326 Final Group Project)
Description: Core physiology helper functions (Part A) and plain-Python loop
    and decision utilities for heart-rate classification, peak finding,
    R-R interval irregularity, and rhythm summaries (Part B).
Authors / Contributors: Aaliyah Gabrielle Salazar
"""

def bpm_from_rr(rr_s):
    """Return the heart rate (beats/min) for an R-R interval in seconds.
    Paramters:
        rr_s(float):R-R interval in seconds.
    Returns:
        float: Heart rate in beats per minute.
    Raises:
        ValueError: If the interval is zero or negative.
    """
    # Prevent zero or negative heartbeat intervals
    if rr_s <= 0:
        raise ValueError("R-R interval must be positive")
    # Convert seconds per heartbeat to beats per minute
    return 60.0 / rr_s


def samples_to_seconds(n_samples, fs):
    """Return the duration in seconds of n_samples recorded at fs Hz.
    Parameters:
        n_samples (int): Number of recorded samples.
        fs (float): Sampling frequency in Hertz.

    Returns:
        float: Duration in seconds.

    Raises:
        ValueError: If the frequency is not positive or the sample count is negative.
    """
    # Check that the sampling frequency is valid
    if fs <= 0:
        raise ValueError("Sampling frequency must be positive")

    # Prevent a negative number of samples
    if n_samples < 0:
        raise ValueError("Number of samples cannot be negative")

    # Convert the number of samples into seconds
    return n_samples / fs
    

def max_heart_rate(age, formula="fox"):
    """Return the age-predicted maximum heart rate in beats/min.

    Parameters:
        age (float): Age of the individual in years.
        formula (str): Formula used to estimate heart rate.

    Returns:
        float: Estimated maximum heart rate in beats per minute.

    Raises: 
        ValueError: If the age is negative or the formula is invalid.
    """
    # Check that the age is not negative
    if age < 0:
        raise ValueError("Age cannot be negative")

    # Calculate maximum heart rate using the Fox formula
    if formula == "fox":
        return 220 - age

    # Calculate maximum heart rate using the Tanaka formula
    elif formula == "tanaka":
        return 208 - 0.7 * age

    # Reject formulas that are not supported
    raise ValueError("formula must be 'fox' or 'tanaka'")


def target_zone(age, low_pct=50, high_pct=85):
    """Return (low, high) heart rate of the training zone in beats/min.

    Parameters:
        age (float): Age of the individual in years.
        low_pct (float): Lower percentage of the maximum heart rate.
        high_pct (float): Upper percentage of the maximum heart rate.

    Returns:
        tuple: Lower and upper heart rate limits rounded to one decimal place.

    Raises:
        ValueError: If the percentages are invalid or age is negative.
    """

    # Ensure the percentage are valid and in the correct order
    if low_pct < 0 or high_pct < low_pct or high_pct > 100:
        raise ValueError("Invalid target-zone percentages")

    # Calculate the estimated maximum heart rate
    hr_max = max_heart_rate(age)

    # Calculate the lower and upper training heart rate limits.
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
