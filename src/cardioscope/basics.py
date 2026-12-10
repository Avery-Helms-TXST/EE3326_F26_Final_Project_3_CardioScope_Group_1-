"""
File: src/cardioscope/basics.py
Project: CardioScope (EE 3326 Final Group Project)
Description: Core physiology helper functions (Part A) and plain-Python loop
    and decision utilities for heart-rate classification, peak finding,
    R-R interval irregularity, and rhythm summaries (Part B).
Authors / Contributors: Aaliyah Gabrielle Salazar
Documentation Contributer: Gisselle Castillo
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
    """Classify a heart rate as 'Bradycardia', 'Normal' or 'Tachycardia'.

    Parameters:
        bpm (float): Heart rate in beats per minute.

    Returns:
        str: Heart rate classifications based on the BPM value.

    Raises:
        ValueError: If the heart rate is zero, negative, or greater than 300 BPM.
    """

    # Check that the heart rate is within the accepted range
    if bpm <= 0 or bpm > 300:
        raise ValueError("Heart rate must be in the range (0, 300]")

    # Heart rates below 60 BPM are classified as Bradycardia
    if bpm < 60:
        return "Bradycardia"

    # Heart rates from 60 to 100 BPM are classified as Normal
    elif bpm <= 100:
        return "Normal"

    # Heart rates above 100 BPM are classified as Tachycardia
    return "Tachycardia"


def find_peaks_simple(signal, threshold, min_distance):
    """Return indices of local maxima above threshold separated by at least min_distance samples.

    Parameters:
        signal (list): Recorded signal values.
        threshold (float): Minimum amplitude a peak must exceed.
        min_distance (int): Minimum distance betweeen detected peaks.

    Returns:
        list: Indices of the detected peaks.
    """

    # Create an empty list to store detected peak locations
    peaks = []

    # Skip the first and last samples because they lack two neighbors
    for i in range(1, len(signal) - 1):
        value = signal[i]

        # Determine whether the current sample is a local peak above the specified threshold
        is_peak = value > threshold and value > signal[i - 1] and value >= signal[i + 1]
        
        if is_peak:

            # Check if the current peak is too close to the previous peak
            if peaks and i - peaks[-1] < min_distance:

                # Keep the larger peak when two peaks are too close
                if value > signal[peaks[-1]]:
                    peaks[-1] = i
            else:

                # Add the peak when the minimum distance is satisfied
                peaks.append(i)
                
    return peaks


def count_irregular_beats(rr_list, tolerance=0.15):
    """Count R-R intervals that deviate from the mean by more than tolerance * mean.

    Parameters:
        rr_list (list): R-R intervals in seconds.
        tolerance (float): Allowed deviation from the mean.

    Returns:
        int: Number of intervals exceeding the allowed deviation.
    """

    # Return zero if the list contains no heartbeat intervals
    if len(rr_list) == 0:
        return 0

    # Calculate the sum of all R-R intervals
    total = 0.0
    for rr in rr_list:
        total += rr

    # Calculate the average R-R interval
    mean = total / len(rr_list)

    # Initialize the irregular heartbeat counter
    count = 0

    # Compare each interval to the average interval
    for rr in rr_list:

        # Increase the counter if the deviation exceeds the tolerance
        if abs(rr - mean) > tolerance * mean:
            count += 1
            
    return count


def summarize_rhythm(bpm_list):
    """Return a dict counting the heart-rate classes in bpm_list.

    Parameters: 
        bpm_list (list): Heart rate values in beats per minute.

    Returns:
        dist: Total number of readings in each heart rate category.

    Raises:
        ValueError: If a heart rate is outside the accepted range.
    """
    # Intitalize each heart rate category with a count of zero
    counts = {"Bradycardia": 0, "Normal": 0, "Tachycardia": 0}

    # Classify each heart rate and increase the corresponding count
    for bpm in bpm_list:
        counts[classify_heart_rate(bpm)] += 1
        
    return counts
