"""
File: src/cardioscope/data_pipeline.py
Project: CardioScope (EE 3326 Final Group Project)
Description: Pandas data-loading, cleaning, per-patient signal extraction,
    beat-table generation, patient summaries, and group comparisons (Part D).
Authors / Contributors: Samantha Conejo Portugal assisted by ChatGpt
Documentation Contributer: Gisselle Castillo
"""

import numpy as np
import pandas as pd

from cardioscope.basics import classify_heart_rate, max_heart_rate
from cardioscope.numerics import (
    detect_r_peaks,
    hrv_metrics,
    notch_fft,
    remove_baseline,
)


def load_ecg(path):
    """Load the ECG recordings CSV file.

    Parameters:
        path (str): File path to the ECG recordings CSV file.

    Returns:
        pandas.DataFrame: ECG recordings loaded from the CSV file.
    """
    
    # Read the CSV file and convert it into a Pandas DataFrame
    return pd.read_csv(path)


def clean_ecg(df):
    """Return a cleaned copy of the ECG recordings.

    Parameters:
        df (pandas.DataFrame): Original ECG recordings.

    Returns:
        pandas.DataFrame: Cleaned and time-ordered ECG recordings with missing voltage values filled where possible.
    """

    # Remove duplicate rows without modifying the original DataFrame
    out = df.drop_duplicates().copy()

    # Convert voltage readings to numbers and replace invalid entries with NaN
    out["voltage_mv"] = pd.to_numeric(
        out["voltage_mv"],
        errors="coerce",
    ).astype(float)

    # Mark voltagge readings outside the accpeted range as missing
    out.loc[
        out["voltage_mv"].abs() > 4,
        "voltage_mv",
    ] = np.nan

    # Sort recordings by patient ID and recording time
    # Reset the index after sorting
    out = out.sort_values(
        ["patient_id", "time_s"],
    ).reset_index(drop=True)

    # Fill missing voltage values separately for each patient
    # Use interpolation, backward filling, and forward filling

    out["voltage_mv"] = (
        out.groupby("patient_id")["voltage_mv"]
        .transform(
            lambda s: s.interpolate().bfill().ffill(),
        )
    )

    return out


def patient_signals(df):
    """Return a dict patient_id -> NumPy array of voltages (time-ordered).

    Parameters:
        df (pandas.DataFrmae): ECG recordings containing patient IDs, recording times, and voltage values.

    Returns:
        dict: Patient IDs mapped to their time ordered NumPy arrays of voltage readings.
    """

    # Group recordings by patient ID
    # Sort each patient's readings by time and convert them into a NumPy array
    return {
        pid: group.sort_values("time_s")["voltage_mv"].to_numpy()
        for pid, group in df.groupby("patient_id")
    }


def beat_table(df, fs):
    """Detect the beats of every patient and return one row per beat.

    Parameters:
        df (pandas.DataFrame): Cleaned ECG recordings.
        fs (float): Sampling frequency in Hertz.

    Returns:
        pandas.DataFrame: Detected heartbeats containing patient IDs,
                            beat numbers, recording times, and R-R intevals
                            in seconds.
    """
    # Store the heartbeat DataFrames for individual patients
    frames = []

    # Process the ECG signal of each patient separately
    for pid, x in patient_signals(df).items():

        # Remove slow changes in the ECG baseline
        filtered = remove_baseline(x, fs)

        # Remove unwanted frequency interference
        filtered = notch_fft(filtered, fs)

        # Detect the sample indices of individual heartbeats
        peaks = detect_r_peaks(filtered, fs)

        # Convert heartbeat sample indices into seconds
        times = peaks / fs

        # Calculate the time between consecutive heartbeats
        # The first heartbeat has no previous interval
        rr = np.r_[np.nan, np.diff(times)]

        # Create a DataFrame containing the detected heartbeat data
        patient_beats = pd.DataFrame({
            "patient_id": pid,
            "beat": np.arange(1, len(peaks) + 1),
            "time_s": times,
            "rr_s": rr,
        })

        frames.append(patient_beats)

    return pd.concat(frames, ignore_index=True)


def patient_summary(beats, patients_df):
    """Return heart-rate statistics per patient merged with patient information.

    Parameters:
        beats (pandas.DataFrame): Detected heartbeat data containing patient IDs and R-R intervals.
        patients_df (pandas.DataFrame): Patient information, including patient IDs and ages.

    Returns:
        pandas.DataFrame: Patient summaries containing heartbeat counts,
                            mean heart rates, SDNN, rhythm classifications,
                            and percentages of estimated maximum heart rate.
    """

    # Store the calcualted statistics for each patient
    rows = []

    # Group the detected heartbeats by patient ID
    for pid, group in beats.groupby("patient_id"):

        # Remove missing R-R intervals before calculating statisitcs
        rr = group["rr_s"].dropna()

        # Calculate heart rate variability metrics using Part C
        metrics = hrv_metrics(rr)

        # Store the heartbeat count and calculated statistics
        rows.append({
            "patient_id": pid,
            "n_beats": len(group),
            "mean_hr_bpm": metrics["mean_hr_bpm"],
            "sdnn_ms": metrics["sdnn_ms"],
        })

    # Merge calculated statistics with the patient information
    # Keep all patients present in the calculated statistics
    out = pd.DataFrame(rows).merge(
        patients_df,
        on="patient_id",
        how="left",
    )

    # Classify each patient's mean heart rate using Part B
    out["rhythm"] = out["mean_hr_bpm"].map(
        classify_heart_rate,
    )

    # Calculate the percentage of each patient's age predicted
    # maximum heart rate using the Part A function
    out["pct_max_hr"] = [
        100 * hr / max_heart_rate(age)
        for hr, age in zip(
            out["mean_hr_bpm"],
            out["age"],
        )
    ]

    return out


def group_comparison(summary, by):
    """Return mean heart rate and SDNN for each group in column `by`.

    Parameters:
        summary (pandas.DataFrame): Patient summary containing heart rate and SDNN statistics.
        by (str): Column name used to group patients.

    Returns:
        pandas.DateFrame: Average geart rate and SDNN for each group, rounded to one decimal place.

    """

    # Group patients using the specified column
    # Calculate the mean heart rate and SDNN for each group
    # Round the resulting statistice to one decimal place
    return (
        summary.groupby(by)[
            ["mean_hr_bpm", "sdnn_ms"]
        ]
        .mean()
        .round(1)
    )
