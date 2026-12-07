"""
File: src/cardioscope/data_pipeline.py
Project: CardioScope (EE 3326 Final Group Project)
Description: Pandas data-loading, cleaning, per-patient signal extraction,
    beat-table generation, patient summaries, and group comparisons (Part D).
Authors / Contributors: Samantha Conejo Portugal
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
    """Load the ECG recordings CSV file."""
    return pd.read_csv(path)


def clean_ecg(df):
    """Return a cleaned copy of the ECG recordings."""
    out = df.drop_duplicates().copy()

    out["voltage_mv"] = pd.to_numeric(
        out["voltage_mv"],
        errors="coerce",
    ).astype(float)

    out.loc[
        out["voltage_mv"].abs() > 4,
        "voltage_mv",
    ] = np.nan

    out = out.sort_values(
        ["patient_id", "time_s"],
    ).reset_index(drop=True)

    out["voltage_mv"] = (
        out.groupby("patient_id")["voltage_mv"]
        .transform(
            lambda s: s.interpolate().bfill().ffill(),
        )
    )

    return out


def patient_signals(df):
    """Return a dict patient_id -> NumPy array of voltages (time-ordered)."""
    return {
        pid: group.sort_values("time_s")["voltage_mv"].to_numpy()
        for pid, group in df.groupby("patient_id")
    }


def beat_table(df, fs):
    """Detect the beats of every patient and return one row per beat."""
    frames = []

    for pid, x in patient_signals(df).items():
        filtered = remove_baseline(x, fs)
        filtered = notch_fft(filtered, fs)
        peaks = detect_r_peaks(filtered, fs)
        times = peaks / fs
        rr = np.r_[np.nan, np.diff(times)]

        patient_beats = pd.DataFrame({
            "patient_id": pid,
            "beat": np.arange(1, len(peaks) + 1),
            "time_s": times,
            "rr_s": rr,
        })

        frames.append(patient_beats)

    return pd.concat(frames, ignore_index=True)


def patient_summary(beats, patients_df):
    """Return heart-rate statistics per patient merged with patient information."""
    rows = []

    for pid, group in beats.groupby("patient_id"):
        rr = group["rr_s"].dropna()
        metrics = hrv_metrics(rr)

        rows.append({
            "patient_id": pid,
            "n_beats": len(group),
            "mean_hr_bpm": metrics["mean_hr_bpm"],
            "sdnn_ms": metrics["sdnn_ms"],
        })

    out = pd.DataFrame(rows).merge(
        patients_df,
        on="patient_id",
        how="left",
    )

    out["rhythm"] = out["mean_hr_bpm"].map(
        classify_heart_rate,
    )

    out["pct_max_hr"] = [
        100 * hr / max_heart_rate(age)
        for hr, age in zip(
            out["mean_hr_bpm"],
            out["age"],
        )
    ]

    return out


def group_comparison(summary, by):
    """Return mean heart rate and SDNN for each group in column `by`."""
    return (
        summary.groupby(by)[
            ["mean_hr_bpm", "sdnn_ms"]
        ]
        .mean()
        .round(1)
    )