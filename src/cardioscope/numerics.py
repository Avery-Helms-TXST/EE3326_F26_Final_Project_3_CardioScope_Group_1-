"""
File: src/cardioscope/numerics.py
Project: CardioScope (EE 3326 Final Group Project)
Description: Vectorized NumPy signal-processing utilities for moving-average
    filtering, baseline wander removal, FFT notch filtering, dominant
    frequency estimation, R-peak detection, and HRV metrics (Part C).
Authors / Contributors: Samantha Conejo Portugal assisted by ChatGpt, edit by Avery Helms
"""

import numpy as np

from cardioscope.basics import find_peaks_simple


def moving_average_filter(x, n):
    """Return the same-length moving average of x over n samples."""
    if n < 1:
        raise ValueError("n must be at least 1")

    x = np.asarray(x, dtype=float)

    return np.convolve(
        x,
        np.ones(n) / n,
        mode="same",
    )


def remove_baseline(x, fs, window_s=0.6):
    """Remove slow baseline wander by subtracting a moving average."""
    x = np.asarray(x, dtype=float)

    window = max(1, int(window_s * fs))

    baseline = moving_average_filter(x, window)

    return x - baseline


def notch_fft(x, fs, f0=60.0, bandwidth=2.0):
    """Remove the frequency band f0 +/- bandwidth/2 using the FFT."""
    x = np.asarray(x, dtype=float)

    spectrum = np.fft.rfft(x)

    freqs = np.fft.rfftfreq(
        len(x),
        d=1 / fs,
    )

    mask = np.abs(freqs - f0) <= bandwidth / 2

    spectrum[mask] = 0

    return np.fft.irfft(spectrum, n=len(x))


def dominant_frequency(x, fs):
    """Return the frequency (Hz) with the largest FFT magnitude, ignoring DC."""
    x = np.asarray(x, dtype=float)

    magnitude = np.abs(np.fft.rfft(x))

    freqs = np.fft.rfftfreq(
        len(x),
        d=1 / fs,
    )

    return float(freqs[1:][np.argmax(magnitude[1:])])


def detect_r_peaks(x, fs, threshold_ratio=0.6, refractory_s=0.25):
    """Return the sample indices of the R-peaks in a filtered ECG."""
    x = np.asarray(x, dtype=float)

    threshold = threshold_ratio * x.max()

    min_distance = int(refractory_s * fs)

    peaks = find_peaks_simple(
        list(x),
        threshold,
        min_distance,
    )

    return np.array(peaks, dtype=int)


def hrv_metrics(rr_s):
    """Return heart-rate-variability metrics for an array of R-R intervals (seconds)."""
    rr = np.asarray(rr_s, dtype=float)

    if rr.size < 2:
        raise ValueError("At least two intervals are required")

    mean_rr_ms = rr.mean() * 1000

    sdnn_ms = rr.std(ddof=1) * 1000

    rmssd_ms = np.sqrt(
        np.mean(np.diff(rr) ** 2)
    ) * 1000

    mean_hr_bpm = 60 / rr.mean()

    return {
        "mean_rr_ms": float(mean_rr_ms),
        "sdnn_ms": float(sdnn_ms),
        "rmssd_ms": float(rmssd_ms),
        "mean_hr_bpm": float(mean_hr_bpm),
    }
