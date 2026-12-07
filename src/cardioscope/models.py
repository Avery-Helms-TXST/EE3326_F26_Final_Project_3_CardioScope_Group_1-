"""
File: src/cardioscope/models.py
Project: CardioScope (EE 3326 Final Group Project)
Description: Object-oriented signal, ECG recording, filter hierarchy,
    composite filter pipeline, and patient reporting model (Part E).
Authors / Contributors: Avery Helms assisted by Gemini
"""

from abc import ABC, abstractmethod
import copy

import numpy as np

from cardioscope.basics import classify_heart_rate, max_heart_rate, samples_to_seconds
from cardioscope.numerics import detect_r_peaks, hrv_metrics, moving_average_filter, notch_fft, remove_baseline


class Signal:
    """A uniformly sampled 1-D signal."""

    def __init__(self, data, fs, units="mV"):
        arr = np.asarray(data, dtype=float)
        if fs <= 0:
            raise ValueError("Sampling frequency must be positive")
        if arr.size == 0:
            raise ValueError("Signal data must not be empty")
        self.data = arr
        self.fs = fs
        self.units = units

    def __len__(self):
        """Return the number of samples in the signal."""
        return len(self.data)

    @property
    def duration(self):
        """Return signal duration in seconds."""
        return samples_to_seconds(len(self), self.fs)

    @property
    def time(self):
        """Return array of sample timestamps in seconds."""
        return np.arange(len(self)) / self.fs

    def copy_with(self, data):
        """Return a copy of this signal (same class and metadata) holding new data.

        PROVIDED: copy.copy makes a new object of the SAME class (Signal or ECGSignal) with the same
        attributes (fs, units, patient_id ...); we then replace only its data. Every filter uses this.
        """
        new = copy.copy(self)
        new.data = np.asarray(data, dtype=float)
        return new

    def segment(self, start_s, end_s):
        """Return a new signal of the same class sliced to [start_s, end_s) seconds."""
        mask = (self.time >= start_s) & (self.time < end_s)
        return self.copy_with(self.data[mask])

    def __repr__(self):
        """Return a readable summary representation of the signal."""
        return (
            f"{type(self).__name__}(n={len(self)}, "
            f"fs={self.fs:g} Hz, duration={self.duration:.2f} s)"
        )


class ECGSignal(Signal):
    """An ECG recording belonging to one patient."""

    def __init__(self, data, fs, patient_id, units="mV"):
        super().__init__(data, fs, units)
        self.patient_id = patient_id

    def r_peaks(self):
        """Return sample indices of detected R-peaks."""
        return detect_r_peaks(self.data, self.fs)

    def rr_intervals(self):
        """Return R-R intervals in seconds between neighbouring R-peaks."""
        return np.diff(self.r_peaks()) / self.fs

    def hrv(self):
        """Return heart-rate-variability metrics dictionary."""
        return hrv_metrics(self.rr_intervals())

    def heart_rate(self):
        """Return mean heart rate in beats per minute."""
        return self.hrv()["mean_hr_bpm"]


class Filter(ABC):
    """Abstract signal filter. Subclasses implement apply()."""

    @abstractmethod
    def apply(self, signal):
        """Return a new, filtered signal."""

    def __call__(self, signal):
        """Apply the filter when called as a function."""
        return self.apply(signal)


class MovingAverageFilter(Filter):
    """Smooth a signal with an n-sample moving average filter."""

    def __init__(self, n=5):
        self.n = n

    def apply(self, signal):
        """Return a new signal smoothed by the moving average filter."""
        return signal.copy_with(moving_average_filter(signal.data, self.n))


class BaselineRemovalFilter(Filter):
    """Remove slow baseline drift using a moving-average window."""

    def __init__(self, window_s=0.6):
        self.window_s = window_s

    def apply(self, signal):
        """Return a new signal with baseline wander removed."""
        return signal.copy_with(remove_baseline(signal.data, signal.fs, self.window_s))


class NotchFilter(Filter):
    """Remove power-line interference around a center frequency using FFT."""

    def __init__(self, f0=60.0, bandwidth=2.0):
        self.f0 = f0
        self.bandwidth = bandwidth

    def apply(self, signal):
        """Return a new signal with the target frequency band notched out."""
        return signal.copy_with(
            notch_fft(signal.data, signal.fs, self.f0, self.bandwidth)
        )


class FilterPipeline(Filter):
    """A sequence of filters that behaves like a single filter."""

    def __init__(self):
        self.filters = []

    def add(self, f):
        """Append a Filter instance to the pipeline and return self."""
        if not isinstance(f, Filter):
            raise TypeError("Pipeline items must be Filter instances")
        self.filters.append(f)
        return self

    def apply(self, signal):
        """Apply each filter in sequence and return the resulting signal."""
        current = signal
        for flt in self.filters:
            current = flt.apply(current)
        return current

    def __len__(self):
        """Return the number of filters in the pipeline."""
        return len(self.filters)

    def __repr__(self):
        """Return a chain representation of the pipeline filters."""
        names = " -> ".join(type(flt).__name__ for flt in self.filters)
        return f"FilterPipeline({names})"


class Patient:
    """A patient with demographic data and an ECG recording."""

    def __init__(self, patient_id, age, sex):
        self.patient_id = patient_id
        self.age = age
        self.sex = sex
        self.ecg = None

    def attach_ecg(self, signal):
        """Attach an ECGSignal to the patient."""
        if not isinstance(signal, ECGSignal):
            raise TypeError("Expected an ECGSignal instance")
        self.ecg = signal

    def report(self, pipeline):
        """Return clinical-style heart-rate and HRV metrics on the filtered ECG."""
        if self.ecg is None:
            raise RuntimeError("No ECG attached to patient")
        metrics = pipeline(self.ecg).hrv()
        mean_hr = metrics["mean_hr_bpm"]
        return {
            "patient_id": self.patient_id,
            "age": self.age,
            "mean_hr_bpm": mean_hr,
            "rhythm": classify_heart_rate(mean_hr),
            "sdnn_ms": metrics["sdnn_ms"],
            "rmssd_ms": metrics["rmssd_ms"],
            "pct_max_hr": 100 * mean_hr / max_heart_rate(self.age),
        }