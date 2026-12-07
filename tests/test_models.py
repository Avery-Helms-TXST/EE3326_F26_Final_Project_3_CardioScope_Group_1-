"""
File: tests/test_models.py
Project: CardioScope (EE 3326 Final Group Project)
Description: Unit tests for cardioscope.models covering Signal, ECGSignal,
    Filter subclasses, FilterPipeline composition/polymorphism, and Patient
    reporting (Part E and Part T).
Authors / Contributors: Avery Helms assisted by Gemini
"""

import numpy as np
import pytest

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

FS = 250
_T = np.arange(0, 4, 1 / FS)


def _pulse_ecg(hr=75, seconds=10, fs=FS):
    """Create a clean synthetic ECG signal with narrow Gaussian pulses."""
    t = np.arange(seconds * fs) / fs
    x = np.zeros_like(t)
    for beat_time in np.arange(0.5, seconds - 0.2, 60 / hr):
        x += np.exp(-((t - beat_time) ** 2) / (2 * 0.01 ** 2))
    return x


def _default_pipeline():
    """Build the standard baseline-removal and notch filter pipeline."""
    return FilterPipeline().add(BaselineRemovalFilter()).add(NotchFilter())


# Author: <member name>
def test_e1_signal_basics_properties_and_repr():
    s = Signal(np.arange(500), 250)
    assert len(s) == 500
    assert s.duration == pytest.approx(2.0, abs=1e-6, rel=1e-6)
    assert np.allclose(s.time[:3], [0, 0.004, 0.008], atol=1e-6, rtol=1e-6)
    assert s.data.dtype == float
    assert repr(s) == "Signal(n=500, fs=250 Hz, duration=2.00 s)"


# Author: <member name>
def test_e2_validation_and_abstract_filter():
    with pytest.raises(ValueError):
        Signal([1, 2, 3], 0)
    with pytest.raises(ValueError):
        Signal([], 250)
    with pytest.raises(TypeError):
        Filter()


# Author: <member name>
def test_e3_segment_preserves_class_and_metadata():
    e = ECGSignal(np.arange(1000), 250, "PX")
    seg = e.segment(1.0, 2.0)
    assert isinstance(seg, ECGSignal)
    assert seg.patient_id == "PX"
    assert len(seg) == 250
    assert seg.data[0] == pytest.approx(250.0, abs=1e-6, rel=1e-6)
    assert len(e) == 1000


# Author: <member name>
def test_e4_filter_polymorphism_and_immutability():
    raw_wave = np.sin(2 * np.pi * 5 * _T) + 0.8 * np.sin(2 * np.pi * 60 * _T)
    x = Signal(raw_wave, FS)
    filters = [MovingAverageFilter(5), BaselineRemovalFilter(0.4), NotchFilter()]
    outputs = [flt(x) for flt in filters]
    assert all(isinstance(o, Signal) and len(o) == len(x) for o in outputs)
    assert np.allclose(outputs[2].data, np.sin(2 * np.pi * 5 * _T), atol=1e-6, rtol=1e-6)
    assert not np.allclose(outputs[0].data, outputs[1].data)
    assert np.allclose(x.data[:5], raw_wave[:5], atol=1e-6, rtol=1e-6)


# Author: <member name>
def test_e5_filter_pipeline_composite_and_polymorphism():
    p = _default_pipeline()
    assert isinstance(p, Filter) and len(p) == 2
    assert repr(p) == "FilterPipeline(BaselineRemovalFilter -> NotchFilter)"
    nested = FilterPipeline().add(p).add(MovingAverageFilter(3))
    out = nested(ECGSignal(_pulse_ecg(), FS, "PX"))
    assert len(nested) == 2 and isinstance(out, ECGSignal)
    with pytest.raises(TypeError):
        p.add("notch")


# Author: <member name>
def test_e6_ecg_signal_hr_peaks_and_hrv():
    e = ECGSignal(_pulse_ecg(hr=75), FS, "PX")
    assert e.heart_rate() == pytest.approx(75.0, abs=0.5)
    assert len(e.r_peaks()) == len(np.arange(0.5, 9.8, 0.8))
    assert e.hrv()["sdnn_ms"] < 5


# Author: <member name>
def test_e7_patient_attach_and_report():
    pat = Patient("PX", 40, "F")
    with pytest.raises(RuntimeError):
        pat.report(_default_pipeline())
    with pytest.raises(TypeError):
        pat.attach_ecg(Signal(_pulse_ecg(), FS))
    pat.attach_ecg(ECGSignal(_pulse_ecg(hr=120), FS, "PX"))
    report = pat.report(_default_pipeline())
    assert set(report) == {
        "patient_id",
        "age",
        "mean_hr_bpm",
        "rhythm",
        "sdnn_ms",
        "rmssd_ms",
        "pct_max_hr",
    }
    assert report["rhythm"] == "Tachycardia"
    assert report["pct_max_hr"] == pytest.approx(
        100 * report["mean_hr_bpm"] / 180,
        abs=1e-6,
        rel=1e-6,
    )