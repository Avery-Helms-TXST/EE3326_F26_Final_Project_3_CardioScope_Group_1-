def moving_average_filter(x, n):
    """Return the same-length moving average of x over n samples."""
    # HINT ── if n < 1: raise ValueError(...)
    if n < 1:
        raise ValueError("n must be at least 1")

    x = np.asarray(x, dtype=float)

    return np.convolve(
        x,
        np.ones(n) / n,
        mode="same"
    )
    raise NotImplementedError()


def remove_baseline(x, fs, window_s=0.6):
    """Remove slow baseline wander by subtracting a moving average."""
    x = np.asarray(x, dtype=float)

    window = max(1, int(window_s * fs))

    baseline = moving_average_filter(x, window)

    return x - baseline
    raise NotImplementedError()


def notch_fft(x, fs, f0=60.0, bandwidth=2.0):
    """Remove the frequency band f0 +/- bandwidth/2 using the FFT."""
    x = np.asarray(x, dtype=float)

    spectrum = np.fft.rfft(x)

    freqs = np.fft.rfftfreq(
        len(x),
        d=1 / fs
    )

    mask = np.abs(freqs - f0) <= bandwidth / 2

    spectrum[mask] = 0

    return np.fft.irfft(spectrum, n=len(x))
    raise NotImplementedError()


def dominant_frequency(x, fs):
    """Return the frequency (Hz) with the largest FFT magnitude, ignoring DC."""
    x = np.asarray(x, dtype=float)

    magnitude = np.abs(np.fft.rfft(x))

    freqs = np.fft.rfftfreq(
        len(x),
        d=1 / fs
    )

    return float(freqs[1:][np.argmax(magnitude[1:])])
    raise NotImplementedError()


def detect_r_peaks(x, fs, threshold_ratio=0.6, refractory_s=0.25):
    """Return the sample indices of the R-peaks in a filtered ECG."""
    x = np.asarray(x, dtype=float)

    threshold = threshold_ratio * x.max()

    min_distance = int(refractory_s * fs)

    peaks = find_peaks_simple(
        list(x),
        threshold,
        min_distance
    )

    return np.array(peaks, dtype=int)
    raise NotImplementedError()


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
        "mean_hr_bpm": float(mean_hr_bpm)
    }
    raise NotImplementedError()

_t = np.arange(0, 4, 1 / FS)

def _test_c1():
    y = moving_average_filter([0, 0, 3, 0, 0], 3)
    assert_close(y, [0, 1, 1, 1, 0])
    assert len(moving_average_filter(np.ones(100), 10)) == 100
    assert_raises(ValueError, moving_average_filter, [1, 2], 0)

def _test_c2():
    x = 2.0 + 0.5 * np.sin(2 * np.pi * 10 * _t)          # 2 mV offset + 10 Hz signal
    y = remove_baseline(x, FS, window_s=0.2)
    core = y[100:-100]
    assert abs(core.mean()) < 0.01, "offset should be removed"
    assert 0.45 < core.max() < 0.55, "the 10 Hz signal should survive"

def _test_c3():
    x = np.sin(2 * np.pi * 5 * _t) + 0.8 * np.sin(2 * np.pi * 60 * _t)
    y = notch_fft(x, FS)
    assert y.shape == x.shape and np.isrealobj(y)
    assert_close(y, np.sin(2 * np.pi * 5 * _t), tol=1e-6)

def _test_c4():
    x = 3 + np.sin(2 * np.pi * 12 * _t) + 0.3 * np.sin(2 * np.pi * 40 * _t)
    assert_close(dominant_frequency(x, FS), 12.0)

def _test_c5():
    x = np.zeros(1000)
    x[[100, 300, 500, 700, 900]] = 1.0
    x[510] = 0.9                       # too close to 500 -> ignored
    x[[200, 400]] = 0.3                # below the threshold (T waves)
    peaks = detect_r_peaks(x, FS)
    assert isinstance(peaks, np.ndarray) and np.issubdtype(peaks.dtype, np.integer)
    assert peaks.tolist() == [100, 300, 500, 700, 900]

def _test_c6():
    m = hrv_metrics([0.8, 0.85, 0.75, 0.8])
    assert_close(m["mean_rr_ms"], 800.0); assert_close(m["sdnn_ms"], 40.824829, tol=1e-5)
    assert_close(m["rmssd_ms"], 70.710678, tol=1e-5); assert_close(m["mean_hr_bpm"], 75.0)

def _test_c7():
    assert_raises(ValueError, hrv_metrics, [0.8])

run_tests("C", [
    ("moving_average_filter", _test_c1, 1),
    ("remove_baseline", _test_c2, 1),
    ("notch_fft removes 60 Hz", _test_c3, 1),
    ("dominant_frequency ignores DC", _test_c4, 1),
    ("detect_r_peaks threshold + refractory", _test_c5, 1),
    ("hrv_metrics values", _test_c6, 1),
    ("hrv_metrics too few intervals", _test_c7, 1),
])
