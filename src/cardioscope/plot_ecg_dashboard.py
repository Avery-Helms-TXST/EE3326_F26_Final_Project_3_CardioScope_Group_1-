import numpy as np
import matplotlib.pyplot as plt


# Contributor: Enrique Berlanga (assisted by ChatGPT)
def plot_ecg_dashboard(patient, pipeline):
    """Return a 2 x 2 dashboard of a patient's raw and filtered ECG."""
    raw = patient.ecg
    filt = pipeline(raw)
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))

    # First five seconds and detected R-peaks.
    mask = raw.time < 5
    peaks = filt.r_peaks()
    peaks = peaks[filt.time[peaks] < 5]
    ax[0, 0].plot(raw.time[mask], raw.data[mask], label="Raw", alpha=0.6)
    ax[0, 0].plot(filt.time[mask], filt.data[mask], label="Filtered")
    ax[0, 0].plot(filt.time[peaks], filt.data[peaks], "rv", label="R-peaks")
    ax[0, 0].set(title="ECG: first 5 seconds", xlabel="Time (s)", ylabel="Voltage (mV)")
    ax[0, 0].legend()

    # Frequency spectrum before and after filtering.
    freq = np.fft.rfftfreq(len(raw), d=1 / raw.fs)
    for sig, label in [(raw, "Raw"), (filt, "Filtered")]:
        magnitude = np.abs(np.fft.rfft(sig.data)) / len(sig)
        ax[0, 1].semilogy(freq, np.maximum(magnitude, 1e-12), label=label)
    ax[0, 1].set(title="Frequency spectrum", xlabel="Frequency (Hz)", ylabel="Magnitude (mV)")
    ax[0, 1].legend()

    # R-R intervals in milliseconds.
    rr = filt.rr_intervals() * 1000
    ax[1, 0].plot(np.arange(1, len(rr) + 1), rr, "o-")
    ax[1, 0].set(title="R-R tachogram", xlabel="Beat interval number", ylabel="R-R interval (ms)")

    # Patient report from the existing OOP model.
    report = patient.report(pipeline)
    text = "\n".join([
        f"Patient: {report['patient_id']}   |   Age: {report['age']}",
        f"Mean heart rate: {report['mean_hr_bpm']:.1f} bpm",
        f"Rhythm: {report['rhythm']}",
        f"SDNN: {report['sdnn_ms']:.1f} ms",
        f"RMSSD: {report['rmssd_ms']:.1f} ms",
        f"Maximum HR: {report['pct_max_hr']:.1f}% of predicted",
    ])
    ax[1, 1].set_title("Patient report")
    ax[1, 1].axis("off")
    ax[1, 1].text(0.05, 0.5, text, transform=ax[1, 1].transAxes,
                  va="center", fontsize=13, linespacing=1.7)

    fig.tight_layout()
    return fig
