def load_ecg(path):
    """Load the ECG recordings CSV file."""
     return pd.read_csv(path)
    raise NotImplementedError()


def clean_ecg(df):
    """Return a cleaned copy of the ECG recordings."""
    print(ecg.head())
    # Step 1: Remove duplicates
    out = df.drop_duplicates().copy()

    # Step 2: Convert voltage to numeric values
    out["voltage_mv"] = pd.to_numeric(
        out["voltage_mv"],
        errors="coerce"
    ).astype(float)

    # Step 3: Mark unrealistic values as missing
    out.loc[
        out["voltage_mv"].abs() > 4,
        "voltage_mv"
    ] = np.nan

    # Step 4: Sort by patient and time
    out = out.sort_values(
        ["patient_id", "time_s"]
    ).reset_index(drop=True)

    # Step 5: Fill missing values within each patient
    out["voltage_mv"] = (
        out.groupby("patient_id")["voltage_mv"]
        .transform(
            lambda s: s.interpolate().bfill().ffill()
        )
    )

    # Step 6: Return cleaned data
    return out
    raise NotImplementedError()


def patient_signals(df):
    """Return a dict patient_id -> NumPy array of voltages (time-ordered)."""
    """Return a dictionary of patient IDs and voltage arrays."""

    return {
        pid: group.sort_values("time_s")["voltage_mv"].to_numpy()
        for pid, group in df.groupby("patient_id")
    }
    raise NotImplementedError()


def beat_table(df, fs):
    """Detect the beats of every patient and return one row per beat."""
    frames = []

    for pid, x in patient_signals(df).items():

        # Remove baseline wander
        filtered = remove_baseline(x, fs)

        # Remove 60 Hz interference
        filtered = notch_fft(filtered, fs)

        # Detect R-peaks
        peaks = detect_r_peaks(filtered, fs)

        # Convert sample indices to seconds
        times = peaks / fs

        # Calculate R-R intervals
        rr = np.r_[np.nan, np.diff(times)]

        # Create a DataFrame for this patient
        patient_beats = pd.DataFrame({
            "patient_id": pid,
            "beat": np.arange(1, len(peaks) + 1),
            "time_s": times,
            "rr_s": rr
        })

        frames.append(patient_beats)

    return pd.concat(frames, ignore_index=True)
    raise NotImplementedError()


def patient_summary(beats, patients_df):
    """Return heart-rate statistics per patient merged with patient information."""
    rows = []

    for pid, group in beats.groupby("patient_id"):

        # Get the R-R intervals, excluding NaN
        rr = group["rr_s"].dropna()

        # Calculate HRV metrics
        metrics = hrv_metrics(rr)

        # Store the patient results
        rows.append({
            "patient_id": pid,
            "n_beats": len(group),
            "mean_hr_bpm": metrics["mean_hr_bpm"],
            "sdnn_ms": metrics["sdnn_ms"]
        })

    # Convert results into a DataFrame and merge patient information
    out = pd.DataFrame(rows).merge(
        patients_df,
        on="patient_id",
        how="left"
    )

    # Classify the heart rhythm
    out["rhythm"] = out["mean_hr_bpm"].map(
        classify_heart_rate
    )

    # Calculate percentage of maximum heart rate
    out["pct_max_hr"] = [
        100 * hr / max_heart_rate(age)
        for hr, age in zip(
            out["mean_hr_bpm"],
            out["age"]
        )
    ]

    return out
    raise NotImplementedError()


def group_comparison(summary, by):
    """Return mean heart rate and SDNN for each group in column `by`."""
    return (
        summary.groupby(by)[
            ["mean_hr_bpm", "sdnn_ms"]
        ]
        .mean()
        .round(1)
    )
    raise NotImplementedError()
_SMALL_ECG = pd.DataFrame({"patient_id": ["A", "A", "A", "A", "B", "B", "B"],
                           "time_s": [0.0, 0.004, 0.008, 0.004, 0.004, 0.0, 0.008],
                           "voltage_mv": [0.1, np.nan, 0.3, np.nan, 9.0, 0.2, 0.4]})

def _test_d1():
    raw = load_ecg(ECG_CSV)
    assert len(raw) == 30_030 and list(raw.columns) == ["patient_id", "time_s", "voltage_mv"]

def _test_d2():
    before = _SMALL_ECG.copy()
    c = clean_ecg(_SMALL_ECG)
    pd.testing.assert_frame_equal(_SMALL_ECG, before)
    assert len(c) == 6
    assert c["patient_id"].tolist() == ["A", "A", "A", "B", "B", "B"]
    assert_close(c["voltage_mv"].tolist(), [0.1, 0.2, 0.3, 0.2, 0.3, 0.4])

def _test_d3():
    c = clean_ecg(load_ecg(ECG_CSV))
    assert len(c) == 30_000 and c["voltage_mv"].isna().sum() == 0
    assert c["voltage_mv"].abs().max() <= 4
    assert c.index.equals(pd.RangeIndex(len(c)))

def _test_d4():
    sig = patient_signals(clean_ecg(load_ecg(ECG_CSV)))
    assert sorted(sig) == ["P01", "P02", "P03", "P04", "P05", "P06"]
    assert all(isinstance(v, np.ndarray) and v.shape == (5000,) for v in sig.values())

def _test_d5():
    beats = beat_table(clean_ecg(load_ecg(ECG_CSV)), FS)
    assert list(beats.columns) == ["patient_id", "beat", "time_s", "rr_s"]
    counts = beats.groupby("patient_id").size()
    for _, row in TRUTH_DF.iterrows():
        assert abs(counts[row.patient_id] - row.true_beats) <= 1, f"{row.patient_id}: {counts[row.patient_id]} vs {row.true_beats}"
    assert beats.groupby("patient_id")["rr_s"].apply(lambda s: s.isna().sum()).eq(1).all()

def _test_d6():
    s = patient_summary(beat_table(clean_ecg(load_ecg(ECG_CSV)), FS), PATIENTS_DF).set_index("patient_id")
    for _, row in TRUTH_DF.iterrows():
        assert abs(s.loc[row.patient_id, "mean_hr_bpm"] - row.true_mean_hr_bpm) < 1.5, row.patient_id
    assert s.loc["P02", "rhythm"] == "Bradycardia" and s.loc["P03", "rhythm"] == "Tachycardia"
    assert s.loc["P04", "sdnn_ms"] == s["sdnn_ms"].max(), "P04 has an irregular rhythm"
    assert_close(s.loc["P01", "pct_max_hr"], 100 * s.loc["P01", "mean_hr_bpm"] / 186)

def _test_d7():
    summ = pd.DataFrame({"activity": ["rest", "rest", "run"], "mean_hr_bpm": [60.0, 70.0, 120.04], "sdnn_ms": [50.0, 40.0, 20.0]})
    g = group_comparison(summ, "activity")
    assert g.loc["rest", "mean_hr_bpm"] == 65.0 and g.loc["run", "mean_hr_bpm"] == 120.0
    assert list(g.columns) == ["mean_hr_bpm", "sdnn_ms"]

run_tests("D", [
    ("load_ecg", _test_d1, 1),
    ("clean_ecg on a small hand-made DataFrame", _test_d2, 1),
    ("clean_ecg on the full dataset", _test_d3, 1),
    ("patient_signals", _test_d4, 1),
    ("beat_table vs ground truth beat counts", _test_d5, 1),
    ("patient_summary vs ground truth heart rate", _test_d6, 1),
    ("group_comparison", _test_d7, 1),
])

