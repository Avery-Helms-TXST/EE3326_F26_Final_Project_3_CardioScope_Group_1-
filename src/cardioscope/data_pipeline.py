"""
File: tests/test_data_pipeline.py
Project: CardioScope (EE 3326 Final Group Project)
Description: Unit tests for cardioscope.data_pipeline matching the Part D
    notebook checks, including a small hand-made DataFrame test and
    ground-truth validation on the full dataset.
Authors / Contributors: Samantha Conejo Portugal, edits by Avery Helms
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cardioscope.data_pipeline import (
    beat_table,
    clean_ecg,
    group_comparison,
    load_ecg,
    patient_signals,
    patient_summary,
)

FS = 250
DATA_DIR = Path("data")
ECG_CSV = DATA_DIR / "ecg_recordings.csv"
PATIENTS_CSV = DATA_DIR / "patients.csv"
TRUTH_CSV = DATA_DIR / "ground_truth.csv"

_SMALL_ECG = pd.DataFrame({
    "patient_id": ["A", "A", "A", "A", "B", "B", "B"],
    "time_s": [0.0, 0.004, 0.008, 0.004, 0.004, 0.0, 0.008],
    "voltage_mv": [0.1, np.nan, 0.3, np.nan, 9.0, 0.2, 0.4],
})


# Author: Samantha Conejo Portugal
def test_d1_load_ecg():
    raw = load_ecg(ECG_CSV)
    assert len(raw) == 30_030
    assert list(raw.columns) == ["patient_id", "time_s", "voltage_mv"]


# Author: Samantha Conejo Portugal
def test_d2_clean_ecg_small_dataframe():
    before = _SMALL_ECG.copy()
    c = clean_ecg(_SMALL_ECG)
    pd.testing.assert_frame_equal(_SMALL_ECG, before)
    assert len(c) == 6
    assert c["patient_id"].tolist() == ["A", "A", "A", "B", "B", "B"]
    assert np.allclose(c["voltage_mv"].tolist(), [0.1, 0.2, 0.3, 0.2, 0.3, 0.4], atol=1e-6, rtol=1e-6)


# Author: Samantha Conejo Portugal
def test_d3_clean_ecg_full_dataset():
    c = clean_ecg(load_ecg(ECG_CSV))
    assert len(c) == 30_000
    assert c["voltage_mv"].isna().sum() == 0
    assert c["voltage_mv"].abs().max() <= 4
    assert c.index.equals(pd.RangeIndex(len(c)))


# Author: Samantha Conejo Portugal
def test_d4_patient_signals():
    sig = patient_signals(clean_ecg(load_ecg(ECG_CSV)))
    assert sorted(sig) == ["P01", "P02", "P03", "P04", "P05", "P06"]
    assert all(isinstance(v, np.ndarray) and v.shape == (5000,) for v in sig.values())


# Author: Samantha Conejo Portugal
def test_d5_beat_table_vs_ground_truth():
    truth_df = pd.read_csv(TRUTH_CSV)
    beats = beat_table(clean_ecg(load_ecg(ECG_CSV)), FS)
    assert list(beats.columns) == ["patient_id", "beat", "time_s", "rr_s"]
    counts = beats.groupby("patient_id").size()
    for _, row in truth_df.iterrows():
        assert abs(counts[row.patient_id] - row.true_beats) <= 1, (
            f"{row.patient_id}: {counts[row.patient_id]} vs {row.true_beats}"
        )
    assert beats.groupby("patient_id")["rr_s"].apply(lambda s: s.isna().sum()).eq(1).all()


# Author: Samantha Conejo Portugal
def test_d6_patient_summary_vs_ground_truth():
    patients_df = pd.read_csv(PATIENTS_CSV)
    truth_df = pd.read_csv(TRUTH_CSV)
    s = patient_summary(beat_table(clean_ecg(load_ecg(ECG_CSV)), FS), patients_df).set_index("patient_id")
    for _, row in truth_df.iterrows():
        assert abs(s.loc[row.patient_id, "mean_hr_bpm"] - row.true_mean_hr_bpm) < 1.5, row.patient_id
    assert s.loc["P02", "rhythm"] == "Bradycardia"
    assert s.loc["P03", "rhythm"] == "Tachycardia"
    assert s.loc["P04", "sdnn_ms"] == s["sdnn_ms"].max(), "P04 has an irregular rhythm"
    assert s.loc["P01", "pct_max_hr"] == pytest.approx(100 * s.loc["P01", "mean_hr_bpm"] / 186, abs=1e-6, rel=1e-6)


# Author: Samantha Conejo Portugal
def test_d7_group_comparison():
    summ = pd.DataFrame({
        "activity": ["rest", "rest", "run"],
        "mean_hr_bpm": [60.0, 70.0, 120.04],
        "sdnn_ms": [50.0, 40.0, 20.0],
    })
    g = group_comparison(summ, "activity")
    assert g.loc["rest", "mean_hr_bpm"] == 65.0
    assert g.loc["run", "mean_hr_bpm"] == 120.0
    assert list(g.columns) == ["mean_hr_bpm", "sdnn_ms"]