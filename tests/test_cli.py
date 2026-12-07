"""
File: tests/test_cli.py
Project: CardioScope (EE 3326 Final Group Project)
Description: Unit tests for cardioscope.cli covering patient construction,
    cohort reporting, and scripted command-line menu behavior (Part F and Part T).
Authors / Contributors: Avery Helms assisted by Gemini
"""

from pathlib import Path

import pandas as pd
import pytest

from cardioscope.cli import build_patients, cohort_report, run_cli
from cardioscope.data_pipeline import clean_ecg, load_ecg
from cardioscope.models import (
    BaselineRemovalFilter,
    ECGSignal,
    FilterPipeline,
    NotchFilter,
    Patient,
)

FS = 250
DATA_DIR = Path("data")
ECG_CSV = DATA_DIR / "ecg_recordings.csv"
PATIENTS_CSV = DATA_DIR / "patients.csv"
TRUTH_CSV = DATA_DIR / "ground_truth.csv"


def _default_pipeline():
    """Build the standard baseline-removal and notch filter pipeline."""
    return FilterPipeline().add(BaselineRemovalFilter()).add(NotchFilter())


def _scripted(answers):
    """Return a fake input() function backed by a sequence of answers."""
    iterator = iter(answers)
    return lambda prompt="": next(iterator)


# Author: Avery Helms assisted by Gemini
def test_f1_build_patients():
    patients_df = pd.read_csv(PATIENTS_CSV)
    pts = build_patients(clean_ecg(load_ecg(ECG_CSV)), patients_df, FS)
    assert sorted(pts) == ["P01", "P02", "P03", "P04", "P05", "P06"]
    assert all(isinstance(p.ecg, ECGSignal) and len(p.ecg) == 5000 for p in pts.values())
    assert pts["P03"].age == 61


# Author: Avery Helms assisted by Gemini
def test_f2_cohort_report_vs_ground_truth():
    patients_df = pd.read_csv(PATIENTS_CSV)
    truth_df = pd.read_csv(TRUTH_CSV).set_index("patient_id")
    pts = build_patients(clean_ecg(load_ecg(ECG_CSV)), patients_df, FS)
    rep = cohort_report(pts, _default_pipeline())
    assert list(rep.index) == list(truth_df.index)
    assert (abs(rep["mean_hr_bpm"] - truth_df["true_mean_hr_bpm"]) < 1.5).all()
    assert rep.loc["P06", "rhythm"] == "Tachycardia"


# Author: Avery Helms assisted by Gemini
def test_f3_run_cli_scripted_and_errors(capsys):
    patients_df = pd.read_csv(PATIENTS_CSV)
    pts = build_patients(clean_ecg(load_ecg(ECG_CSV)), patients_df, FS)
    hist = run_cli(
        pts,
        _default_pipeline(),
        input_func=_scripted(["1", "2", "p04", "2", "P77", "help", "3", "Q"]),
    )
    captured = capsys.readouterr().out
    assert hist == ["1", "2", "2", "help", "3", "q"]
    assert "Invalid choice" in captured
    assert "P77" in captured

    unattached = {"P99": Patient("P99", 30, "M")}
    with pytest.raises(RuntimeError):
        cohort_report(unattached, _default_pipeline())