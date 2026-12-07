"""
File: src/cardioscope/cli.py
Project: CardioScope (EE 3326 Final Group Project)
Description: Cohort builder, summary report generator, and testable
    command-line interface for CardioScope (Part F).
Authors / Contributors: Avery Helms assisted by Gemini
"""

import pandas as pd

from cardioscope.data_pipeline import patient_signals
from cardioscope.models import ECGSignal, Patient


def build_patients(clean_df, patients_df, fs):
    """Return a dict patient_id -> Patient with its ECG attached."""
    signals = patient_signals(clean_df)
    patients = {}
    for _, info in patients_df.iterrows():
        pid = info["patient_id"]
        patient = Patient(pid, int(info["age"]), info["sex"])
        patient.attach_ecg(ECGSignal(signals[pid], fs, pid))
        patients[pid] = patient
    return patients


def cohort_report(patients, pipeline):
    """Return a DataFrame with the report of every patient."""
    rows = [patient.report(pipeline) for patient in patients.values()]
    return pd.DataFrame(rows).set_index("patient_id").round(1)


def run_cli(patients, pipeline, input_func=input):
    """Menu-driven interface to CardioScope. Returns the list of menu choices."""
    history = []
    while True:
        print("\n=== CardioScope Menu ===")
        print("1) List patients")
        print("2) Report for one patient")
        print("3) Cohort report")
        print("q) Quit")
        choice = input_func("Choice: ").strip().lower()
        history.append(choice)

        if choice == "1":
            for pid, patient in patients.items():
                print(f"{pid}: age={patient.age}, sex={patient.sex}")
        elif choice == "2":
            pid = input_func("Patient id: ").strip().upper()
            if pid not in patients:
                print(f"Unknown patient id: {pid}")
                continue
            print(patients[pid].report(pipeline))
        elif choice == "3":
            print(cohort_report(patients, pipeline))
        elif choice == "q":
            return history
        else:
            print("Invalid choice")