\# CardioScope — ECG Signal Processing \& Heart-Rate Analytics



\*\*Course:\*\* EE 3326 (Fall 2026) — Final Group Project  

\*\*Group:\*\* Group 1



CardioScope is a modular Python package and interactive notebook workflow for loading and cleaning multi-patient ECG recordings, detecting R-peaks, computing heart-rate variability (HRV) metrics, applying polymorphic signal-processing filters, and generating clinical-style patient and cohort reports.



\---



\## Project Structure



```text

EE3326\_F26\_Final\_Project\_3\_CardioScope\_Group\_1-/

├── data/                         # Generated synthetic CSV datasets (patients.csv, ecg\_recordings.csv, ground\_truth.csv)

├── notebooks/                    # Course project notebook with inline checks and demos

├── src/

│   └── cardioscope/

│       ├── \_\_init\_\_.py             # Package initialization and public exports

│       ├── basics.py             # Parts A \& B: R-R conversions, max HR, target zones, rhythm classification, peak/beat helpers

│       ├── numerics.py           # Part C: Moving-average filter, baseline removal, FFT notch filter, R-peak \& HRV metrics

│       ├── data\_pipeline.py      # Part D: Pandas loading, cleaning, per-patient signals, beat tables, and summaries

│       ├── models.py             # Part E: Signal, ECGSignal, abstract Filter hierarchy, FilterPipeline, and Patient

│       └── cli.py                # Part F: Patient cohort builder, cohort report DataFrame, and menu-driven CLI

├── tests/

│   ├── test\_basics.py            # Unit tests for Parts A \& B

│   ├── test\_numerics.py          # Unit tests for Part C

│   ├── test\_data\_pipeline.py     # Unit tests for Part D (including small hand-made DataFrame tests)

│   ├── test\_models.py            # Unit tests for Part E (including OOP filter polymorphism)

│   ├── test\_cli.py               # Unit tests for Part F

│   └── test\_cardioscope.py       # Consolidated 15-test suite across Parts A–F

├── pyproject.toml                # Editable package configuration (`src/` layout)

├── .gitignore

└── README.md

```



\---



\## Setup \& Installation



1\. \*\*Activate the course environment:\*\*

&#x20;  ```bash

&#x20;  conda activate EE3326\_F26

&#x20;  ```



2\. \*\*Install `cardioscope` in editable mode from the repository root:\*\*

&#x20;  ```bash

&#x20;  pip install -e .

&#x20;  ```



3\. \*\*Generate the dataset CSVs:\*\*  

&#x20;  Run the dataset-generation cell in the project notebook so `data/patients.csv`, `data/ecg\_recordings.csv`, and `data/ground\_truth.csv` are created in the `data/` directory at the project root.



\---



\## Running the Test Suite (Part T)



Run `pytest` from the repository root:



```bash

pytest -v

```



\### Latest `pytest -v` Output



================================================= test session starts =================================================
platform win32 -- Python 3.12.13, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\avehe\anaconda3\envs\EE3326_F26\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\avehe\Desktop\School\TXST\2026_Fall\EE3326_F26\EE3326_F26_Final_Project_3_CardioScope_Group_1-
configfile: pyproject.toml
plugins: anyio-4.12.1
collected 48 items

tests/test_basics.py::test_bpm_from_rr_normal_and_edge PASSED                                                    [  2%]
tests/test_basics.py::test_bpm_from_rr_invalid PASSED                                                            [  4%]
tests/test_basics.py::test_samples_to_seconds_normal_and_edge PASSED                                             [  6%]
tests/test_basics.py::test_samples_to_seconds_invalid PASSED                                                     [  8%]
tests/test_basics.py::test_max_heart_rate_formulas PASSED                                                        [ 10%]
tests/test_basics.py::test_max_heart_rate_invalid PASSED                                                         [ 12%]
tests/test_basics.py::test_target_zone_normal_and_invalid PASSED                                                 [ 14%]
tests/test_basics.py::test_classify_heart_rate_boundaries_and_invalid PASSED                                     [ 16%]
tests/test_basics.py::test_find_peaks_simple_cases PASSED                                                        [ 18%]
tests/test_basics.py::test_count_irregular_beats_cases PASSED                                                    [ 20%]
tests/test_basics.py::test_summarize_rhythm_cases PASSED                                                         [ 22%]
tests/test_cardioscope.py::test_bpm_from_rr_normal_case PASSED                                                   [ 25%]
tests/test_cardioscope.py::test_bpm_from_rr_rejects_bad_input PASSED                                             [ 27%]
tests/test_cardioscope.py::test_max_heart_rate_and_target_zone PASSED                                            [ 29%]
tests/test_cardioscope.py::test_classify_heart_rate_boundaries_and_error PASSED                                  [ 31%]
tests/test_cardioscope.py::test_find_peaks_simple_edge_and_refractory PASSED                                     [ 33%]
tests/test_cardioscope.py::test_count_irregular_beats_and_summarize_rhythm PASSED                                [ 35%]
tests/test_cardioscope.py::test_moving_average_filter_normal_and_error PASSED                                    [ 37%]
tests/test_cardioscope.py::test_notch_fft_and_dominant_frequency PASSED                                          [ 39%]
tests/test_cardioscope.py::test_detect_r_peaks_and_hrv_metrics PASSED                                            [ 41%]
tests/test_cardioscope.py::test_clean_ecg_small_handmade_dataframe PASSED                                        [ 43%]
tests/test_cardioscope.py::test_group_comparison_rounding PASSED                                                 [ 45%]
tests/test_cardioscope.py::test_signal_validation_edge_and_error PASSED                                          [ 47%]
tests/test_cardioscope.py::test_filter_polymorphism_across_subclasses PASSED                                     [ 50%]
tests/test_cardioscope.py::test_filter_pipeline_polymorphism_and_type_error PASSED                               [ 52%]
tests/test_cardioscope.py::test_build_patients_cohort_report_and_cli PASSED                                      [ 54%]
tests/test_cli.py::test_f1_build_patients PASSED                                                                 [ 56%]
tests/test_cli.py::test_f2_cohort_report_vs_ground_truth PASSED                                                  [ 58%]
tests/test_cli.py::test_f3_run_cli_scripted_and_errors PASSED                                                    [ 60%]
tests/test_data_pipeline.py::test_d1_load_ecg PASSED                                                             [ 62%]
tests/test_data_pipeline.py::test_d2_clean_ecg_small_dataframe PASSED                                            [ 64%]
tests/test_data_pipeline.py::test_d3_clean_ecg_full_dataset PASSED                                               [ 66%]
tests/test_data_pipeline.py::test_d4_patient_signals PASSED                                                      [ 68%]
tests/test_data_pipeline.py::test_d5_beat_table_vs_ground_truth PASSED                                           [ 70%]
tests/test_models.py::test_e1_signal_basics_properties_and_repr PASSED                                           [ 72%]
tests/test_models.py::test_e2_validation_and_abstract_filter PASSED                                              [ 75%]
tests/test_models.py::test_e3_segment_preserves_class_and_metadata PASSED                                        [ 77%]
tests/test_models.py::test_e4_filter_polymorphism_and_immutability PASSED                                        [ 79%]
tests/test_models.py::test_e5_filter_pipeline_composite_and_polymorphism PASSED                                  [ 81%]
tests/test_models.py::test_e6_ecg_signal_hr_peaks_and_hrv PASSED                                                 [ 83%]
tests/test_models.py::test_e7_patient_attach_and_report PASSED                                                   [ 85%]
tests/test_numerics.py::test_c1_moving_average_filter PASSED                                                     [ 87%]
tests/test_numerics.py::test_c2_remove_baseline PASSED                                                           [ 89%]
tests/test_numerics.py::test_c3_notch_fft PASSED                                                                 [ 91%]
tests/test_numerics.py::test_c4_dominant_frequency PASSED                                                        [ 93%]
tests/test_numerics.py::test_c5_detect_r_peaks PASSED                                                            [ 95%]
tests/test_numerics.py::test_c6_hrv_metrics_values PASSED                                                        [ 97%]
tests/test_numerics.py::test_c7_hrv_metrics_too_few_intervals PASSED                                             [100%]

================================================= 48 passed in 1.48s ==================================================



\---



\## Running the Interactive CLI \& Cohort Report (Part F)



```python

import pandas as pd



from cardioscope.cli import build\_patients, cohort\_report, run\_cli

from cardioscope.data\_pipeline import clean\_ecg, load\_ecg

from cardioscope.models import BaselineRemovalFilter, FilterPipeline, NotchFilter



FS = 250

pipeline = FilterPipeline().add(BaselineRemovalFilter()).add(NotchFilter())

patients\_df = pd.read\_csv("data/patients.csv")

clean\_df = clean\_ecg(load\_ecg("data/ecg\_recordings.csv"))



patients = build\_patients(clean\_df, patients\_df, FS)

print(cohort\_report(patients, pipeline))

run\_cli(patients, pipeline)

```



\---



\## Team Members \& Contributions



| Member | Primary Modules \& Tests |

| :--- | :--- |

| `Aaliyah Gabrielle Salazar` | `basics.py`, `tests/test\_basics.py` |

| `Samantha Conejo Portugal` | `numerics.py`, `tests/test\_numerics.py` |

| `Samantha Conejo Portugal` | `data\_pipeline.py`, `tests/test\_data\_pipeline.py` |

| `Avery Helms` | `models.py`, `tests/test\_models.py` |

| `Avery Helms` | `cli.py`, `tests/test\_cli.py`, `tests/test\_cardioscope.py` |

