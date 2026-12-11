# CardioScope — ECG Signal Processing \& Heart-Rate Analytics

**Course:** EE 3326 (Fall 2026) — Final Group Project  
**Group:** Group 1

CardioScope is a modular Python package and interactive notebook workflow for loading and cleaning multi-patient ECG recordings, detecting R-peaks, computing heart-rate variability (HRV) metrics, applying polymorphic signal-processing filters, and generating clinical-style patient and cohort reports.

\---

## Project Structure

```text
EE3326\\\_F26\\\_Final\\\_Project\\\_3\\\_CardioScope\\\_Group\\\_1-/
├── data/                         # Generated synthetic CSV datasets (patients.csv, ecg\\\_recordings.csv, ground\\\_truth.csv)
├── notebooks/                    # Course project notebook with inline checks and demos
├── src/
│   └── cardioscope/
│       ├── \\\_\\\_init\\\_\\\_.py            # Package initialization and public exports
│       ├── basics.py              # Parts A \\\& B: R-R conversions, max HR, target zones, rhythm classification, peak/beat helpers
│       ├── numerics.py             # Part C: Moving-average filter, baseline removal, FFT notch filter, R-peak \\\& HRV metrics
│       ├── data\\\_pipeline.py        # Part D: Pandas loading, cleaning, per-patient signals, beat tables, and summaries
│       ├── models.py               # Part E: Signal, ECGSignal, abstract Filter hierarchy, FilterPipeline, and Patient
│       └── cli.py                  # Part F: Patient cohort builder, cohort report DataFrame, and menu-driven CLI
├── tests/
│   ├── test\\\_basics.py              # Unit tests for Parts A \\\& B
│   ├── test\\\_numerics.py             # Unit tests for Part C
│   ├── test\\\_data\\\_pipeline.py        # Unit tests for Part D (including small hand-made DataFrame tests)
│   ├── test\\\_models.py               # Unit tests for Part E (including OOP filter polymorphism)
│   ├── test\\\_cli.py                  # Unit tests for Part F
│   └── test\\\_cardioscope.py          # Consolidated 15-test suite across Parts A–F
├── pyproject.toml                  # Editable package configuration (`src/` layout)
├── .gitignore
└── README.md
```

\---

## Setup \& Installation

1. **Activate the course environment:**

```bash
   conda activate EE3326\\\_F26
   ```

2. **Install `cardioscope` in editable mode from the repository root:**

```bash
   pip install -e .
   ```

3. **Generate the dataset CSVs:**

   Run the dataset-generation cell in the project notebook so `data/patients.csv`, `data/ecg\\\_recordings.csv`, and `data/ground\\\_truth.csv` are created in the `data/` directory at the project root.

\---

## Running the Test Suite (Part T)

Run `pytest` from the repository root:

```bash
pytest -v
```

### Latest `pytest -v` Output

```text
================================================= test session starts =================================================
platform win32 -- Python 3.12.13, pytest-9.2.0, pluggy-1.7.0 -- C:\\\\Users\\\\avehe\\\\anaconda3\\\\envs\\\\EE3326\\\_F26\\\\python.exe
cachedir: .pytest\\\_cache
rootdir: C:\\\\Users\\\\avehe\\\\Desktop\\\\School\\\\TXST\\\\2026\\\_Fall\\\\EE3326\\\_F26\\\\EE3326\\\_F26\\\_Final\\\_Project\\\_3\\\_CardioScope\\\_Group\\\_1-
configfile: pyproject.toml
plugins: anyio-4.12.1
collected 48 items

tests/test\\\_basics.py::test\\\_bpm\\\_from\\\_rr\\\_normal\\\_and\\\_edge PASSED                                                    \\\[  2%]
tests/test\\\_basics.py::test\\\_bpm\\\_from\\\_rr\\\_invalid PASSED                                                            \\\[  4%]
tests/test\\\_basics.py::test\\\_samples\\\_to\\\_seconds\\\_normal\\\_and\\\_edge PASSED                                             \\\[  6%]
tests/test\\\_basics.py::test\\\_samples\\\_to\\\_seconds\\\_invalid PASSED                                                     \\\[  8%]
tests/test\\\_basics.py::test\\\_max\\\_heart\\\_rate\\\_formulas PASSED                                                        \\\[ 10%]
tests/test\\\_basics.py::test\\\_max\\\_heart\\\_rate\\\_invalid PASSED                                                         \\\[ 12%]
tests/test\\\_basics.py::test\\\_target\\\_zone\\\_normal\\\_and\\\_invalid PASSED                                                 \\\[ 14%]
tests/test\\\_basics.py::test\\\_classify\\\_heart\\\_rate\\\_boundaries\\\_and\\\_invalid PASSED                                     \\\[ 16%]
tests/test\\\_basics.py::test\\\_find\\\_peaks\\\_simple\\\_cases PASSED                                                        \\\[ 18%]
tests/test\\\_basics.py::test\\\_count\\\_irregular\\\_beats\\\_cases PASSED                                                    \\\[ 20%]
tests/test\\\_basics.py::test\\\_summarize\\\_rhythm\\\_cases PASSED                                                         \\\[ 22%]
tests/test\\\_cardioscope.py::test\\\_bpm\\\_from\\\_rr\\\_normal\\\_case PASSED                                                   \\\[ 25%]
tests/test\\\_cardioscope.py::test\\\_bpm\\\_from\\\_rr\\\_rejects\\\_bad\\\_input PASSED                                             \\\[ 27%]
tests/test\\\_cardioscope.py::test\\\_max\\\_heart\\\_rate\\\_and\\\_target\\\_zone PASSED                                            \\\[ 29%]
tests/test\\\_cardioscope.py::test\\\_classify\\\_heart\\\_rate\\\_boundaries\\\_and\\\_error PASSED                                  \\\[ 31%]
tests/test\\\_cardioscope.py::test\\\_find\\\_peaks\\\_simple\\\_edge\\\_and\\\_refractory PASSED                                     \\\[ 33%]
tests/test\\\_cardioscope.py::test\\\_count\\\_irregular\\\_beats\\\_and\\\_summarize\\\_rhythm PASSED                                \\\[ 35%]
tests/test\\\_cardioscope.py::test\\\_moving\\\_average\\\_filter\\\_normal\\\_and\\\_error PASSED                                    \\\[ 37%]
tests/test\\\_cardioscope.py::test\\\_notch\\\_fft\\\_and\\\_dominant\\\_frequency PASSED                                          \\\[ 39%]
tests/test\\\_cardioscope.py::test\\\_detect\\\_r\\\_peaks\\\_and\\\_hrv\\\_metrics PASSED                                            \\\[ 41%]
tests/test\\\_cardioscope.py::test\\\_clean\\\_ecg\\\_small\\\_handmade\\\_dataframe PASSED                                        \\\[ 43%]
tests/test\\\_cardioscope.py::test\\\_group\\\_comparison\\\_rounding PASSED                                                 \\\[ 45%]
tests/test\\\_cardioscope.py::test\\\_signal\\\_validation\\\_edge\\\_and\\\_error PASSED                                          \\\[ 47%]
tests/test\\\_cardioscope.py::test\\\_filter\\\_polymorphism\\\_across\\\_subclasses PASSED                                     \\\[ 50%]
tests/test\\\_cardioscope.py::test\\\_filter\\\_pipeline\\\_polymorphism\\\_and\\\_type\\\_error PASSED                               \\\[ 52%]
tests/test\\\_cardioscope.py::test\\\_build\\\_patients\\\_cohort\\\_report\\\_and\\\_cli PASSED                                      \\\[ 54%]
tests/test\\\_cli.py::test\\\_f1\\\_build\\\_patients PASSED                                                                 \\\[ 56%]
tests/test\\\_cli.py::test\\\_f2\\\_cohort\\\_report\\\_vs\\\_ground\\\_truth PASSED                                                  \\\[ 58%]
tests/test\\\_cli.py::test\\\_f3\\\_run\\\_cli\\\_scripted\\\_and\\\_errors PASSED                                                    \\\[ 60%]
tests/test\\\_data\\\_pipeline.py::test\\\_d1\\\_load\\\_ecg PASSED                                                             \\\[ 62%]
tests/test\\\_data\\\_pipeline.py::test\\\_d2\\\_clean\\\_ecg\\\_small\\\_dataframe PASSED                                            \\\[ 64%]
tests/test\\\_data\\\_pipeline.py::test\\\_d3\\\_clean\\\_ecg\\\_full\\\_dataset PASSED                                               \\\[ 66%]
tests/test\\\_data\\\_pipeline.py::test\\\_d4\\\_patient\\\_signals PASSED                                                      \\\[ 68%]
tests/test\\\_data\\\_pipeline.py::test\\\_d5\\\_beat\\\_table\\\_vs\\\_ground\\\_truth PASSED                                           \\\[ 70%]
tests/test\\\_models.py::test\\\_e1\\\_signal\\\_basics\\\_properties\\\_and\\\_repr PASSED                                           \\\[ 72%]
tests/test\\\_models.py::test\\\_e2\\\_validation\\\_and\\\_abstract\\\_filter PASSED                                              \\\[ 75%]
tests/test\\\_models.py::test\\\_e3\\\_segment\\\_preserves\\\_class\\\_and\\\_metadata PASSED                                        \\\[ 77%]
tests/test\\\_models.py::test\\\_e4\\\_filter\\\_polymorphism\\\_and\\\_immutability PASSED                                        \\\[ 79%]
tests/test\\\_models.py::test\\\_e5\\\_filter\\\_pipeline\\\_composite\\\_and\\\_polymorphism PASSED                                  \\\[ 81%]
tests/test\\\_models.py::test\\\_e6\\\_ecg\\\_signal\\\_hr\\\_peaks\\\_and\\\_hrv PASSED                                                 \\\[ 83%]
tests/test\\\_models.py::test\\\_e7\\\_patient\\\_attach\\\_and\\\_report PASSED                                                   \\\[ 85%]
tests/test\\\_numerics.py::test\\\_c1\\\_moving\\\_average\\\_filter PASSED                                                     \\\[ 87%]
tests/test\\\_numerics.py::test\\\_c2\\\_remove\\\_baseline PASSED                                                           \\\[ 89%]
tests/test\\\_numerics.py::test\\\_c3\\\_notch\\\_fft PASSED                                                                 \\\[ 91%]
tests/test\\\_numerics.py::test\\\_c4\\\_dominant\\\_frequency PASSED                                                        \\\[ 93%]
tests/test\\\_numerics.py::test\\\_c5\\\_detect\\\_r\\\_peaks PASSED                                                            \\\[ 95%]
tests/test\\\_numerics.py::test\\\_c6\\\_hrv\\\_metrics\\\_values PASSED                                                        \\\[ 97%]
tests/test\\\_numerics.py::test\\\_c7\\\_hrv\\\_metrics\\\_too\\\_few\\\_intervals PASSED                                             \\\[100%]

================================================= 48 passed in 1.48s ==================================================
```

\---

## Running the Interactive CLI \& Cohort Report (Part F)

```python
import pandas as pd

from cardioscope.cli import build\\\_patients, cohort\\\_report, run\\\_cli
from cardioscope.data\\\_pipeline import clean\\\_ecg, load\\\_ecg
from cardioscope.models import BaselineRemovalFilter, FilterPipeline, NotchFilter

FS = 250
pipeline = FilterPipeline().add(BaselineRemovalFilter()).add(NotchFilter())
patients\\\_df = pd.read\\\_csv("data/patients.csv")
clean\\\_df = clean\\\_ecg(load\\\_ecg("data/ecg\\\_recordings.csv"))

patients = build\\\_patients(clean\\\_df, patients\\\_df, FS)
print(cohort\\\_report(patients, pipeline))
run\\\_cli(patients, pipeline)
```

\---

## Team Members \& Contributions

|Member|Primary Modules \& Tests|
|-|-|
|`Aaliyah Gabrielle Salazar`|`basics.py`, `tests/test\\\_basics.py`|
|`Samantha Conejo Portugal`|`numerics.py`, `tests/test\\\_numerics.py`|
|`Samantha Conejo Portugal`|`data\\\_pipeline.py`, `tests/test\\\_data\\\_pipeline.py`|
|`Avery Helms`|`models.py`, `tests/test\\\_models.py`|
|`Avery Helms`|`cli.py`, `tests/test\\\_cli.py`, `tests/test\\\_cardioscope.py`|
|`Enrique Berlanga`|`plot_ecg_dashboard.py`|
|`Gisselle J Castillo`|`commenting and documentation`|
