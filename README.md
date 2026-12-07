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



```text

\# Paste your passing `pytest -v` terminal output here before committing

```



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

