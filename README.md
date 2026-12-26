# FraudGuard

**Fraud detection for bank account applications, from raw data to a decision: approve, review or
decline.** A portfolio project that rebuilds an earlier notebook with an evaluation you can trust,
and publishes the corrected results, including the unflattering ones.

![Executive overview of the FraudGuard app, with the final results and their intervals](docs/screenshots/overview.png)

**Contents:** [Project overview](#project-overview) · [Key features](#key-features) ·
[Tech stack](#tech-stack) · [Project structure](#project-structure) ·
[Installation and setup](#installation-and-setup) · [How to run](#how-to-run) ·
[Configuration](#configuration) · [Results](#results) · [A correction](#a-correction) ·
[Important notes](#important-notes)

> **In a hurry?** With [uv](https://docs.astral.sh/uv/) installed, run `uv sync` in this folder and then
> [start the app](#how-to-run). You need no dataset, no trained model and no API key.

## Project overview

FraudGuard scores bank account applications for fraud and turns each score into one of three
actions. It covers the whole path: data validation, features, model selection, probability
calibration, a cost-based decision policy, and a Streamlit app that presents the results.

The models were trained and evaluated on the [BAF benchmark](docs/data_licence.md), a public set of
one million synthetic applications. **The dataset and the trained models are not in this
repository,** because the dataset's licence does not allow sharing adapted material. The app does
not need them:

- the **result pages** read the committed evaluation reports in [`reports/`](reports);
- the **interactive pages** train a small demo model, in memory, on made-up applications.

## Key features

The app has six pages. Each one is stamped with the source of its numbers.

| Page | What it shows | Source |
|---|---|---|
| Overview | Headline results with 95% intervals, and the known limits | Final test, months 6-7 |
| Screening | A queue of applications with recommended actions, and a form to score one yourself | Synthetic demo |
| Investigation | One application: its score, the recommended action and the strongest reasons | Synthetic demo |
| Performance | Detection curve, calibration and comparisons between models | Final test and month 5 |
| Simulator | How costs and review capacity change the decisions | Synthetic demo and final test |
| Monitoring | How the benchmark's months differ. A historical analysis, not live monitoring | Committed reports |

| Why was this application flagged? | What if the costs were different? |
|---|---|
| ![Investigation page: score, recommended action and the strongest reasons](docs/screenshots/investigation.png) | ![Business impact simulator with adjustable costs and review capacity](docs/screenshots/simulator.png) |

How the model was built:

1. **Split by time.** Months 0-4 train the models, month 5 selects one and sets the thresholds, and
   months 6-7 are locked until the end. The rules were [written down first](docs/methodology/evaluation_protocol.md).
2. **Compare fairly.** Ten model types were screened. The best were tuned with three ways of
   handling class imbalance, 123 completed trials in total.
3. **Choose by a rule fixed in advance.** The six finalists were statistically tied on month 5, so
   the rule picked the simplest pipeline among those still tied: XGBoost on all training data.
4. **Turn scores into decisions.** Platt calibration gives probabilities. A cost formula and the
   review capacity turn them into *approve*, *review* or *decline*, tested under 14 sets of
   assumptions.
5. **Freeze, then test once.** Models, calibrator, thresholds and code were hashed before months
   6-7 were opened. The [access log](reports/test_access_log.jsonl) shows a single opening, and
   nothing was changed because of the results.

The [walkthrough notebook](notebooks/fraudguard_walkthrough.ipynb) explains the project step by
step, with charts, and opens directly on GitHub.

## Tech stack

| Area | Tools |
|---|---|
| Language and packaging | Python 3.11, uv, Hatchling |
| Modelling | XGBoost, LightGBM, CatBoost, scikit-learn, imbalanced-learn, Optuna |
| Data | pandas, NumPy, PyArrow, Pandera (validation), Pydantic (configuration) |
| App | Streamlit, Altair |
| Pipeline and tracking | DVC, MLflow |
| Quality | pytest, Ruff, pre-commit, GitHub Actions |

## Project structure

```text
FraudGuard/
├── app/                      Streamlit app
│   ├── streamlit_app.py      Entry point
│   ├── demo.py               Made-up applications and the demo model
│   ├── design.py, shared.py  Look and shared helpers
│   ├── views/                One module per page
│   └── static/               Stylesheet, icons, logo, font
├── src/fraudguard/           Python package: data, features, models, evaluation, decision
├── configs/                  Data, feature, training and policy settings (YAML)
├── reports/                  Results of every stage, aggregates only; the app reads these
├── notebooks/                Walkthrough of the project and its results
├── docs/                     Model card, evaluation protocol, data dictionary, licence policy
├── tests/                    Test suite on synthetic data
├── scripts/                  Repository safety check, notebook baseline, legacy reproduction
├── 1_Data/                   Instructions for getting the dataset (the data is not included)
├── 2_Notebook/               The original research notebook, unchanged
├── envs/legacy/              Pinned environment that reproduces the original notebook
├── dvc.yaml, dvc.lock        Pipeline stages and the hashes of their inputs and outputs
└── pyproject.toml, uv.lock   Dependencies, with exact versions in the lockfile
```

## Installation and setup

**You need** Windows 10 or 11, Git and an internet connection. The project runs on **Python 3.11
only**.

### Option A: uv (recommended)

uv installs the exact versions in `uv.lock`. If Python 3.11 is missing, it downloads it.

1. Install uv once, then open a new PowerShell window:

   ```powershell
   winget install --id=astral-sh.uv -e
   ```

2. Get the project:

   ```powershell
   git clone https://github.com/MinShun1/FraudGuard.git
   cd FraudGuard
   ```

3. Create the environment (`.venv`) and install everything:

   ```powershell
   uv sync
   ```

### Option B: venv and pip

Use this if you prefer not to install uv. You need [Python 3.11](https://www.python.org/downloads/release/python-3119/).
pip follows the ranges in `pyproject.toml`, so some versions can be newer than those in `uv.lock`.

```powershell
git clone https://github.com/MinShun1/FraudGuard.git
cd FraudGuard
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

## How to run

Both options create the same `.venv` folder, so the command is the same. In the project folder:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

This calls the environment's own Python directly. You do not need to activate the environment, so
PowerShell's script policy cannot block you, and no other Python on your computer is used by mistake.
If you installed with uv, `uv run streamlit run app/streamlit_app.py` does the same.

Streamlit opens the app in your browser. If it does not, go to **<http://localhost:8501>**. The
first interactive page you open takes a few seconds longer, because the demo model is trained then.
Press `Ctrl+C` in PowerShell to stop the app.

| Problem | Solution |
|---|---|
| Port 8501 is busy | Add `--server.port 8502` to the command and open <http://localhost:8502> |
| A different app opens | Another Streamlit app is still running on the same port, and Streamlit does not always warn about it. Stop the other app with `Ctrl+C`, or use another port as above |
| Streamlit asks for an email address on first use | Press Enter to skip it |
| `No module named streamlit` or `No module named 'fraudguard'` | The project is not installed in `.venv`: run `uv sync`, or `.\.venv\Scripts\python.exe -m pip install -e .` |
| `Failed to fetch dynamically imported module` | The browser still holds the page of another Streamlit app that used the same address. Press `Ctrl+F5` |
| `requires a different Python` | Create the environment with Python 3.11 |

### Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

This needs Option A, which also installs the test tools. `uv run pytest` does the same.
The tests use synthetic data and never read the real dataset. Run them in a Git clone: some of them
check the repository's Git settings.

### Running the pipeline safely

The app and the tests do not need the pipeline. To rebuild the results you need the dataset
([how to get it](1_Data/README.md)) and several hours of computing time.

> **Do not run `dvc repro` without a stage name.** It can start hours of training on the real
> dataset. Read [Running the pipeline](docs/running_the_pipeline.md) first.

### Activating the environment (optional)

If you prefer to work in an activated environment, run `.\.venv\Scripts\Activate.ps1`. If PowerShell
says that running scripts is disabled, run `Set-ExecutionPolicy -Scope Process Bypass` first. It applies
only to that window. Then start the app with `python -m streamlit run app/streamlit_app.py`.

## Configuration

**No API key, password or environment variable is needed.**

| File | What it sets |
|---|---|
| [`.streamlit/config.toml`](.streamlit/config.toml) | Theme and server. The app accepts connections from this computer only |
| [`configs/data.yaml`](configs/data.yaml) | Dataset location, expected counts, split by month |
| [`configs/features.yaml`](configs/features.yaml) | Every column, its type, range and missing-value code |
| [`configs/training.yaml`](configs/training.yaml) | Model types, tuning budget, calibration |
| [`configs/policy.yaml`](configs/policy.yaml) | Cost assumptions, review capacity and scenarios |

All paths are relative to the project folder. `FRAUDGUARD_ROOT` is an optional environment variable
that tells the command-line tools where the project is, if you run them from another folder.

## Results

The final model was evaluated **once**, on 205,011 applications from the two latest months of the
benchmark, which were not used to train, tune or select it. Brackets show 95% bootstrap intervals.

| Metric | FraudGuard (XGBoost) | Original notebook's recipe* |
|---|---|---|
| Fraud Detection Rate (Recall) at a 5% false-positive rate | **54.6%** [52.6%, 56.5%] | 52.7% [50.9%, 54.4%] |
| PR-AUC (fraud rate: 1.40%) | **0.198** [0.184, 0.212] | 0.180 [0.168, 0.194] |
| ROC-AUC | **0.895** [0.889, 0.901] | 0.885 [0.878, 0.891] |

A Fraud Detection Rate of 54.6% means that the model found 1,570 of the 2,878 fraud cases in months
6-7, while it wrongly flagged 5% of legitimate applicants.

\* A historical baseline with known selection leakage: its settings were chosen with data from
months 5-7, so this is not an equal comparison.

- **The gain over the notebook's recipe is small:** 1.8 percentage points [0.7, 3.1]. The larger
  change is that the numbers can now be trusted.
- **The probabilities are well calibrated:** 1.38% predicted on average, 1.40% observed.
- **With simulated costs, the decision policy is 46% cheaper than approving everything,** but only
  4% cheaper than simply reviewing the 5% of applications with the highest scores.

Full report: [final evaluation](reports/final/final_evaluation.md). One-page summary:
[model card](docs/model_card.md).

## A correction

The README of the original project claimed a ROC-AUC of 0.97 and a fraud recall of 0.96. **Both claims
were wrong as estimates of performance on new data.** An [audit](docs/audit/phase0_repository_audit.md)
found that:

- every fraud case in the notebook's test set had also been used for training or validation;
- the decision threshold was tuned on the test set;
- no output in the notebook showed a ROC-AUC of 0.97.

The high recall also hid its price. In the final evaluation, the notebook's threshold of 0.073 finds
94% of fraud, but it flags 46% of all applications to do so. The original notebook is
[kept unchanged](2_Notebook/README.md), and its headline numbers
[reproduce exactly](reports/legacy/reproduction_report.md). Reproducible is not the same as valid.

## Important notes

### Known limits

- **Age gap.** Legitimate applicants aged 50 or over were flagged 3.3 times as often as younger
  ones (12.0% against 3.6%). The project measures this gap; it does not correct it.
- **Review capacity was exceeded.** The policy sent 5.9% of applications to review, above the 5%
  it was set for, because the fraud rate rose after the thresholds were fixed.
- **Benchmark, not a bank.** BAF is synthetic data generated from real applications. Nothing here
  is evidence about real-world performance, and the model must not be used for real decisions.

### Not included in this repository

| What | Why | How to get it |
|---|---|---|
| Dataset, `1_Data/raw/Base.csv` (213 MB) | Large, and Kaggle is the original source | [Download steps](1_Data/README.md) |
| Processed data, trained models, MLflow runs (`1_Data/processed/`, `artifacts/`) | The licence does not allow sharing adapted material | Rebuilt by the [pipeline](docs/running_the_pipeline.md) |

### Data and licence

- **Dataset:** BAF Base from the Bank Account Fraud suite (NeurIPS 2022): one million synthetic bank
  account applications over eight months, about 1.1% of them fraud. The project follows the stricter
  of its two published licences, CC BY-NC-ND 4.0: [licence and sharing policy](docs/data_licence.md).
- **Code and documentation:** [MIT licence](LICENSE). It does not cover the dataset or excerpts
  of it.
- **Font:** Barlow Condensed, copyright 2017 The Barlow Project Authors, is stored in the app under
  the [SIL Open Font License 1.1](app/static/fonts/OFL.txt). The logo and icons were made for this
  project.

> Jesus, S., Pombal, J., Alves, D., Cruz, A. F., Saleiro, P., Ribeiro, R. P., Gama, J., and
> Bizarro, P. (2022). *Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML
> Evaluation.* NeurIPS 2022 Datasets and Benchmarks Track. https://arxiv.org/abs/2211.13358
