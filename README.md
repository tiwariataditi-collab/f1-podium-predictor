# F1 Podium Predictor

An end-to-end machine learning project that predicts whether a Formula 1 driver will finish in the top three using **pre-race information only**.

**Live app:** [Open the F1 Podium Predictor](https://tiwariataditi-collab-f1-podium-predicto-appstreamlit-app-gxpcob.streamlit.app/)
**Data through:** 8 December 2024  
**Production model:** Random Forest  
**Validation:** Expanding-window backtest and a 2022-2024 hold-out

---

## Table of Contents

- [Overview](#overview)
- [Live demo](#live-demo)
- [Streamlit app](#streamlit-app)
- [Results](#results)
- [Methodology](#methodology)
- [Project structure](#project-structure)
- [Local setup](#local-setup)
- [Run the app](#run-the-app)
- [Generate the model](#generate-the-model)
- [Tests and lint](#tests-and-lint)
- [Docker](#docker)
- [Deploy with Streamlit Cloud](#deploy-with-streamlit-cloud)
- [Refresh the data](#refresh-the-data)
- [Limitations](#limitations)

---

## Overview

This project converts Formula 1 historical Kaggle CSV data into a modern ML and Streamlit application. It:

- predicts podium probability for each driver;
- ranks drivers within one race;
- compares the model against grid, qualifying, and constructor baselines;
- provides leakage-safe historical, driver, constructor, and circuit views;
- does not use weather, tyres, safety cars, live race results, or race-outcome features.

The output is a probability ranking, not a guarantee or betting recommendation.

## Live demo

After deployment:

```text
https://YOUR-APP-NAME.streamlit.app
```

Replace `YOUR-APP-NAME` with the URL created by Streamlit Community Cloud.

## Streamlit app

| Page | Purpose |
|---|---|
| Race Predictor | Replay a historical race or build a what-if race |
| Driver Explorer | Explore a driver's career and season-level form |
| Constructor Explorer | Compare team season points and podium history |
| Circuit Explorer | View circuit locations and grid-to-podium trends |
| Model Lab | Inspect candidate models, backtest results, and metrics |
| About and Methodology | Understand the target, leakage safeguards, and limitations |

## Results

Numbers in this section come from `reports/metrics.json` and `reports/model_comparison.csv`.

### 2022-2024 hold-out

| Metric | Hold-out model | Grid baseline |
|---|---:|---:|
| ROC-AUC | 0.9384 | - |
| Average Precision | 0.7035 | - |
| Top-3 hits (of 3) | 1.97 | 1.96 |
| Winner accuracy | 51.47% | 51.47% |

ROC-AUC and Average Precision measure how strongly the model ranks podium drivers above non-podium drivers. They are not win probabilities or race-win accuracy.

### Walk-forward model comparison

| Model | Mean walk-forward AP | Winner accuracy | Top-3 hits |
|---|---:|---:|---:|
| Random Forest | 0.7463 | 47.54% | 2.12 |
| Gradient Boosting | 0.7314 | 48.36% | 2.10 |
| XGBoost | 0.7215 | 53.28% | 2.11 |
| Logistic Regression | 0.7173 | 55.74% | 2.07 |

Random Forest was selected from season-aware validation. Race-level improvement over the grid baseline is modest, as expected for F1 because starting position is highly informative.

## Methodology

```mermaid
flowchart LR
    A[Raw Kaggle CSVs] --> B[Schema and Null Validation]
    B --> C[Shared-Drive Cleaning]
    C --> D[Leakage-Safe Feature Engineering]
    D --> E[Season Walk-Forward Selection]
    E --> F[2022-2024 Hold-Out Evaluation]
    F --> G[Production Refit Through 2024]
    G --> H[Streamlit Application]
```

### Target

```text
is_podium = 1 if positionOrder <= 3 else 0
```

### Leakage safeguards

- Features use races strictly before the current race.
- Constructor history is aggregated per `(constructorId, raceId)` before it is shifted.
- Shared-drive records are collapsed to one unique `(raceId, driverId)` row.
- Nationality fields are not used in the final feature set.
- There is no random or shuffled K-fold split.
- Model selection uses expanding seasonal windows.
- The 2022-2024 hold-out is evaluated once after selection.

### Main feature groups

- Race context: year, round, season progress, circuit country
- Starting position: grid, qualifying position, grid penalty, pit-lane flag
- Driver form: career starts, podium/win rates, points, five-race form
- Constructor form: podium rate, average points, recent podium form
- Season standings: points before the race and relative ranks
- Team context: teammate grid rank

## Project structure

```text
app/
  streamlit_app.py
  pages/
  loaders.py
  theme.py
  ui.py

configs/
  config.yml

data/
  raw/
  processed/
  app/

models/
reports/
src/f1_podium_prediction/
  components/
  pipelines/
  predictor.py

tests/
notebooks/
Dockerfile
Makefile
pyproject.toml
requirements.txt
requirements-dev.txt
```

## Local setup

### Windows PowerShell

Python 3.14 is supported by the current Streamlit Cloud environment; Python 3.11 remains valid for local Docker or venv setup.

```powershell
cd "C:\Users\Harsh Tiwari\OneDrive\Desktop\Projects\f1-podium-production"

py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

### Linux or macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

## Run the app

With the virtual environment active:

```powershell
python -m streamlit run app/streamlit_app.py
```

Open:

```text
http://localhost:8501
```

Stop the server with `Ctrl+C`.

## Generate the model

```powershell
python -m src.f1_podium_prediction.pipelines.train --config configs/config.yml
python -m src.f1_podium_prediction.pipelines.evaluate --config configs/config.yml
python -m src.f1_podium_prediction.pipelines.backtest --config configs/config.yml
python -m src.f1_podium_prediction.pipelines.build_app_artifacts --config configs/config.yml
```

## Tests and lint

```powershell
python -m pytest -q
python -m ruff check .
```

Current expected result:

```text
10 passed
All checks passed
```

## Docker

Start Docker Desktop, then:

```powershell
docker build -t f1-podium .
docker run --rm -p 8501:8501 f1-podium
```

Open `http://localhost:8501`.

## Deploy with Streamlit Cloud

1. Commit and push the repository to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/).
3. Sign in with GitHub.
4. Select **Create app**.
5. Choose repository `tiwariataditi-collab/f1-podium-predictor`.
6. Choose branch `main`.
7. Set main file to `app/streamlit_app.py`.
8. Select Python 3.11 if prompted.
9. Click **Deploy**.
10. Copy the generated URL into the [Live demo](#live-demo) section.

If deployment fails, open **Manage app → Logs** and inspect the final error.

## Refresh the data

Place these Kaggle CSVs in `data/raw/`:

- `races.csv`
- `results.csv`
- `drivers.csv`
- `constructors.csv`
- `qualifying.csv`
- `circuits.csv`

Then run the model, evaluation, backtest, and app-artifact pipelines listed above.

## Limitations

- Data coverage ends on 8 December 2024.
- The model has no live weather, tyre, penalty, safety-car, or strategy data.
- Older qualifying data is sparse.
- A small hold-out sample makes race-level metrics noisy.
- Probabilities are educational rankings, not guaranteed outcomes or betting advice.

## Data source

This project uses the Formula 1 World Championship Kaggle dataset. It does not call a live Formula 1 API.
