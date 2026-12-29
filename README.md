# F1 Podium Predictor

This project predicts whether an F1 driver will finish in the top three using only pre-race information. It uses Formula 1 Kaggle CSV data and a leakage-aware, time-ordered training pipeline.

## Results

The 2022–2024 hold-out was evaluated once after walk-forward model selection:

| Metric | Hold-out | Grid baseline |
|---|---:|---:|
| ROC-AUC | 0.9384 | – |
| Average Precision | 0.7035 | – |
| Top-3 hits (of 3) | 1.97 | 1.96 |
| Winner accuracy | 51.47% | 51.47% |

The selected production model was `random_forest`.

| Model | Walk-forward AP | Winner accuracy | Top-3 hits |
|---|---:|---:|---:|
| Random Forest | 0.7463 | 47.54% | 2.12 |
| Gradient Boosting | 0.7314 | 48.36% | 2.10 |
| XGBoost | 0.7215 | 53.28% | 2.11 |
| Logistic Regression | 0.7173 | 55.74% | 2.07 |

## Method

The pipeline cleans shared-driver records and computes history only from earlier races. Constructor history is aggregated per `(constructorId, raceId)` before cumulative sums, preventing teammate same-race leakage. Validation uses expanding windows by season. Race-level lift is modest: top-three hits and winner accuracy match the grid baseline on this hold-out, so the model is presented as an exploratory ranking tool rather than a reliable winner oracle.

## Phase 1 quick start (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m src.f1_podium_prediction.pipelines.train --config configs/config.yml
```

Equivalent Linux/macOS commands:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m src.f1_podium_prediction.pipelines.train --config configs/config.yml
```

## Validation

```powershell
python -m pytest -q
python -m ruff check .
streamlit run app/streamlit_app.py
```