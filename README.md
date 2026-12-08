# House Price Prediction — End-to-End ML Pipeline

![CI](https://github.com/Zeits27/MLOps-end-to-end-House-Prices-Advanced-Regression-Techniques/actions/workflows/ci.yml/badge.svg)

Predicts house sale prices in Ames, Iowa ([Kaggle: House Prices – Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)), from exploring the data through to a tested, containerised prediction API.

**Pipeline:** EDA → feature engineering → 4-model comparison with 5-fold cross-validation → MLflow experiment tracking → error analysis → FastAPI service → pytest + GitHub Actions + Docker.

## Results

All models are scored on a **holdout set of 292 houses** that none of them saw during training or model selection.

| Model | CV RMSE (log) | Holdout RMSE | Holdout MAE | Holdout R² | Holdout MAPE |
|---|---|---|---|---|---|
| Original version (Random Forest, NaN → 0, raw target) | 0.149 | $29,028 | $17,483 | 0.890 | 10.7% |
| Random Forest | 0.129 | $28,315 | $16,155 | 0.896 | 9.7% |
| XGBoost | 0.114 | $23,680 | $14,777 | 0.927 | 8.6% |
| Ridge regression | 0.113 | $22,393 | $14,960 | 0.935 | 9.2% |
| **Ridge + XGBoost ensemble (selected)** | **0.109** | **$21,285** | **$13,936** | **0.941** | **8.5%** |

Compared with the original version, the selected model cuts **RMSE by 27%** and **MAE by 20%**. The model is chosen by cross-validation, never by the holdout, so the holdout numbers are an honest estimate.

![Holdout errors](reports/figures/holdout_errors.png)

## Key findings from the EDA

Full analysis: [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)

1. **Quality is the strongest driver of price** (r = 0.79). Median price rises from $200k at quality 7 to $432k at quality 10.
2. **Location makes a 3.6× difference.** The median in NridgHt ($315k) is 3.6× the median in MeadowV ($88k).
3. **Total floor area beats any single area column.** An engineered `TotalSF` (basement + 1st + 2nd floor) correlates at r = 0.78 with price, against 0.71 for living area alone.
4. **"Missing" often means "none".** 99.5% of houses have no `PoolQC` because they have no pool, so missing categories become their own `"Missing"` value instead of being thrown away.
5. **Two partial sales were extreme outliers.** Two of the largest houses sold for under $185k. They are removed from training rows only, which improved holdout error for every model.

![Price by neighborhood](reports/figures/neighborhoods.png)

### Where the model is still wrong

| Price band (holdout) | Price range | MAE | Avg % error |
|---|---|---|---|
| Cheapest 25% | $35k – $127k | $9.6k | 12.1% |
| Q2 | $128k – $154k | $10.3k | 7.4% |
| Q3 | $154k – $209k | $11.9k | 6.7% |
| Most expensive 25% | $210k – $755k | $23.9k | 7.8% |

In dollars, the most expensive houses have the largest errors. As a percentage, the **cheapest houses are hardest**: several are in low-price neighbourhoods such as IDOTRR, and the model tends to overprice them.

## What changed from the original version

| Area | Before | After |
|---|---|---|
| Preprocessing | Done outside the model; numeric NaN → 0 | A scikit-learn `Pipeline` saved inside the model: median imputation, "Missing" category, one-hot encoding that ignores unseen values |
| Target | Raw price | `log1p(price)` via `TransformedTargetRegressor` |
| Features | Raw columns only | + `TotalSF`, `TotalBathrooms`, `HouseAge`, `YearsSinceRemodel`, `TotalPorchSF` |
| Models | One Random Forest | Ridge, Random Forest, XGBoost, ensemble, with 5-fold CV |
| Evaluation | One RMSE number | CV + holdout, 5 metrics, error by price band, worst predictions |
| API | Needed one-hot column names; silently returned wrong prices | Accepts raw features (`"Neighborhood": "NAmes"`), rejects unknown or invalid fields with HTTP 422 |
| MLflow | Crashed if no server was running | Logs to a local SQLite file by default; every model is a run |
| Tests | `assert True` | 15 tests: preprocessing, training, API |
| Delivery | None | Dockerfile + GitHub Actions (tests, training, Docker build, live API check) |

## Project structure

```
├── artifacts/                # train.csv, test.csv (+ model.pkl after training)
├── config/config.yaml        # data paths, model settings, MLflow settings
├── notebooks/01_eda.ipynb    # exploratory analysis + error analysis
├── reports/                  # model comparison, error analysis, figures, Kaggle submission
├── src/
│   ├── data/
│   │   ├── data_loader.py
│   │   └── data_preprocessor.py   # feature engineering + preprocessing pipeline
│   ├── models/
│   │   ├── model.py               # model definitions
│   │   └── trainer.py             # CV, holdout evaluation, MLflow, error analysis
│   └── utils/
├── tests/                    # pytest suite
├── main.py                   # training entry point
├── app.py                    # FastAPI service
├── Dockerfile
└── .github/workflows/ci.yml
```

## Quickstart

### 1) Install

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

### 2) Train and compare models

```bash
python main.py              # logs every model to MLflow (mlflow.db)
python main.py --no-mlflow  # without tracking
```

This writes `artifacts/model.pkl`, the comparison and error reports in `reports/`, and `reports/submission.csv` for Kaggle.

### 3) View experiments in MLflow

```bash
./run_mlflow.sh             # Windows: run_mlflow.bat
```

Then open http://127.0.0.1:5001.

### 4) Serve the model

```bash
uvicorn app:app --reload
```

Interactive docs: http://127.0.0.1:8000/docs

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"Neighborhood": "CollgCr", "OverallQual": 7, "GrLivArea": 1710, "YearBuilt": 2003, "YrSold": 2008}}'
```

```json
{"predicted_price": 183051.43, "features_provided": 5, "features_filled_by_model": 74}
```

Use the column names from the Kaggle data. Any feature you leave out is filled the same way as in training (median or "Missing"). Sending more features gives more accurate predictions. Other endpoints: `GET /health`, `GET /model-info`, `POST /predict/batch`.

### 5) Run the tests

```bash
pytest -v
```

### 6) Run with Docker

```bash
docker build -t house-price-api .
docker run -p 8000:8000 house-price-api
```

## Next steps

- Model sale-condition effects more explicitly (abnormal and partial sales cause many of the largest errors)
- Hyperparameter search tracked in MLflow
- Target encoding for `Neighborhood`
