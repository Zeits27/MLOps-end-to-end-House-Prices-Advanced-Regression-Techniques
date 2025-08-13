# House Price Prediction — MLOps Assignment

End-to-end pipeline with **modular code**, **MLflow tracking**, **structured logging**, and **FastAPI** serving.
Datasets and artifacts `artifacts/`.

## Structure

```
house_price_prediction/
├── artifacts/
│   ├── train.csv
│   ├── test.csv
│   ├── model.pkl
│   └── feature_columns.json
├── src/
│   ├── data/
│   │   ├── data_loader.py
│   │   └── data_preprocessor.py
│   ├── models/
│   │   ├── model.py
│   │   └── trainer.py
│   └── utils/
│       ├── logger.py
│       └── config.py
├── config/
│   └── config.yaml
├── main.py
├── app.py
├── requirements.txt
├── run_mlflow.sh / run_mlflow.bat
└── notebooks/ tests/
```

## Quickstart

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Train + log to MLflow

```bash
python main.py
```

### 3) Launch MLflow UI

```bash
mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --default-artifact-root ./mlruns \
  --host 0.0.0.0 --port 5001
```

Then open: http://127.0.0.1:5001

### 4) Serve the model via FastAPI

```bash
uvicorn app:app --reload
```

Swagger docs: http://127.0.0.1:8000/docs
