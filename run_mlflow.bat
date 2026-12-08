@echo off
REM Open the MLflow UI on the runs that `python main.py` logged to mlflow.db
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001
