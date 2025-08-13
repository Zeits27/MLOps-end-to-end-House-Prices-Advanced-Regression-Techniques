import mlflow
import mlflow.sklearn
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
from src.utils.logger import get_logger
from src.models.model import get_model
import numpy as np


mlflow.set_tracking_uri("http://127.0.0.1:5001")
logger = get_logger(__name__)

def train_and_evaluate(X_train, X_val, y_train, y_val, model_type, params):
    mlflow.set_experiment("house_price_experiment")
    with mlflow.start_run():
        model = get_model(model_type, params)
        logger.info("Training model...")
        model.fit(X_train, y_train)
        preds = model.predict(X_val)

        rmse = np.sqrt(mean_squared_error(y_val, preds))
        mae = mean_absolute_error(y_val, preds)
        r2 = r2_score(y_val, preds)

        logger.info(f"RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")

        # Log to MLflow
        if params: mlflow.log_params(params)
        mlflow.log_metric("rmse", float(rmse))
        mlflow.log_metric("mae", float(mae))
        mlflow.log_metric("r2", float(r2))

        # Persist artifacts
        joblib.dump(model, "artifacts/model.pkl")
        mlflow.sklearn.log_model(model, "model")
        logger.info("Model saved to artifacts/model.pkl and logged to MLflow")
    return model