from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import json
from src.utils.logger import get_logger

logger = get_logger(__name__)

app = FastAPI(title="House Price Prediction API")

# Load model and feature columns
model = joblib.load("artifacts/model.pkl")
with open("artifacts/feature_columns.json", "r") as f:
    FEATURE_COLUMNS = json.load(f)

class HouseFeatures(BaseModel):
    features: dict

@app.post("/predict")
def predict(data: HouseFeatures):
    try:
        # Build dataframe with known feature columns
        row = {col: 0 for col in FEATURE_COLUMNS}  # default 0
        for k, v in data.features.items():
            # Match exact one-hot columns if provided
            if k in row:
                row[k] = v
            else:
                # For raw categorical/numeric cols, try to match pattern
                # If the column exists as-is, set it; otherwise ignore
                if k in row:
                    row[k] = v
        df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
        pred = model.predict(df)[0]
        return {"prediction": float(pred)}
    except Exception as e:
        logger.exception("Prediction error")
        return {"error": str(e)}
