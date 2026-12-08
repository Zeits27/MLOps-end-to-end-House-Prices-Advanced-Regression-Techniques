"""FastAPI service for the house price model.

Send raw house features, exactly as they appear in the Kaggle data:
    POST /predict  {"features": {"Neighborhood": "NAmes", "GrLivArea": 1500, "OverallQual": 6}}

Any feature you leave out is treated as unknown and filled by the same
imputation used in training (median for numbers, "Missing" for categories).
"""
import json
import os
from contextlib import asynccontextmanager
from typing import Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_PATH = os.environ.get("MODEL_PATH", "artifacts/model.pkl")
MODEL_INFO_PATH = os.environ.get("MODEL_INFO_PATH", "artifacts/model_info.json")

state: dict = {}

FeatureValue = Optional[Union[float, int, str]]

EXAMPLE_HOUSE = {
    "Neighborhood": "CollgCr",
    "OverallQual": 7,
    "GrLivArea": 1710,
    "TotalBsmtSF": 856,
    "1stFlrSF": 856,
    "2ndFlrSF": 854,
    "GarageCars": 2,
    "FullBath": 2,
    "HalfBath": 1,
    "YearBuilt": 2003,
    "YearRemodAdd": 2003,
    "YrSold": 2008,
    "KitchenQual": "Gd",
    "LotArea": 8450,
}


def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(MODEL_INFO_PATH):
        raise RuntimeError(
            f"Model files not found ({MODEL_PATH}, {MODEL_INFO_PATH}). Run `python main.py` first."
        )
    state["model"] = joblib.load(MODEL_PATH)
    with open(MODEL_INFO_PATH) as f:
        state["info"] = json.load(f)
    logger.info(f"Loaded model '{state['info']['model']}' from {MODEL_PATH}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield
    state.clear()


app = FastAPI(
    title="House Price Prediction API",
    description="Predicts Ames, Iowa house sale prices from raw house features.",
    version="2.0.0",
    lifespan=lifespan,
)


class HouseFeatures(BaseModel):
    features: Dict[str, FeatureValue] = Field(..., json_schema_extra={"example": EXAMPLE_HOUSE})


class BatchRequest(BaseModel):
    houses: List[Dict[str, FeatureValue]] = Field(..., min_length=1, max_length=1000)


class Prediction(BaseModel):
    predicted_price: float
    features_provided: int
    features_filled_by_model: int


def _to_frame(rows: List[Dict[str, FeatureValue]]) -> pd.DataFrame:
    info = state["info"]
    known = set(info["input_columns"])
    numeric = set(info["numeric_columns"])

    unknown = sorted({k for row in rows for k in row} - known)
    if unknown:
        raise HTTPException(
            status_code=422,
            detail={"error": "Unknown feature name(s)", "unknown": unknown,
                    "hint": "Use column names from the Kaggle data, e.g. 'GrLivArea', 'Neighborhood'."},
        )

    df = pd.DataFrame(rows).reindex(columns=info["input_columns"])
    bad = []
    for col in df.columns:
        if col in numeric:
            converted = pd.to_numeric(df[col], errors="coerce")
            if (converted.isna() & df[col].notna()).any():
                bad.append(col)
            df[col] = converted.astype(float)
        else:
            df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    if bad:
        raise HTTPException(status_code=422, detail={"error": "These features must be numbers", "columns": bad})
    return df


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/model-info")
def model_info():
    info = state["info"]
    return {
        "model": info["model"],
        "trained_on_rows": info["trained_on_rows"],
        "holdout_metrics": info["holdout_metrics"],
        "n_input_features": len(info["input_columns"]),
        "input_features": info["input_columns"],
    }


@app.post("/predict", response_model=Prediction)
def predict(data: HouseFeatures):
    df = _to_frame([data.features])
    try:
        price = float(state["model"].predict(df)[0])
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
    provided = sum(v is not None for v in data.features.values())
    return Prediction(
        predicted_price=round(price, 2),
        features_provided=provided,
        features_filled_by_model=len(state["info"]["input_columns"]) - provided,
    )


@app.post("/predict/batch")
def predict_batch(data: BatchRequest):
    df = _to_frame(data.houses)
    try:
        prices = state["model"].predict(df)
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
    return {"predicted_prices": [round(float(p), 2) for p in prices]}
