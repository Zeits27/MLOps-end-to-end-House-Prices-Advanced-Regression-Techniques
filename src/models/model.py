"""Model definitions. Each model is a full Pipeline: preprocessing + regressor."""
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.data.data_preprocessor import build_baseline_preprocessor, build_preprocessor

SUPPORTED_MODELS = ["baseline_random_forest", "ridge", "random_forest", "xgboost", "ensemble"]


def _regressor(name: str, params: dict):
    if name in ("baseline_random_forest", "random_forest"):
        return RandomForestRegressor(**params)
    if name == "ridge":
        return Ridge(**params)
    if name == "xgboost":
        from xgboost import XGBRegressor  # imported lazily so the API does not need it for other models
        return XGBRegressor(**params)
    raise ValueError(f"Model type '{name}' not supported. Choose from {SUPPORTED_MODELS}")


def build_model(
    name: str,
    params: Optional[dict],
    X_sample: pd.DataFrame,
    log_target: bool = True,
    all_params: Optional[dict] = None,
):
    """Return an unfitted Pipeline that takes raw house features and predicts SalePrice."""
    params = params or {}

    if name == "ensemble":
        # Average the predictions of several models (each with its own preprocessing)
        all_params = all_params or {}
        members = params.get("members", ["ridge", "xgboost"])
        estimators = [
            (m, build_model(m, all_params.get(m), X_sample, log_target=log_target)) for m in members
        ]
        return VotingRegressor(estimators=estimators, weights=params.get("weights"))

    regressor = _regressor(name, params)

    if name == "baseline_random_forest":
        # The original project: NaN -> 0, no feature engineering, raw (unlogged) target
        return Pipeline([("preprocess", build_baseline_preprocessor(X_sample)), ("model", regressor)])

    # Ridge needs scaled inputs; tree models do not care, so skip the extra step
    preprocess = build_preprocessor(X_sample, scale_numeric=(name == "ridge"))
    pipeline = Pipeline([("preprocess", preprocess), ("model", regressor)])

    if log_target:
        # Fit on log1p(price), predict back in dollars
        return TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)
    return pipeline
