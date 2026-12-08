"""Preprocessing that lives *inside* the saved model.

Everything here is part of a scikit-learn Pipeline, so the exact same steps run
during training, on the Kaggle test set and in the API. The API can therefore
accept raw house features (e.g. {"Neighborhood": "NAmes"}) instead of one-hot
column names.
"""
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Numeric columns that are really categories (codes, not quantities)
NUMERIC_CODES_AS_CATEGORY = ["MSSubClass", "MoSold"]

ENGINEERED_FEATURES = ["TotalSF", "TotalBathrooms", "HouseAge", "YearsSinceRemodel", "TotalPorchSF"]


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """Return a numeric column, or zeros if the caller did not send it."""
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").fillna(0)
    return pd.Series(0.0, index=df.index)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add a few domain features. Missing parts count as 0 (e.g. no basement)."""
    df = df.copy()
    df["TotalSF"] = _col(df, "TotalBsmtSF") + _col(df, "1stFlrSF") + _col(df, "2ndFlrSF")
    df["TotalBathrooms"] = (
        _col(df, "FullBath") + 0.5 * _col(df, "HalfBath")
        + _col(df, "BsmtFullBath") + 0.5 * _col(df, "BsmtHalfBath")
    )
    if "YrSold" in df.columns and "YearBuilt" in df.columns:
        df["HouseAge"] = pd.to_numeric(df["YrSold"], errors="coerce") - pd.to_numeric(df["YearBuilt"], errors="coerce")
    else:
        df["HouseAge"] = np.nan
    if "YrSold" in df.columns and "YearRemodAdd" in df.columns:
        df["YearsSinceRemodel"] = pd.to_numeric(df["YrSold"], errors="coerce") - pd.to_numeric(df["YearRemodAdd"], errors="coerce")
    else:
        df["YearsSinceRemodel"] = np.nan
    df["TotalPorchSF"] = sum(
        _col(df, c) for c in ["OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch", "WoodDeckSF"]
    )
    for c in NUMERIC_CODES_AS_CATEGORY:
        if c in df.columns:
            df[c] = df[c].map(_code_to_str).astype(object)
    return df


def _code_to_str(value):
    """60 -> "60", "60" -> "60", NaN stays NaN."""
    if pd.isna(value):
        return np.nan
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value)


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def split_features_target(
    df: pd.DataFrame, target_col: str = "SalePrice", id_col: str = "Id"
) -> Tuple[pd.DataFrame, pd.Series]:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in training data.")
    y = df[target_col]
    X = df.drop(columns=[c for c in [target_col, id_col] if c in df.columns])
    return X, y


def get_column_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Numeric and categorical column names *after* feature engineering."""
    X_fe = add_engineered_features(X)
    numeric = [c for c in X_fe.columns if _is_numeric(X_fe[c])]
    categorical = [c for c in X_fe.columns if c not in numeric]
    return numeric, categorical


def build_preprocessor(X: pd.DataFrame, scale_numeric: bool = True, engineer: bool = True) -> Pipeline:
    """Feature engineering + imputation + encoding, as one sklearn Pipeline.

    - numeric: median imputation (a missing LotFrontage is not "0 feet")
    - categorical: "Missing" as its own category (NaN often means "none",
      e.g. PoolQC is empty when there is no pool), then one-hot encoding that
      ignores categories it has not seen before.
    """
    numeric, categorical = get_column_types(X)

    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), numeric),
            (
                "cat",
                Pipeline([
                    ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=5)),
                ]),
                categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    steps = []
    if engineer:
        steps.append(("features", FunctionTransformer(add_engineered_features, validate=False)))
    steps.append(("columns", column_transformer))
    return Pipeline(steps)


def build_baseline_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """The original project's preprocessing: every numeric NaN becomes 0."""
    numeric = [c for c in X.columns if _is_numeric(X[c])]
    categorical = [c for c in X.columns if c not in numeric]
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="constant", fill_value=0), numeric),
            (
                "cat",
                Pipeline([
                    ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                categorical,
            ),
        ],
        verbose_feature_names_out=False,
    )
