import json
import pandas as pd
from typing import Tuple, List
from sklearn.model_selection import train_test_split
from src.utils.logger import get_logger

logger = get_logger(__name__)

def preprocess_data(
    train_df: pd.DataFrame,
    target_col: str = "SalePrice",
    drop_columns: List[str] = None,
    test_size: float = 0.2,
    random_state: int = 42
):
    logger.info("Starting preprocessing")

    # Drop unnecessary columns if provided
    if drop_columns:
        for col in drop_columns:
            if col in train_df.columns:
                train_df = train_df.drop(columns=[col])

    # Separate target
    if target_col not in train_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in training data.")
    y = train_df[target_col]
    X = train_df.drop(columns=[target_col])

    # Basic NA handling
    X = X.copy()
    for col in X.columns:
        if X[col].dtype == "O":
            X[col] = X[col].fillna("Missing")
        else:
            X[col] = X[col].fillna(0)

    # One-hot encode categoricals
    X = pd.get_dummies(X, drop_first=False)

    # Persist feature columns for serving
    feature_cols = X.columns.tolist()
    with open("artifacts/feature_columns.json", "w") as f:
        json.dump(feature_cols, f)
    logger.info("Saved feature_columns.json for serving API")

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    logger.info("Preprocessing completed")
    return X_train, X_val, y_train, y_val
