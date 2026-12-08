"""Train, compare and evaluate models; log every run to MLflow."""
import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split

from src.data.data_preprocessor import split_features_target
from src.models.model import build_model
from src.utils.logger import get_logger

logger = get_logger(__name__)


def regression_metrics(y_true, y_pred) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1, None)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(np.mean(np.abs(y_pred - y_true) / y_true) * 100),
        # Kaggle's leaderboard metric
        "rmse_log": float(np.sqrt(mean_squared_error(np.log1p(y_true), np.log1p(y_pred)))),
    }


def _setup_mlflow(cfg: dict):
    """Return the mlflow module, or None if tracking is off or unavailable."""
    if not cfg.get("enabled", True):
        return None
    try:
        import mlflow
    except ImportError:
        logger.warning("mlflow is not installed; continuing without experiment tracking")
        return None
    uri = os.environ.get("MLFLOW_TRACKING_URI") or cfg.get("tracking_uri", "sqlite:///mlflow.db")
    try:
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(cfg.get("experiment_name", "house_price_experiment"))
    except Exception as exc:  # e.g. a tracking server that is not running
        logger.warning(f"Could not connect to MLflow at {uri} ({exc}); continuing without tracking")
        return None
    logger.info(f"MLflow tracking to {uri}")
    return mlflow


def outlier_mask(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """True for the known Ames outliers: huge living area but a low price."""
    return (X["GrLivArea"] > 4000) & (y < 300000)


def error_by_price_band(y_true: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    """How wrong is the model for cheap vs expensive houses?"""
    df = pd.DataFrame({"actual": np.asarray(y_true), "predicted": y_pred})
    df["abs_error"] = (df["predicted"] - df["actual"]).abs()
    df["pct_error"] = df["abs_error"] / df["actual"] * 100
    df["price_band"] = pd.qcut(
        df["actual"], 4, labels=["Q1 (cheapest 25%)", "Q2", "Q3", "Q4 (most expensive 25%)"]
    )
    out = df.groupby("price_band", observed=True).agg(
        houses=("actual", "size"),
        price_from=("actual", "min"),
        price_to=("actual", "max"),
        mae=("abs_error", "mean"),
        mape_pct=("pct_error", "mean"),
    )
    return out.round(1).reset_index()


def run_training(
    train_df: pd.DataFrame,
    config: dict,
    test_df: Optional[pd.DataFrame] = None,
    use_mlflow: bool = True,
    model_names: Optional[list] = None,
) -> dict:
    pre_cfg = config["preprocessing"]
    tr_cfg = config["training"]
    out_cfg = config["output"]
    reports_dir = Path(out_cfg["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    Path(out_cfg["model_path"]).parent.mkdir(parents=True, exist_ok=True)

    X, y = split_features_target(train_df, pre_cfg["target"], pre_cfg.get("id_column", "Id"))
    X_train, X_hold, y_train, y_hold = train_test_split(
        X, y, test_size=tr_cfg["holdout_size"], random_state=tr_cfg["random_state"]
    )
    # The baseline reproduces the original project, so it keeps every row
    X_train_all, y_train_all = X_train, y_train
    if pre_cfg.get("remove_outliers", False):
        mask = outlier_mask(X_train, y_train)
        X_train, y_train = X_train[~mask], y_train[~mask]
        logger.info(f"Removed {int(mask.sum())} outlier(s) from the training rows")
    logger.info(f"Train: {len(X_train)} houses | Holdout: {len(X_hold)} houses")

    mlflow = _setup_mlflow(config.get("mlflow", {})) if use_mlflow else None
    kfold = KFold(n_splits=tr_cfg["cv_folds"], shuffle=True, random_state=tr_cfg["random_state"])

    model_cfgs = config["models"]
    names = model_names or list(model_cfgs.keys())
    results, holdout_preds = [], {}

    for name in names:
        params = model_cfgs.get(name) or {}
        logger.info(f"--- {name} ---")
        model = build_model(
            name, params, X_train, log_target=pre_cfg.get("log_target", True), all_params=model_cfgs
        )
        Xt, yt = (X_train_all, y_train_all) if name == "baseline_random_forest" else (X_train, y_train)

        run_ctx = mlflow.start_run(run_name=name) if mlflow else nullcontext()
        with run_ctx:
            cv_pred = cross_val_predict(clone(model), Xt, yt, cv=kfold, n_jobs=1)
            cv_m = regression_metrics(yt, cv_pred)

            fitted = clone(model).fit(Xt, yt)
            hold_pred = fitted.predict(X_hold)
            hold_m = regression_metrics(y_hold, hold_pred)
            holdout_preds[name] = hold_pred

            row = {"model": name}
            row.update({f"cv_{k}": v for k, v in cv_m.items()})
            row.update({f"holdout_{k}": v for k, v in hold_m.items()})
            results.append(row)
            logger.info(
                f"{name}: CV RMSE(log)={cv_m['rmse_log']:.4f} | holdout RMSE=${hold_m['rmse']:,.0f} "
                f"MAE=${hold_m['mae']:,.0f} R2={hold_m['r2']:.3f}"
            )

            if mlflow:
                flat = {k: (",".join(v) if isinstance(v, list) else v) for k, v in params.items()}
                mlflow.log_params({"model": name, "log_target": pre_cfg.get("log_target", True), **flat})
                mlflow.log_metrics({k: v for k, v in row.items() if k != "model"})

    comparison = pd.DataFrame(results).sort_values(tr_cfg.get("selection_metric", "cv_rmse_log"))
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)

    # Pick the best by cross-validation (never by the holdout, which stays an honest check)
    candidates = comparison[comparison["model"] != "baseline_random_forest"]
    best_name = (candidates if len(candidates) else comparison).iloc[0]["model"]
    best_row = comparison.set_index("model").loc[best_name]
    logger.info(f"Best model by {tr_cfg.get('selection_metric', 'cv_rmse_log')}: {best_name}")

    # Error analysis on the holdout set for the chosen model
    bands = error_by_price_band(y_hold, holdout_preds[best_name])
    bands.to_csv(reports_dir / "error_by_price_band.csv", index=False)
    preds_df = pd.DataFrame({
        "Id": train_df.loc[X_hold.index, pre_cfg.get("id_column", "Id")].values,
        "actual": y_hold.values,
        "predicted": holdout_preds[best_name].round(0),
    })
    preds_df["error"] = preds_df["predicted"] - preds_df["actual"]
    preds_df.to_csv(reports_dir / "holdout_predictions.csv", index=False)

    # Refit the chosen model on ALL training data before saving / predicting Kaggle test
    if pre_cfg.get("remove_outliers", False):
        mask = outlier_mask(X, y)
        X, y = X[~mask], y[~mask]
    final_model = build_model(
        best_name, model_cfgs.get(best_name) or {}, X,
        log_target=pre_cfg.get("log_target", True), all_params=model_cfgs,
    ).fit(X, y)
    joblib.dump(final_model, out_cfg["model_path"])
    logger.info(f"Saved model pipeline to {out_cfg['model_path']}")

    model_info = {
        "model": best_name,
        "trained_on_rows": int(len(X)),
        "input_columns": list(X.columns),
        "numeric_columns": [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])],
        "holdout_metrics": {k.replace("holdout_", ""): float(v) for k, v in best_row.items() if k.startswith("holdout_")},
        "cv_metrics": {k.replace("cv_", ""): float(v) for k, v in best_row.items() if k.startswith("cv_")},
    }
    with open(out_cfg["model_info_path"], "w") as f:
        json.dump(model_info, f, indent=2)
    with open(reports_dir / "metrics.json", "w") as f:
        json.dump({"best_model": best_name, **model_info["holdout_metrics"]}, f, indent=2)

    if mlflow:
        with mlflow.start_run(run_name=f"final_{best_name}"):
            mlflow.log_param("model", best_name)
            mlflow.log_metrics({f"holdout_{k}": v for k, v in model_info["holdout_metrics"].items()})
            mlflow.log_artifact(out_cfg["model_path"])
            mlflow.log_artifact(str(reports_dir / "model_comparison.csv"))
            mlflow.log_artifact(str(reports_dir / "error_by_price_band.csv"))

    if test_df is not None:
        id_col = pre_cfg.get("id_column", "Id")
        X_test = test_df.drop(columns=[id_col], errors="ignore")
        submission = pd.DataFrame({id_col: test_df[id_col], pre_cfg["target"]: final_model.predict(X_test)})
        submission.to_csv(reports_dir / "submission.csv", index=False)
        logger.info(f"Kaggle submission written to {reports_dir / 'submission.csv'}")

    return {"best_model": best_name, "comparison": comparison, "model": final_model}
