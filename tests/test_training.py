import json

import joblib
import numpy as np
import pytest

from src.models.model import build_model
from src.models.trainer import regression_metrics


def test_metrics_are_zero_for_perfect_predictions():
    y = np.array([100000, 200000, 300000])
    m = regression_metrics(y, y)
    assert m["rmse"] == 0 and m["mae"] == 0 and m["rmse_log"] == 0
    assert m["r2"] == pytest.approx(1.0)


def test_unknown_model_raises(train_df):
    with pytest.raises(ValueError):
        build_model("not_a_model", {}, train_df.drop(columns=["SalePrice"]))


def test_training_saves_model_and_reports(trained_artifacts):
    out = trained_artifacts["dir"]
    cfg = trained_artifacts["cfg"]["output"]
    assert (out / "model.pkl").exists()
    assert (out / "reports" / "model_comparison.csv").exists()
    assert (out / "reports" / "error_by_price_band.csv").exists()

    info = json.loads((out / "model_info.json").read_text())
    assert info["model"] == "ridge"
    assert "GrLivArea" in info["input_columns"]
    # Sanity floor: a working model explains most of the price variance
    assert info["holdout_metrics"]["r2"] > 0.8

    model = joblib.load(cfg["model_path"])
    assert model is not None


def test_saved_model_predicts_positive_prices(trained_artifacts, train_df):
    model = joblib.load(trained_artifacts["cfg"]["output"]["model_path"])
    X = train_df.drop(columns=["SalePrice", "Id"]).head(20)
    preds = model.predict(X)
    assert len(preds) == 20
    assert (preds > 10000).all() and (preds < 2_000_000).all()
