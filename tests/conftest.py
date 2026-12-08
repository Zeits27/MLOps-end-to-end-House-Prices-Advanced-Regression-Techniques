import copy
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def train_df() -> pd.DataFrame:
    return pd.read_csv(ROOT / "artifacts" / "train.csv")


@pytest.fixture(scope="session")
def config() -> dict:
    return load_config(str(ROOT / "config" / "config.yaml"))


@pytest.fixture(scope="session")
def trained_artifacts(train_df, config, tmp_path_factory):
    """Train a small, fast model once and write it to a temp folder."""
    from src.models.trainer import run_training

    out = tmp_path_factory.mktemp("artifacts")
    cfg = copy.deepcopy(config)
    cfg["training"]["cv_folds"] = 2
    cfg["models"] = {"ridge": config["models"]["ridge"]}
    cfg["output"] = {
        "model_path": str(out / "model.pkl"),
        "model_info_path": str(out / "model_info.json"),
        "reports_dir": str(out / "reports"),
    }
    result = run_training(train_df, cfg, use_mlflow=False)
    return {"dir": out, "cfg": cfg, "result": result}


@pytest.fixture(scope="session")
def api_client(trained_artifacts):
    os.environ["MODEL_PATH"] = trained_artifacts["cfg"]["output"]["model_path"]
    os.environ["MODEL_INFO_PATH"] = trained_artifacts["cfg"]["output"]["model_info_path"]
    import importlib

    import app as app_module
    importlib.reload(app_module)  # pick up the env vars above
    from fastapi.testclient import TestClient

    with TestClient(app_module.app) as client:
        yield client
