"""Train and compare all models, save the best one, and write reports.

    python main.py                  # all models, logged to MLflow
    python main.py --no-mlflow      # same, without experiment tracking
    python main.py --models ridge xgboost
"""
import argparse

from src.data.data_loader import load_data
from src.models.trainer import run_training
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="House price training pipeline")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow tracking")
    parser.add_argument("--models", nargs="+", help="Only train these models (names from config.yaml)")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    logger.info("Config loaded")

    train_df, test_df = load_data(config["data"]["train_path"], config["data"].get("test_path"))
    result = run_training(train_df, config, test_df=test_df, use_mlflow=not args.no_mlflow, model_names=args.models)

    cols = ["model", "cv_rmse_log", "holdout_rmse", "holdout_mae", "holdout_r2"]
    logger.info("Model comparison:\n" + result["comparison"][cols].round(4).to_string(index=False))
    logger.info(f"Pipeline finished. Best model: {result['best_model']}")


if __name__ == "__main__":
    main()
