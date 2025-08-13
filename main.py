from src.utils.config import load_config
from src.data.data_loader import load_data
from src.data.data_preprocessor import preprocess_data
from src.models.trainer import train_and_evaluate
from src.utils.logger import get_logger

logger = get_logger(__name__)

def main():
    # Load config
    config = load_config()
    logger.info("Config loaded")

    # Load data
    train_df, test_df = load_data(config["data"]["train_path"], config["data"]["test_path"])

    # Preprocess
    X_train, X_val, y_train, y_val = preprocess_data(
        train_df,
        target_col=config["preprocessing"].get("target", "SalePrice"),
        drop_columns=config["preprocessing"].get("drop_columns", []),
    )

    # Train + Evaluate + Log
    model = train_and_evaluate(
        X_train, X_val, y_train, y_val,
        model_type=config["model"]["type"],
        params=config["model"]["params"]
    )

    logger.info("Pipeline finished successfully")

if __name__ == "__main__":
    main()
