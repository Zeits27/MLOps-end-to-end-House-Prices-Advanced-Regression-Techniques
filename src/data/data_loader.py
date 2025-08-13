import pandas as pd
from src.utils.logger import get_logger

logger = get_logger(__name__)

def load_data(train_path: str, test_path: str):
    logger.info(f"Loading training data from {train_path}")
    train_df = pd.read_csv(train_path)
    logger.info(f"Loading test data from {test_path}")
    test_df = pd.read_csv(test_path)
    return train_df, test_df
