from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_data(train_path: str, test_path: Optional[str] = None) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Load the Kaggle train/test CSVs. The test file is optional."""
    if not Path(train_path).exists():
        raise FileNotFoundError(f"Training data not found at {train_path}")

    logger.info(f"Loading training data from {train_path}")
    train_df = pd.read_csv(train_path)
    logger.info(f"Training data: {train_df.shape[0]} rows, {train_df.shape[1]} columns")

    test_df = None
    if test_path and Path(test_path).exists():
        logger.info(f"Loading test data from {test_path}")
        test_df = pd.read_csv(test_path)
        logger.info(f"Test data: {test_df.shape[0]} rows, {test_df.shape[1]} columns")
    return train_df, test_df
