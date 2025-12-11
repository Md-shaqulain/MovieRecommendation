"""Train/validation/test data splitting."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..utils.config import Config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class DataSplitter:
    """Split data into train/validation/test sets."""

    def __init__(self) -> None:
        """Initialize splitter."""
        self.config = Config()

    def split(
        self,
        ratings_df: pd.DataFrame,
        test_size: float = 0.2,
        val_size: float = 0.1,
        time_based: bool = True,
        random_state: int = 42,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split ratings into train/val/test sets."""
        if time_based and "timestamp" in ratings_df.columns:
            return self._time_based_split(ratings_df, test_size, val_size)
        return self._random_split(ratings_df, test_size, val_size, random_state)

    def _time_based_split(
        self,
        ratings_df: pd.DataFrame,
        test_size: float,
        val_size: float,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data based on timestamp."""
        ratings_sorted = ratings_df.sort_values("timestamp")

        n = len(ratings_sorted)
        test_idx = int(n * (1 - test_size))
        val_idx = int(test_idx * (1 - val_size / (1 - test_size)))

        train_df = ratings_sorted.iloc[:val_idx].copy()
        val_df = ratings_sorted.iloc[val_idx:test_idx].copy()
        test_df = ratings_sorted.iloc[test_idx:].copy()

        logger.info(f"Time-based split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
        return train_df, val_df, test_df

    def _random_split(
        self,
        ratings_df: pd.DataFrame,
        test_size: float,
        val_size: float,
        random_state: int,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Random split of data."""
        train_val, test_df = train_test_split(
            ratings_df, test_size=test_size, random_state=random_state
        )

        adjusted_val_size = val_size / (1 - test_size)
        train_df, val_df = train_test_split(
            train_val, test_size=adjusted_val_size, random_state=random_state
        )

        logger.info(f"Random split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
        return train_df, val_df, test_df

    def get_user_split(
        self,
        ratings_df: pd.DataFrame,
        test_ratio: float = 0.2,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split each user's ratings into train/test."""
        train_list = []
        test_list = []

        for user_id, user_ratings in ratings_df.groupby("user_id"):
            user_sorted = user_ratings.sort_values("timestamp")
            n = len(user_sorted)
            split_idx = int(n * (1 - test_ratio))

            if split_idx > 0:
                train_list.append(user_sorted.iloc[:split_idx])
                if split_idx < n:
                    test_list.append(user_sorted.iloc[split_idx:])

        train_df = pd.concat(train_list, ignore_index=True)
        test_df = pd.concat(test_list, ignore_index=True) if test_list else pd.DataFrame()

        logger.info(f"User-based split: train={len(train_df)}, test={len(test_df)}")
        return train_df, test_df
