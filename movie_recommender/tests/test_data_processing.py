"""Tests for data processing modules."""
import numpy as np
import pandas as pd
import pytest

from src.data_processing.splitter import DataSplitter


@pytest.fixture
def sample_ratings() -> pd.DataFrame:
    """Create sample ratings data."""
    np.random.seed(42)
    n_ratings = 1000

    data = {
        "user_id": np.random.randint(1, 51, n_ratings),
        "movie_id": np.random.randint(1, 101, n_ratings),
        "rating": np.random.randint(1, 6, n_ratings).astype(float),
        "timestamp": np.arange(n_ratings),
    }
    return pd.DataFrame(data)


class TestDataSplitter:
    """Test suite for DataSplitter."""

    def test_random_split(self, sample_ratings: pd.DataFrame) -> None:
        """Test random data splitting."""
        splitter = DataSplitter()
        train, val, test = splitter.split(
            sample_ratings,
            test_size=0.2,
            val_size=0.1,
            time_based=False,
        )

        total = len(train) + len(val) + len(test)
        assert total == len(sample_ratings)

        assert len(test) == pytest.approx(len(sample_ratings) * 0.2, rel=0.1)

    def test_time_based_split(self, sample_ratings: pd.DataFrame) -> None:
        """Test time-based data splitting."""
        splitter = DataSplitter()
        train, val, test = splitter.split(
            sample_ratings,
            test_size=0.2,
            val_size=0.1,
            time_based=True,
        )

        assert train["timestamp"].max() <= val["timestamp"].min()
        assert val["timestamp"].max() <= test["timestamp"].min()

    def test_user_split(self, sample_ratings: pd.DataFrame) -> None:
        """Test per-user data splitting."""
        splitter = DataSplitter()
        train, test = splitter.get_user_split(sample_ratings, test_ratio=0.2)

        total = len(train) + len(test)
        assert total <= len(sample_ratings)

        for user_id in train["user_id"].unique():
            user_train = train[train["user_id"] == user_id]
            user_test = test[test["user_id"] == user_id]

            if len(user_test) > 0:
                assert user_train["timestamp"].max() <= user_test["timestamp"].min()
