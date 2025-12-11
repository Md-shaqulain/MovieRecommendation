"""Base recommender interface."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd


class BaseRecommender(ABC):
    """Abstract base class for all recommenders."""

    def __init__(self, name: str = "base") -> None:
        """Initialize base recommender."""
        self.name = name
        self.is_fitted = False

    @abstractmethod
    def fit(self, train_data: pd.DataFrame, **kwargs: Any) -> None:
        """Train the recommender model."""
        pass

    @abstractmethod
    def predict(self, user_id: int, movie_id: int) -> float:
        """Predict rating for a user-movie pair."""
        pass

    @abstractmethod
    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> List[Tuple[int, float]]:
        """Generate top-N recommendations for a user."""
        pass

    def predict_batch(
        self,
        user_ids: np.ndarray,
        movie_ids: np.ndarray,
    ) -> np.ndarray:
        """Predict ratings for multiple user-movie pairs."""
        predictions = []
        for uid, mid in zip(user_ids, movie_ids):
            predictions.append(self.predict(uid, mid))
        return np.array(predictions)

    def save(self, path: Path) -> None:
        """Save model to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "BaseRecommender":
        """Load model from disk."""
        return joblib.load(path)

    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        return {}

    def set_params(self, **params: Any) -> None:
        """Set model parameters."""
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
