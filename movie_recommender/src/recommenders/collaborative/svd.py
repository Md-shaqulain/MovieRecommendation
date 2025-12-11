"""SVD-based Collaborative Filtering Recommender."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from surprise import SVD, Dataset, Reader, accuracy
from surprise.model_selection import GridSearchCV

from ...utils.config import Config
from ...utils.logger import get_logger
from ..base import BaseRecommender

logger = get_logger(__name__)


class SVDRecommender(BaseRecommender):
    """SVD-based collaborative filtering recommender using Surprise library."""

    def __init__(
        self,
        n_factors: int = 100,
        n_epochs: int = 20,
        lr_all: float = 0.005,
        reg_all: float = 0.02,
        biased: bool = True,
        random_state: int = 42,
    ) -> None:
        """Initialize SVD recommender."""
        super().__init__(name="svd_collaborative")
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr_all = lr_all
        self.reg_all = reg_all
        self.biased = biased
        self.random_state = random_state

        self.model: Optional[SVD] = None
        self.trainset = None
        self.user_seen_movies: Dict[int, Set[int]] = {}
        self.all_movie_ids: Set[int] = set()
        self.global_mean: float = 0.0

        self.config = Config()

    def fit(self, train_data: pd.DataFrame, **kwargs: Any) -> None:
        """Train SVD model on rating data."""
        logger.info("Training SVD collaborative filtering model")

        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            train_data[["user_id", "movie_id", "rating"]], reader
        )
        self.trainset = data.build_full_trainset()

        self.model = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr_all,
            reg_all=self.reg_all,
            biased=self.biased,
            random_state=self.random_state,
        )
        self.model.fit(self.trainset)

        self._build_user_history(train_data)
        self.all_movie_ids = set(train_data["movie_id"].unique())
        self.global_mean = train_data["rating"].mean()

        self.is_fitted = True
        logger.info(f"SVD model trained with {self.n_factors} factors")

    def _build_user_history(self, train_data: pd.DataFrame) -> None:
        """Build user viewing history."""
        self.user_seen_movies = {}
        for user_id, group in train_data.groupby("user_id"):
            self.user_seen_movies[user_id] = set(group["movie_id"].tolist())

    def predict(self, user_id: int, movie_id: int) -> float:
        """Predict rating for user-movie pair."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        prediction = self.model.predict(user_id, movie_id)
        return prediction.est

    def predict_batch(
        self,
        user_ids: np.ndarray,
        movie_ids: np.ndarray,
    ) -> np.ndarray:
        """Predict ratings for multiple pairs."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        predictions = []
        for uid, mid in zip(user_ids, movie_ids):
            pred = self.model.predict(uid, mid)
            predictions.append(pred.est)
        return np.array(predictions)

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> List[Tuple[int, float]]:
        """Generate top-N recommendations for a user."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        seen_movies = self.user_seen_movies.get(user_id, set())
        candidate_movies = self.all_movie_ids - seen_movies if exclude_seen else self.all_movie_ids

        predictions = []
        for movie_id in candidate_movies:
            pred = self.model.predict(user_id, movie_id)
            predictions.append((movie_id, pred.est))

        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n]

    def get_user_factors(self, user_id: int) -> Optional[np.ndarray]:
        """Get latent factors for a user."""
        if not self.is_fitted or self.model is None:
            return None

        try:
            inner_uid = self.trainset.to_inner_uid(user_id)
            return self.model.pu[inner_uid]
        except ValueError:
            return None

    def get_movie_factors(self, movie_id: int) -> Optional[np.ndarray]:
        """Get latent factors for a movie."""
        if not self.is_fitted or self.model is None:
            return None

        try:
            inner_iid = self.trainset.to_inner_iid(movie_id)
            return self.model.qi[inner_iid]
        except ValueError:
            return None

    def get_similar_movies(
        self,
        movie_id: int,
        n: int = 10,
    ) -> List[Tuple[int, float]]:
        """Find similar movies based on latent factors."""
        if not self.is_fitted or self.model is None:
            return []

        target_factors = self.get_movie_factors(movie_id)
        if target_factors is None:
            return []

        similarities = []
        for mid in self.all_movie_ids:
            if mid == movie_id:
                continue
            factors = self.get_movie_factors(mid)
            if factors is not None:
                sim = np.dot(target_factors, factors) / (
                    np.linalg.norm(target_factors) * np.linalg.norm(factors) + 1e-8
                )
                similarities.append((mid, float(sim)))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:n]

    def tune_hyperparameters(
        self,
        train_data: pd.DataFrame,
        param_grid: Optional[Dict[str, List]] = None,
        cv: int = 3,
    ) -> Dict[str, Any]:
        """Tune hyperparameters using grid search."""
        logger.info("Starting hyperparameter tuning for SVD")

        if param_grid is None:
            param_grid = {
                "n_factors": [50, 100, 150],
                "n_epochs": [10, 20, 30],
                "lr_all": [0.002, 0.005, 0.01],
                "reg_all": [0.01, 0.02, 0.05],
            }

        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            train_data[["user_id", "movie_id", "rating"]], reader
        )

        gs = GridSearchCV(SVD, param_grid, measures=["rmse", "mae"], cv=cv, n_jobs=-1)
        gs.fit(data)

        best_params = gs.best_params["rmse"]
        logger.info(f"Best parameters: {best_params}")
        logger.info(f"Best RMSE: {gs.best_score['rmse']:.4f}")

        self.n_factors = best_params["n_factors"]
        self.n_epochs = best_params["n_epochs"]
        self.lr_all = best_params["lr_all"]
        self.reg_all = best_params["reg_all"]

        return {
            "best_params": best_params,
            "best_rmse": gs.best_score["rmse"],
            "best_mae": gs.best_score["mae"],
        }

    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        return {
            "n_factors": self.n_factors,
            "n_epochs": self.n_epochs,
            "lr_all": self.lr_all,
            "reg_all": self.reg_all,
            "biased": self.biased,
        }
