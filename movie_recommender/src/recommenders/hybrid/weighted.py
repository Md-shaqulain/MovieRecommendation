"""Hybrid Recommender combining collaborative and content-based approaches."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

from ...utils.config import Config
from ...utils.logger import get_logger
from ..base import BaseRecommender
from ..collaborative.svd import SVDRecommender
from ..content.tfidf import ContentBasedRecommender

logger = get_logger(__name__)


class HybridRecommender(BaseRecommender):
    """Hybrid recommender combining collaborative and content-based filtering."""

    def __init__(
        self,
        cf_weight: float = 0.6,
        content_weight: float = 0.4,
        method: str = "weighted",
    ) -> None:
        """Initialize hybrid recommender."""
        super().__init__(name="hybrid")
        self.cf_weight = cf_weight
        self.content_weight = content_weight
        self.method = method

        self.cf_model: Optional[SVDRecommender] = None
        self.content_model: Optional[ContentBasedRecommender] = None
        self.meta_model: Optional[Any] = None

        self.movies_df: Optional[pd.DataFrame] = None
        self.user_seen_movies: Dict[int, Set[int]] = {}
        self.all_movie_ids: Set[int] = set()
        self.movie_stats: Dict[int, Dict[str, float]] = {}
        self.user_stats: Dict[int, Dict[str, float]] = {}

        self.config = Config()

    def fit(
        self,
        train_data: pd.DataFrame,
        movies_df: Optional[pd.DataFrame] = None,
        cf_model: Optional[SVDRecommender] = None,
        content_model: Optional[ContentBasedRecommender] = None,
        **kwargs: Any,
    ) -> None:
        """Train hybrid model."""
        logger.info(f"Training hybrid recommender with method: {self.method}")

        if cf_model is None:
            self.cf_model = SVDRecommender()
            self.cf_model.fit(train_data)
        else:
            self.cf_model = cf_model

        if content_model is None:
            if movies_df is None:
                raise ValueError("movies_df required when content_model not provided")
            self.content_model = ContentBasedRecommender()
            self.content_model.fit(train_data, movies_df=movies_df)
        else:
            self.content_model = content_model

        self.movies_df = movies_df
        self._compute_statistics(train_data)

        if self.method == "meta_learner":
            self._train_meta_learner(train_data)

        self._build_user_history(train_data)
        self.all_movie_ids = set(train_data["movie_id"].unique())

        self.is_fitted = True
        logger.info("Hybrid model trained")

    def _compute_statistics(self, train_data: pd.DataFrame) -> None:
        """Compute movie and user statistics."""
        movie_stats = train_data.groupby("movie_id").agg(
            popularity=("rating", "count"),
            avg_rating=("rating", "mean"),
        ).to_dict("index")
        self.movie_stats = movie_stats

        user_stats = train_data.groupby("user_id").agg(
            num_ratings=("rating", "count"),
            avg_rating=("rating", "mean"),
        ).to_dict("index")
        self.user_stats = user_stats

    def _build_user_history(self, train_data: pd.DataFrame) -> None:
        """Build user viewing history."""
        self.user_seen_movies = {}
        for user_id, group in train_data.groupby("user_id"):
            self.user_seen_movies[user_id] = set(group["movie_id"].tolist())

    def _train_meta_learner(self, train_data: pd.DataFrame) -> None:
        """Train meta-learner model."""
        logger.info("Training meta-learner")

        sample_size = min(50000, len(train_data))
        sample_data = train_data.sample(n=sample_size, random_state=42)

        features = []
        targets = []

        for _, row in sample_data.iterrows():
            user_id = row["user_id"]
            movie_id = row["movie_id"]
            rating = row["rating"]

            feature_vec = self._extract_meta_features(user_id, movie_id)
            if feature_vec is not None:
                features.append(feature_vec)
                targets.append(rating)

        if not features:
            logger.warning("No features extracted for meta-learner")
            return

        X = np.array(features)
        y = np.array(targets)

        model_type = self.config.get("hybrid.meta_learner.model", "gradient_boosting")
        if model_type == "gradient_boosting":
            self.meta_model = GradientBoostingRegressor(
                n_estimators=100, max_depth=5, random_state=42
            )
        elif model_type == "random_forest":
            self.meta_model = RandomForestRegressor(
                n_estimators=100, max_depth=10, random_state=42
            )
        else:
            self.meta_model = Ridge(alpha=1.0)

        self.meta_model.fit(X, y)
        logger.info(f"Meta-learner trained with {len(features)} samples")

    def _extract_meta_features(
        self,
        user_id: int,
        movie_id: int,
    ) -> Optional[np.ndarray]:
        """Extract features for meta-learner."""
        try:
            cf_score = self.cf_model.predict(user_id, movie_id) if self.cf_model else 2.5
            content_score = self.content_model.predict(user_id, movie_id) if self.content_model else 2.5

            movie_stat = self.movie_stats.get(movie_id, {"popularity": 0, "avg_rating": 2.5})
            user_stat = self.user_stats.get(user_id, {"num_ratings": 0, "avg_rating": 2.5})

            features = [
                cf_score,
                content_score,
                movie_stat.get("popularity", 0),
                movie_stat.get("avg_rating", 2.5),
                user_stat.get("avg_rating", 2.5),
                user_stat.get("num_ratings", 0),
            ]

            return np.array(features)
        except Exception:
            return None

    def predict(self, user_id: int, movie_id: int) -> float:
        """Predict rating for user-movie pair."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if self.method == "weighted":
            return self._weighted_predict(user_id, movie_id)
        elif self.method == "meta_learner":
            return self._meta_predict(user_id, movie_id)
        else:
            return self._weighted_predict(user_id, movie_id)

    def _weighted_predict(self, user_id: int, movie_id: int) -> float:
        """Weighted combination of CF and content scores."""
        cf_score = self.cf_model.predict(user_id, movie_id) if self.cf_model else 2.5
        content_score = self.content_model.predict(user_id, movie_id) if self.content_model else 2.5

        combined = self.cf_weight * cf_score + self.content_weight * content_score
        return float(np.clip(combined, 1, 5))

    def _meta_predict(self, user_id: int, movie_id: int) -> float:
        """Meta-learner prediction."""
        if self.meta_model is None:
            return self._weighted_predict(user_id, movie_id)

        features = self._extract_meta_features(user_id, movie_id)
        if features is None:
            return self._weighted_predict(user_id, movie_id)

        prediction = self.meta_model.predict(features.reshape(1, -1))[0]
        return float(np.clip(prediction, 1, 5))

    def recommend(
        self,
        user_id: int,
        n: int = 10,
        exclude_seen: bool = True,
    ) -> List[Tuple[int, float]]:
        """Generate top-N recommendations for a user."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        seen_movies = self.user_seen_movies.get(user_id, set())
        candidate_movies = self.all_movie_ids - seen_movies if exclude_seen else self.all_movie_ids

        predictions = []
        for movie_id in candidate_movies:
            score = self.predict(user_id, movie_id)
            predictions.append((movie_id, score))

        predictions.sort(key=lambda x: x[1], reverse=True)
        return predictions[:n]

    def get_score_breakdown(
        self,
        user_id: int,
        movie_id: int,
    ) -> Dict[str, float]:
        """Get breakdown of scores from each component."""
        if not self.is_fitted:
            return {}

        cf_score = self.cf_model.predict(user_id, movie_id) if self.cf_model else 0
        content_score = self.content_model.predict(user_id, movie_id) if self.content_model else 0
        final_score = self.predict(user_id, movie_id)

        return {
            "cf_score": cf_score,
            "content_score": content_score,
            "cf_contribution": self.cf_weight * cf_score,
            "content_contribution": self.content_weight * content_score,
            "final_score": final_score,
        }

    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        return {
            "cf_weight": self.cf_weight,
            "content_weight": self.content_weight,
            "method": self.method,
        }
