"""TF-IDF Content-Based Recommender."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz, load_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ...utils.config import Config
from ...utils.logger import get_logger
from ..base import BaseRecommender

logger = get_logger(__name__)


class ContentBasedRecommender(BaseRecommender):
    """Content-based recommender using TF-IDF and cosine similarity."""

    def __init__(
        self,
        max_features: int = 5000,
        ngram_range: Tuple[int, int] = (1, 2),
        min_df: int = 2,
        max_df: float = 0.95,
    ) -> None:
        """Initialize content-based recommender."""
        super().__init__(name="content_based")
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df

        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[csr_matrix] = None
        self.similarity_matrix: Optional[np.ndarray] = None

        self.movies_df: Optional[pd.DataFrame] = None
        self.movie_id_to_idx: Dict[int, int] = {}
        self.idx_to_movie_id: Dict[int, int] = {}

        self.user_profiles: Dict[int, np.ndarray] = {}
        self.user_seen_movies: Dict[int, Set[int]] = {}
        self.all_movie_ids: Set[int] = set()

        self.config = Config()

    def fit(
        self,
        train_data: pd.DataFrame,
        movies_df: Optional[pd.DataFrame] = None,
        **kwargs: Any,
    ) -> None:
        """Build content-based model."""
        logger.info("Training content-based recommender")

        if movies_df is None:
            raise ValueError("movies_df is required for content-based recommender")

        self.movies_df = movies_df.copy()
        self._prepare_content_features()
        self._build_tfidf_matrix()
        self._build_similarity_matrix()
        self._build_user_profiles(train_data)

        self.all_movie_ids = set(self.movies_df["movie_id"].unique())
        self.is_fitted = True
        logger.info("Content-based model trained")

    def _prepare_content_features(self) -> None:
        """Prepare content features for TF-IDF."""
        self.movies_df["content"] = ""

        if "genres" in self.movies_df.columns:
            self.movies_df["content"] += self.movies_df["genres"].fillna("").str.replace("|", " ", regex=False) + " "

        if "title" in self.movies_df.columns:
            self.movies_df["content"] += self.movies_df["title"].fillna("") + " "

        self.movies_df["content"] = self.movies_df["content"].str.lower().str.strip()

        self.movie_id_to_idx = {
            mid: idx for idx, mid in enumerate(self.movies_df["movie_id"].values)
        }
        self.idx_to_movie_id = {idx: mid for mid, idx in self.movie_id_to_idx.items()}

    def _build_tfidf_matrix(self) -> None:
        """Build TF-IDF matrix from content."""
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_df=self.max_df,
            stop_words="english",
        )

        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(
            self.movies_df["content"].values
        )
        logger.info(f"TF-IDF matrix shape: {self.tfidf_matrix.shape}")

    def _build_similarity_matrix(self) -> None:
        """Build cosine similarity matrix."""
        if self.tfidf_matrix is None:
            raise RuntimeError("TF-IDF matrix not built")

        self.similarity_matrix = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)
        logger.info(f"Similarity matrix shape: {self.similarity_matrix.shape}")

    def _build_user_profiles(self, train_data: pd.DataFrame) -> None:
        """Build user profiles from their rating history."""
        self.user_seen_movies = {}
        self.user_profiles = {}

        for user_id, group in train_data.groupby("user_id"):
            self.user_seen_movies[user_id] = set(group["movie_id"].tolist())

            movie_indices = []
            weights = []
            for _, row in group.iterrows():
                if row["movie_id"] in self.movie_id_to_idx:
                    movie_indices.append(self.movie_id_to_idx[row["movie_id"]])
                    weights.append(row["rating"])

            if movie_indices and self.tfidf_matrix is not None:
                weights = np.array(weights)
                weights = (weights - weights.min() + 1) / (weights.max() - weights.min() + 1)

                user_vectors = self.tfidf_matrix[movie_indices].toarray()
                weighted_profile = np.average(user_vectors, axis=0, weights=weights)
                self.user_profiles[user_id] = weighted_profile

    def predict(self, user_id: int, movie_id: int) -> float:
        """Predict score for user-movie pair based on content similarity."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if user_id not in self.user_profiles:
            return 2.5

        if movie_id not in self.movie_id_to_idx:
            return 2.5

        user_profile = self.user_profiles[user_id]
        movie_idx = self.movie_id_to_idx[movie_id]
        movie_vector = self.tfidf_matrix[movie_idx].toarray().flatten()

        similarity = np.dot(user_profile, movie_vector) / (
            np.linalg.norm(user_profile) * np.linalg.norm(movie_vector) + 1e-8
        )

        score = 1 + similarity * 4
        return float(np.clip(score, 1, 5))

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

    def get_similar_movies(
        self,
        movie_id: int,
        n: int = 10,
    ) -> List[Tuple[int, float]]:
        """Find similar movies based on content."""
        if not self.is_fitted or self.similarity_matrix is None:
            return []

        if movie_id not in self.movie_id_to_idx:
            return []

        movie_idx = self.movie_id_to_idx[movie_id]
        similarities = self.similarity_matrix[movie_idx]

        similar_indices = np.argsort(similarities)[::-1][1 : n + 1]

        results = []
        for idx in similar_indices:
            mid = self.idx_to_movie_id[idx]
            results.append((mid, float(similarities[idx])))

        return results

    def get_movie_features(self, movie_id: int) -> Dict[str, float]:
        """Get top TF-IDF features for a movie."""
        if not self.is_fitted or self.tfidf_vectorizer is None or self.tfidf_matrix is None:
            return {}

        if movie_id not in self.movie_id_to_idx:
            return {}

        movie_idx = self.movie_id_to_idx[movie_id]
        feature_names = self.tfidf_vectorizer.get_feature_names_out()
        movie_vector = self.tfidf_matrix[movie_idx].toarray().flatten()

        top_indices = np.argsort(movie_vector)[::-1][:10]
        features = {feature_names[i]: float(movie_vector[i]) for i in top_indices if movie_vector[i] > 0}

        return features

    def get_user_profile_features(self, user_id: int, top_n: int = 10) -> Dict[str, float]:
        """Get top features from user profile."""
        if not self.is_fitted or self.tfidf_vectorizer is None:
            return {}

        if user_id not in self.user_profiles:
            return {}

        user_profile = self.user_profiles[user_id]
        feature_names = self.tfidf_vectorizer.get_feature_names_out()

        top_indices = np.argsort(user_profile)[::-1][:top_n]
        features = {feature_names[i]: float(user_profile[i]) for i in top_indices if user_profile[i] > 0}

        return features

    def get_params(self) -> Dict[str, Any]:
        """Get model parameters."""
        return {
            "max_features": self.max_features,
            "ngram_range": self.ngram_range,
            "min_df": self.min_df,
            "max_df": self.max_df,
        }
