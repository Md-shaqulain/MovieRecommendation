"""Data preprocessing pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from ..utils.config import Config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class DataPreprocessor:
    """Preprocess MovieLens data for recommendation models."""

    def __init__(self, data_path: Path, dataset: str = "ml-100k") -> None:
        """Initialize preprocessor."""
        self.data_path = Path(data_path)
        self.dataset = dataset
        self.config = Config()

        self.ratings_df: Optional[pd.DataFrame] = None
        self.movies_df: Optional[pd.DataFrame] = None
        self.users_df: Optional[pd.DataFrame] = None

        self.user_encoder: Dict[int, int] = {}
        self.movie_encoder: Dict[int, int] = {}
        self.user_decoder: Dict[int, int] = {}
        self.movie_decoder: Dict[int, int] = {}

    def load_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Load ratings and movies data."""
        if self.dataset == "ml-100k":
            self._load_ml100k()
        elif self.dataset == "ml-1m":
            self._load_ml1m()
        else:
            raise ValueError(f"Unknown dataset: {self.dataset}")

        logger.info(f"Loaded {len(self.ratings_df)} ratings for {self.ratings_df['user_id'].nunique()} users and {self.ratings_df['movie_id'].nunique()} movies")
        return self.ratings_df, self.movies_df

    def _load_ml100k(self) -> None:
        """Load ML-100K dataset."""
        ratings_path = self.data_path / "u.data"
        movies_path = self.data_path / "u.item"
        genre_path = self.data_path / "u.genre"

        self.ratings_df = pd.read_csv(
            ratings_path,
            sep="\t",
            names=["user_id", "movie_id", "rating", "timestamp"],
            encoding="latin-1",
        )

        genre_names = []
        with open(genre_path, "r", encoding="latin-1") as f:
            for line in f:
                if line.strip():
                    parts = line.strip().split("|")
                    if len(parts) >= 1:
                        genre_names.append(parts[0])

        movie_cols = ["movie_id", "title", "release_date", "video_release_date", "imdb_url"] + genre_names
        self.movies_df = pd.read_csv(
            movies_path,
            sep="|",
            names=movie_cols,
            encoding="latin-1",
        )

        genre_cols = [c for c in self.movies_df.columns if c in genre_names]
        self.movies_df["genres"] = self.movies_df[genre_cols].apply(
            lambda row: "|".join([genre_names[i] for i, v in enumerate(row) if v == 1]),
            axis=1,
        )

    def _load_ml1m(self) -> None:
        """Load ML-1M dataset."""
        ratings_path = self.data_path / "ratings.dat"
        movies_path = self.data_path / "movies.dat"

        self.ratings_df = pd.read_csv(
            ratings_path,
            sep="::",
            names=["user_id", "movie_id", "rating", "timestamp"],
            engine="python",
            encoding="latin-1",
        )

        self.movies_df = pd.read_csv(
            movies_path,
            sep="::",
            names=["movie_id", "title", "genres"],
            engine="python",
            encoding="latin-1",
        )

    def preprocess(self) -> pd.DataFrame:
        """Run full preprocessing pipeline."""
        if self.ratings_df is None:
            self.load_data()

        self._handle_missing_values()
        self._filter_sparse_data()
        self._encode_ids()
        self._extract_features()

        logger.info("Preprocessing complete")
        return self.ratings_df

    def _handle_missing_values(self) -> None:
        """Handle missing values in data."""
        self.ratings_df = self.ratings_df.dropna(subset=["user_id", "movie_id", "rating"])
        self.movies_df["genres"] = self.movies_df["genres"].fillna("Unknown")
        self.movies_df["title"] = self.movies_df["title"].fillna("Unknown")
        logger.info("Handled missing values")

    def _filter_sparse_data(self) -> None:
        """Filter users and movies with too few ratings."""
        min_user_ratings = self.config.get("data.min_ratings_per_user", 5)
        min_movie_ratings = self.config.get("data.min_ratings_per_movie", 5)

        user_counts = self.ratings_df["user_id"].value_counts()
        valid_users = user_counts[user_counts >= min_user_ratings].index
        self.ratings_df = self.ratings_df[self.ratings_df["user_id"].isin(valid_users)]

        movie_counts = self.ratings_df["movie_id"].value_counts()
        valid_movies = movie_counts[movie_counts >= min_movie_ratings].index
        self.ratings_df = self.ratings_df[self.ratings_df["movie_id"].isin(valid_movies)]

        logger.info(f"Filtered to {len(self.ratings_df)} ratings")

    def _encode_ids(self) -> None:
        """Create numeric encodings for user and movie IDs."""
        unique_users = sorted(self.ratings_df["user_id"].unique())
        unique_movies = sorted(self.ratings_df["movie_id"].unique())

        self.user_encoder = {uid: idx for idx, uid in enumerate(unique_users)}
        self.movie_encoder = {mid: idx for idx, mid in enumerate(unique_movies)}
        self.user_decoder = {idx: uid for uid, idx in self.user_encoder.items()}
        self.movie_decoder = {idx: mid for mid, idx in self.movie_encoder.items()}

        self.ratings_df["user_idx"] = self.ratings_df["user_id"].map(self.user_encoder)
        self.ratings_df["movie_idx"] = self.ratings_df["movie_id"].map(self.movie_encoder)

        logger.info(f"Encoded {len(self.user_encoder)} users and {len(self.movie_encoder)} movies")

    def _extract_features(self) -> None:
        """Extract additional features from data."""
        self.movies_df["genre_list"] = self.movies_df["genres"].str.split("|")
        self.movies_df["num_genres"] = self.movies_df["genre_list"].apply(len)

        movie_stats = self.ratings_df.groupby("movie_id").agg(
            avg_rating=("rating", "mean"),
            num_ratings=("rating", "count"),
            rating_std=("rating", "std"),
        ).reset_index()
        movie_stats["rating_std"] = movie_stats["rating_std"].fillna(0)

        self.movies_df = self.movies_df.merge(movie_stats, on="movie_id", how="left")
        self.movies_df["popularity"] = self.movies_df["num_ratings"] / self.movies_df["num_ratings"].max()

        user_stats = self.ratings_df.groupby("user_id").agg(
            user_avg_rating=("rating", "mean"),
            user_num_ratings=("rating", "count"),
        ).reset_index()

        self.ratings_df = self.ratings_df.merge(user_stats, on="user_id", how="left")

    def build_interaction_matrix(self) -> csr_matrix:
        """Build user-movie interaction matrix."""
        n_users = len(self.user_encoder)
        n_movies = len(self.movie_encoder)

        matrix = csr_matrix(
            (
                self.ratings_df["rating"].values,
                (self.ratings_df["user_idx"].values, self.ratings_df["movie_idx"].values),
            ),
            shape=(n_users, n_movies),
        )

        logger.info(f"Built interaction matrix: {matrix.shape}")
        return matrix

    def get_all_genres(self) -> List[str]:
        """Get list of all unique genres."""
        all_genres = set()
        for genres in self.movies_df["genre_list"]:
            if isinstance(genres, list):
                all_genres.update(genres)
        return sorted(list(all_genres))

    def get_movie_info(self, movie_id: int) -> Dict:
        """Get movie information by ID."""
        movie = self.movies_df[self.movies_df["movie_id"] == movie_id]
        if movie.empty:
            return {}
        return movie.iloc[0].to_dict()

    def get_user_history(self, user_id: int) -> pd.DataFrame:
        """Get user's rating history."""
        return self.ratings_df[self.ratings_df["user_id"] == user_id].merge(
            self.movies_df[["movie_id", "title", "genres"]], on="movie_id"
        )
