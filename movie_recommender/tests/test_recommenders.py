"""Tests for recommender models."""
import numpy as np
import pandas as pd
import pytest

from src.recommenders.collaborative.svd import SVDRecommender
from src.recommenders.content.tfidf import ContentBasedRecommender
from src.recommenders.hybrid.weighted import HybridRecommender


@pytest.fixture
def sample_ratings() -> pd.DataFrame:
    """Create sample ratings data."""
    np.random.seed(42)
    n_users = 50
    n_movies = 100
    n_ratings = 500

    data = {
        "user_id": np.random.randint(1, n_users + 1, n_ratings),
        "movie_id": np.random.randint(1, n_movies + 1, n_ratings),
        "rating": np.random.randint(1, 6, n_ratings).astype(float),
        "timestamp": np.random.randint(0, 1000000, n_ratings),
    }
    df = pd.DataFrame(data).drop_duplicates(subset=["user_id", "movie_id"])
    return df


@pytest.fixture
def sample_movies() -> pd.DataFrame:
    """Create sample movies data."""
    genres = ["Action", "Comedy", "Drama", "Sci-Fi", "Romance"]
    movies = []

    for i in range(1, 101):
        movie_genres = np.random.choice(genres, size=np.random.randint(1, 4), replace=False)
        movies.append({
            "movie_id": i,
            "title": f"Movie {i}",
            "genres": "|".join(movie_genres),
        })

    return pd.DataFrame(movies)


class TestSVDRecommender:
    """Test suite for SVD recommender."""

    def test_fit(self, sample_ratings: pd.DataFrame) -> None:
        """Test model fitting."""
        model = SVDRecommender(n_factors=10, n_epochs=5)
        model.fit(sample_ratings)

        assert model.is_fitted
        assert model.model is not None

    def test_predict(self, sample_ratings: pd.DataFrame) -> None:
        """Test rating prediction."""
        model = SVDRecommender(n_factors=10, n_epochs=5)
        model.fit(sample_ratings)

        user_id = sample_ratings["user_id"].iloc[0]
        movie_id = sample_ratings["movie_id"].iloc[0]

        prediction = model.predict(user_id, movie_id)
        assert 1 <= prediction <= 5

    def test_recommend(self, sample_ratings: pd.DataFrame) -> None:
        """Test recommendation generation."""
        model = SVDRecommender(n_factors=10, n_epochs=5)
        model.fit(sample_ratings)

        user_id = sample_ratings["user_id"].iloc[0]
        recommendations = model.recommend(user_id, n=5)

        assert len(recommendations) == 5
        assert all(isinstance(r, tuple) for r in recommendations)
        assert all(len(r) == 2 for r in recommendations)

    def test_get_params(self) -> None:
        """Test parameter retrieval."""
        model = SVDRecommender(n_factors=50, n_epochs=10)
        params = model.get_params()

        assert params["n_factors"] == 50
        assert params["n_epochs"] == 10


class TestContentBasedRecommender:
    """Test suite for content-based recommender."""

    def test_fit(
        self,
        sample_ratings: pd.DataFrame,
        sample_movies: pd.DataFrame,
    ) -> None:
        """Test model fitting."""
        model = ContentBasedRecommender(max_features=100)
        model.fit(sample_ratings, movies_df=sample_movies)

        assert model.is_fitted
        assert model.tfidf_matrix is not None

    def test_predict(
        self,
        sample_ratings: pd.DataFrame,
        sample_movies: pd.DataFrame,
    ) -> None:
        """Test score prediction."""
        model = ContentBasedRecommender(max_features=100)
        model.fit(sample_ratings, movies_df=sample_movies)

        user_id = sample_ratings["user_id"].iloc[0]
        movie_id = sample_movies["movie_id"].iloc[0]

        prediction = model.predict(user_id, movie_id)
        assert 1 <= prediction <= 5

    def test_similar_movies(
        self,
        sample_ratings: pd.DataFrame,
        sample_movies: pd.DataFrame,
    ) -> None:
        """Test similar movies retrieval."""
        model = ContentBasedRecommender(max_features=100)
        model.fit(sample_ratings, movies_df=sample_movies)

        movie_id = sample_movies["movie_id"].iloc[0]
        similar = model.get_similar_movies(movie_id, n=5)

        assert len(similar) == 5
        assert all(isinstance(s, tuple) for s in similar)


class TestHybridRecommender:
    """Test suite for hybrid recommender."""

    def test_fit(
        self,
        sample_ratings: pd.DataFrame,
        sample_movies: pd.DataFrame,
    ) -> None:
        """Test model fitting."""
        model = HybridRecommender(cf_weight=0.6, content_weight=0.4)
        model.fit(sample_ratings, movies_df=sample_movies)

        assert model.is_fitted
        assert model.cf_model is not None
        assert model.content_model is not None

    def test_predict(
        self,
        sample_ratings: pd.DataFrame,
        sample_movies: pd.DataFrame,
    ) -> None:
        """Test hybrid prediction."""
        model = HybridRecommender(cf_weight=0.6, content_weight=0.4)
        model.fit(sample_ratings, movies_df=sample_movies)

        user_id = sample_ratings["user_id"].iloc[0]
        movie_id = sample_movies["movie_id"].iloc[0]

        prediction = model.predict(user_id, movie_id)
        assert 1 <= prediction <= 5

    def test_score_breakdown(
        self,
        sample_ratings: pd.DataFrame,
        sample_movies: pd.DataFrame,
    ) -> None:
        """Test score breakdown retrieval."""
        model = HybridRecommender(cf_weight=0.6, content_weight=0.4)
        model.fit(sample_ratings, movies_df=sample_movies)

        user_id = sample_ratings["user_id"].iloc[0]
        movie_id = sample_movies["movie_id"].iloc[0]

        breakdown = model.get_score_breakdown(user_id, movie_id)

        assert "cf_score" in breakdown
        assert "content_score" in breakdown
        assert "final_score" in breakdown
