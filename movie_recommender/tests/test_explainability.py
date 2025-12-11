"""Tests for explainability module."""
import numpy as np
import pandas as pd
import pytest

from src.explainability.explainer import RecommendationExplainer
from src.recommenders.hybrid.weighted import HybridRecommender


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)

    ratings = []
    for user_id in range(1, 11):
        for movie_id in np.random.choice(range(1, 21), size=10, replace=False):
            ratings.append({
                "user_id": user_id,
                "movie_id": movie_id,
                "rating": np.random.randint(1, 6),
                "timestamp": np.random.randint(0, 1000000),
            })

    ratings_df = pd.DataFrame(ratings)

    genres = ["Action", "Comedy", "Drama", "Sci-Fi", "Romance"]
    movies = []
    for i in range(1, 21):
        movie_genres = np.random.choice(genres, size=np.random.randint(1, 4), replace=False)
        movies.append({
            "movie_id": i,
            "title": f"Movie {i}",
            "genres": "|".join(movie_genres),
        })

    movies_df = pd.DataFrame(movies)

    return ratings_df, movies_df


@pytest.fixture
def trained_model(sample_data):
    """Create trained hybrid model."""
    ratings_df, movies_df = sample_data

    model = HybridRecommender(cf_weight=0.6, content_weight=0.4)
    model.fit(ratings_df, movies_df=movies_df)

    return model


class TestRecommendationExplainer:
    """Test suite for RecommendationExplainer."""

    def test_explain(self, sample_data, trained_model) -> None:
        """Test explanation generation."""
        ratings_df, movies_df = sample_data

        explainer = RecommendationExplainer(trained_model, movies_df, ratings_df)
        explanation = explainer.explain(user_id=1, movie_id=1)

        assert "user_id" in explanation
        assert "movie_id" in explanation
        assert "movie_info" in explanation
        assert "score_breakdown" in explanation
        assert "reasoning" in explanation

    def test_format_explanation(self, sample_data, trained_model) -> None:
        """Test explanation formatting."""
        ratings_df, movies_df = sample_data

        explainer = RecommendationExplainer(trained_model, movies_df, ratings_df)
        explanation = explainer.explain(user_id=1, movie_id=1)
        formatted = explainer.format_explanation(explanation)

        assert isinstance(formatted, str)
        assert len(formatted) > 0

    def test_explain_batch(self, sample_data, trained_model) -> None:
        """Test batch explanation generation."""
        ratings_df, movies_df = sample_data

        explainer = RecommendationExplainer(trained_model, movies_df, ratings_df)
        explanations = explainer.explain_batch(user_id=1, movie_ids=[1, 2, 3])

        assert len(explanations) == 3
        assert all("movie_id" in e for e in explanations)
