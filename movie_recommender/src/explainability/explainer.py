"""Recommendation explainability module."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ..recommenders.base import BaseRecommender
from ..recommenders.collaborative.svd import SVDRecommender
from ..recommenders.content.tfidf import ContentBasedRecommender
from ..recommenders.hybrid.weighted import HybridRecommender
from ..utils.config import Config
from ..utils.logger import get_logger

logger = get_logger(__name__)


class RecommendationExplainer:
    """Generate explanations for recommendations."""

    def __init__(
        self,
        model: BaseRecommender,
        movies_df: pd.DataFrame,
        ratings_df: pd.DataFrame,
    ) -> None:
        """Initialize explainer."""
        self.model = model
        self.movies_df = movies_df
        self.ratings_df = ratings_df
        self.config = Config()

    def explain(
        self,
        user_id: int,
        movie_id: int,
        top_features: int = 5,
    ) -> Dict[str, Any]:
        """Generate explanation for a recommendation."""
        explanation: Dict[str, Any] = {
            "user_id": user_id,
            "movie_id": movie_id,
            "movie_info": self._get_movie_info(movie_id),
            "score_breakdown": {},
            "genre_analysis": {},
            "similar_movies_watched": [],
            "reasoning": [],
        }

        explanation["score_breakdown"] = self._get_score_breakdown(user_id, movie_id)
        explanation["genre_analysis"] = self._analyze_genres(user_id, movie_id)
        explanation["similar_movies_watched"] = self._find_similar_watched(user_id, movie_id)
        explanation["reasoning"] = self._generate_reasoning(explanation)

        return explanation

    def _get_movie_info(self, movie_id: int) -> Dict[str, Any]:
        """Get movie information."""
        movie = self.movies_df[self.movies_df["movie_id"] == movie_id]
        if movie.empty:
            return {"movie_id": movie_id, "title": "Unknown"}

        movie_row = movie.iloc[0]
        return {
            "movie_id": movie_id,
            "title": movie_row.get("title", "Unknown"),
            "genres": movie_row.get("genres", "Unknown"),
            "avg_rating": movie_row.get("avg_rating", 0),
            "popularity": movie_row.get("popularity", 0),
        }

    def _get_score_breakdown(
        self,
        user_id: int,
        movie_id: int,
    ) -> Dict[str, float]:
        """Get score breakdown from model components."""
        if isinstance(self.model, HybridRecommender):
            return self.model.get_score_breakdown(user_id, movie_id)

        try:
            score = self.model.predict(user_id, movie_id)
            return {"final_score": score}
        except Exception:
            return {}

    def _analyze_genres(
        self,
        user_id: int,
        movie_id: int,
    ) -> Dict[str, Any]:
        """Analyze genre preferences and match."""
        movie = self.movies_df[self.movies_df["movie_id"] == movie_id]
        if movie.empty:
            return {}

        movie_genres = set(movie.iloc[0].get("genres", "").split("|"))

        user_ratings = self.ratings_df[self.ratings_df["user_id"] == user_id]
        user_movies = user_ratings.merge(
            self.movies_df[["movie_id", "genres"]], on="movie_id"
        )

        genre_ratings: Dict[str, List[float]] = {}
        for _, row in user_movies.iterrows():
            genres = row.get("genres", "").split("|")
            for genre in genres:
                if genre:
                    if genre not in genre_ratings:
                        genre_ratings[genre] = []
                    genre_ratings[genre].append(row["rating"])

        genre_preferences = {
            genre: {
                "avg_rating": np.mean(ratings),
                "count": len(ratings),
            }
            for genre, ratings in genre_ratings.items()
        }

        matching_genres = movie_genres & set(genre_preferences.keys())
        match_score = 0.0
        if matching_genres:
            match_scores = [
                genre_preferences[g]["avg_rating"] for g in matching_genres
            ]
            match_score = np.mean(match_scores)

        return {
            "movie_genres": list(movie_genres),
            "user_genre_preferences": genre_preferences,
            "matching_genres": list(matching_genres),
            "genre_match_score": match_score,
        }

    def _find_similar_watched(
        self,
        user_id: int,
        movie_id: int,
        top_n: int = 5,
    ) -> List[Dict[str, Any]]:
        """Find similar movies the user has watched."""
        similar_movies = []

        if isinstance(self.model, HybridRecommender) and self.model.content_model:
            similar = self.model.content_model.get_similar_movies(movie_id, n=50)
        elif isinstance(self.model, ContentBasedRecommender):
            similar = self.model.get_similar_movies(movie_id, n=50)
        else:
            return []

        user_ratings = self.ratings_df[self.ratings_df["user_id"] == user_id]
        user_movie_ids = set(user_ratings["movie_id"].tolist())

        for sim_movie_id, similarity in similar:
            if sim_movie_id in user_movie_ids:
                user_rating = user_ratings[
                    user_ratings["movie_id"] == sim_movie_id
                ]["rating"].values[0]

                movie_info = self._get_movie_info(sim_movie_id)
                similar_movies.append({
                    "movie_id": sim_movie_id,
                    "title": movie_info.get("title", "Unknown"),
                    "similarity": similarity,
                    "user_rating": user_rating,
                })

                if len(similar_movies) >= top_n:
                    break

        return similar_movies

    def _generate_reasoning(self, explanation: Dict[str, Any]) -> List[str]:
        """Generate human-readable reasoning."""
        reasons = []

        movie_info = explanation.get("movie_info", {})
        title = movie_info.get("title", "This movie")

        score_breakdown = explanation.get("score_breakdown", {})
        if "cf_score" in score_breakdown:
            cf_score = score_breakdown["cf_score"]
            if cf_score >= 4.0:
                reasons.append(
                    f"Users with similar taste rated movies like this highly (CF score: {cf_score:.2f})"
                )
            elif cf_score >= 3.0:
                reasons.append(
                    f"Users with similar preferences moderately enjoyed similar movies (CF score: {cf_score:.2f})"
                )

        if "content_score" in score_breakdown:
            content_score = score_breakdown["content_score"]
            if content_score >= 4.0:
                reasons.append(
                    f"This movie's content closely matches your preferences (Content score: {content_score:.2f})"
                )

        genre_analysis = explanation.get("genre_analysis", {})
        matching_genres = genre_analysis.get("matching_genres", [])
        if matching_genres:
            genre_str = ", ".join(matching_genres[:3])
            reasons.append(f"You've enjoyed {genre_str} movies in the past")

        similar_watched = explanation.get("similar_movies_watched", [])
        if similar_watched:
            top_similar = similar_watched[0]
            if top_similar.get("user_rating", 0) >= 4:
                reasons.append(
                    f"Similar to '{top_similar['title']}' which you rated {top_similar['user_rating']}"
                )

        if not reasons:
            reasons.append("This recommendation is based on your overall viewing patterns")

        return reasons

    def explain_batch(
        self,
        user_id: int,
        movie_ids: List[int],
    ) -> List[Dict[str, Any]]:
        """Generate explanations for multiple recommendations."""
        return [self.explain(user_id, mid) for mid in movie_ids]

    def format_explanation(self, explanation: Dict[str, Any]) -> str:
        """Format explanation as readable text."""
        lines = []

        movie_info = explanation.get("movie_info", {})
        lines.append(f"Movie: {movie_info.get('title', 'Unknown')}")
        lines.append(f"Genres: {movie_info.get('genres', 'N/A')}")
        lines.append("")

        score_breakdown = explanation.get("score_breakdown", {})
        if score_breakdown:
            lines.append("Score Breakdown:")
            for key, value in score_breakdown.items():
                lines.append(f"  - {key}: {value:.3f}")
            lines.append("")

        genre_analysis = explanation.get("genre_analysis", {})
        matching = genre_analysis.get("matching_genres", [])
        if matching:
            lines.append(f"Matching Genres: {', '.join(matching)}")
            lines.append(f"Genre Match Score: {genre_analysis.get('genre_match_score', 0):.2f}")
            lines.append("")

        similar = explanation.get("similar_movies_watched", [])
        if similar:
            lines.append("Similar Movies You've Watched:")
            for movie in similar[:3]:
                lines.append(
                    f"  - {movie['title']} (Your rating: {movie['user_rating']}, Similarity: {movie['similarity']:.2f})"
                )
            lines.append("")

        reasons = explanation.get("reasoning", [])
        if reasons:
            lines.append("Why This Recommendation:")
            for reason in reasons:
                lines.append(f"  • {reason}")

        return "\n".join(lines)
