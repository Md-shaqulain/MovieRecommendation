"""Recommender modules."""
from .base import BaseRecommender
from .collaborative.svd import SVDRecommender
from .content.tfidf import ContentBasedRecommender
from .hybrid.weighted import HybridRecommender

__all__ = [
    "BaseRecommender",
    "SVDRecommender",
    "ContentBasedRecommender",
    "HybridRecommender",
]
