"""Evaluation metrics for recommendation systems."""
from __future__ import annotations

from typing import Dict, List, Set, Tuple

import numpy as np
from collections import defaultdict


class MetricsCalculator:
    """Calculate various recommendation metrics."""

    @staticmethod
    def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Root Mean Squared Error."""
        return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    @staticmethod
    def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Error."""
        return float(np.mean(np.abs(y_true - y_pred)))

    @staticmethod
    def precision_at_k(
        recommended: List[int],
        relevant: Set[int],
        k: int,
    ) -> float:
        """Calculate Precision@K."""
        if k <= 0:
            return 0.0
        recommended_k = recommended[:k]
        if not recommended_k:
            return 0.0
        hits = len(set(recommended_k) & relevant)
        return hits / k

    @staticmethod
    def recall_at_k(
        recommended: List[int],
        relevant: Set[int],
        k: int,
    ) -> float:
        """Calculate Recall@K."""
        if not relevant:
            return 0.0
        recommended_k = recommended[:k]
        hits = len(set(recommended_k) & relevant)
        return hits / len(relevant)

    @staticmethod
    def average_precision(
        recommended: List[int],
        relevant: Set[int],
    ) -> float:
        """Calculate Average Precision."""
        if not relevant:
            return 0.0

        score = 0.0
        hits = 0

        for i, item in enumerate(recommended):
            if item in relevant:
                hits += 1
                score += hits / (i + 1)

        return score / len(relevant) if relevant else 0.0

    @staticmethod
    def map_at_k(
        recommendations: Dict[int, List[int]],
        relevants: Dict[int, Set[int]],
        k: int,
    ) -> float:
        """Calculate Mean Average Precision@K."""
        aps = []
        for user_id, recommended in recommendations.items():
            relevant = relevants.get(user_id, set())
            ap = MetricsCalculator.average_precision(recommended[:k], relevant)
            aps.append(ap)
        return float(np.mean(aps)) if aps else 0.0

    @staticmethod
    def ndcg_at_k(
        recommended: List[int],
        relevant: Set[int],
        k: int,
    ) -> float:
        """Calculate Normalized Discounted Cumulative Gain@K."""
        recommended_k = recommended[:k]

        dcg = 0.0
        for i, item in enumerate(recommended_k):
            if item in relevant:
                dcg += 1.0 / np.log2(i + 2)

        ideal_hits = min(len(relevant), k)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))

        return dcg / idcg if idcg > 0 else 0.0

    @staticmethod
    def coverage(
        recommendations: Dict[int, List[int]],
        all_items: Set[int],
    ) -> float:
        """Calculate catalog coverage."""
        recommended_items = set()
        for items in recommendations.values():
            recommended_items.update(items)
        return len(recommended_items) / len(all_items) if all_items else 0.0

    @staticmethod
    def novelty(
        recommendations: Dict[int, List[int]],
        item_popularity: Dict[int, int],
        total_users: int,
    ) -> float:
        """Calculate novelty (inverse popularity)."""
        novelty_scores = []

        for items in recommendations.values():
            for item in items:
                pop = item_popularity.get(item, 1)
                novelty_scores.append(-np.log2(pop / total_users + 1e-10))

        return float(np.mean(novelty_scores)) if novelty_scores else 0.0

    @staticmethod
    def diversity(
        recommendations: List[int],
        similarity_matrix: np.ndarray,
        item_to_idx: Dict[int, int],
    ) -> float:
        """Calculate intra-list diversity."""
        if len(recommendations) < 2:
            return 0.0

        dissimilarities = []
        for i, item1 in enumerate(recommendations):
            for item2 in recommendations[i + 1 :]:
                if item1 in item_to_idx and item2 in item_to_idx:
                    idx1, idx2 = item_to_idx[item1], item_to_idx[item2]
                    sim = similarity_matrix[idx1, idx2]
                    dissimilarities.append(1 - sim)

        return float(np.mean(dissimilarities)) if dissimilarities else 0.0

    @staticmethod
    def serendipity(
        recommended: List[int],
        expected: Set[int],
        relevant: Set[int],
    ) -> float:
        """Calculate serendipity (unexpected but relevant)."""
        unexpected_relevant = set(recommended) - expected
        unexpected_relevant = unexpected_relevant & relevant
        return len(unexpected_relevant) / len(recommended) if recommended else 0.0
