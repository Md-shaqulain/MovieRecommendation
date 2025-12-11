"""Model evaluation module."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd

from ..recommenders.base import BaseRecommender
from ..utils.config import Config
from ..utils.logger import get_logger
from .metrics import MetricsCalculator

logger = get_logger(__name__)


class ModelEvaluator:
    """Evaluate recommendation models."""

    def __init__(self, relevance_threshold: float = 3.5) -> None:
        """Initialize evaluator."""
        self.relevance_threshold = relevance_threshold
        self.config = Config()
        self.metrics = MetricsCalculator()

    def evaluate(
        self,
        model: BaseRecommender,
        test_data: pd.DataFrame,
        k_values: List[int] = [5, 10, 20],
    ) -> Dict[str, Any]:
        """Run full evaluation on a model."""
        logger.info(f"Evaluating model: {model.name}")

        results: Dict[str, Any] = {
            "model_name": model.name,
            "timestamp": datetime.now().isoformat(),
            "rating_metrics": {},
            "ranking_metrics": {},
            "beyond_accuracy_metrics": {},
        }

        rating_results = self._evaluate_rating_prediction(model, test_data)
        results["rating_metrics"] = rating_results

        ranking_results = self._evaluate_ranking(model, test_data, k_values)
        results["ranking_metrics"] = ranking_results

        beyond_results = self._evaluate_beyond_accuracy(model, test_data)
        results["beyond_accuracy_metrics"] = beyond_results

        logger.info(f"Evaluation complete for {model.name}")
        return results

    def _evaluate_rating_prediction(
        self,
        model: BaseRecommender,
        test_data: pd.DataFrame,
    ) -> Dict[str, float]:
        """Evaluate rating prediction accuracy."""
        logger.info("Evaluating rating prediction")

        y_true = []
        y_pred = []

        for _, row in test_data.iterrows():
            try:
                pred = model.predict(row["user_id"], row["movie_id"])
                y_true.append(row["rating"])
                y_pred.append(pred)
            except Exception:
                continue

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        return {
            "rmse": self.metrics.rmse(y_true, y_pred),
            "mae": self.metrics.mae(y_true, y_pred),
            "n_predictions": len(y_true),
        }

    def _evaluate_ranking(
        self,
        model: BaseRecommender,
        test_data: pd.DataFrame,
        k_values: List[int],
    ) -> Dict[str, Any]:
        """Evaluate ranking quality."""
        logger.info("Evaluating ranking metrics")

        user_relevant = self._get_relevant_items(test_data)
        user_recommendations: Dict[int, List[int]] = {}

        max_k = max(k_values)
        users = list(user_relevant.keys())

        for user_id in users:
            try:
                recs = model.recommend(user_id, n=max_k, exclude_seen=True)
                user_recommendations[user_id] = [r[0] for r in recs]
            except Exception:
                user_recommendations[user_id] = []

        results: Dict[str, Any] = {}

        for k in k_values:
            precision_scores = []
            recall_scores = []
            ndcg_scores = []

            for user_id, recommended in user_recommendations.items():
                relevant = user_relevant.get(user_id, set())
                if not relevant:
                    continue

                precision_scores.append(
                    self.metrics.precision_at_k(recommended, relevant, k)
                )
                recall_scores.append(
                    self.metrics.recall_at_k(recommended, relevant, k)
                )
                ndcg_scores.append(
                    self.metrics.ndcg_at_k(recommended, relevant, k)
                )

            results[f"precision@{k}"] = float(np.mean(precision_scores)) if precision_scores else 0.0
            results[f"recall@{k}"] = float(np.mean(recall_scores)) if recall_scores else 0.0
            results[f"ndcg@{k}"] = float(np.mean(ndcg_scores)) if ndcg_scores else 0.0

        results["map@10"] = self.metrics.map_at_k(user_recommendations, user_relevant, 10)

        return results

    def _evaluate_beyond_accuracy(
        self,
        model: BaseRecommender,
        test_data: pd.DataFrame,
    ) -> Dict[str, float]:
        """Evaluate beyond-accuracy metrics."""
        logger.info("Evaluating beyond-accuracy metrics")

        all_items = set(test_data["movie_id"].unique())
        item_popularity = test_data["movie_id"].value_counts().to_dict()
        total_users = test_data["user_id"].nunique()

        users = test_data["user_id"].unique()[:100]
        user_recommendations: Dict[int, List[int]] = {}

        for user_id in users:
            try:
                recs = model.recommend(user_id, n=10, exclude_seen=True)
                user_recommendations[user_id] = [r[0] for r in recs]
            except Exception:
                continue

        coverage = self.metrics.coverage(user_recommendations, all_items)
        novelty = self.metrics.novelty(user_recommendations, item_popularity, total_users)

        return {
            "coverage": coverage,
            "novelty": novelty,
        }

    def _get_relevant_items(self, test_data: pd.DataFrame) -> Dict[int, Set[int]]:
        """Get relevant items for each user based on threshold."""
        relevant = test_data[test_data["rating"] >= self.relevance_threshold]
        user_relevant: Dict[int, Set[int]] = {}

        for user_id, group in relevant.groupby("user_id"):
            user_relevant[user_id] = set(group["movie_id"].tolist())

        return user_relevant

    def save_results(
        self,
        results: Dict[str, Any],
        output_dir: Path,
        format: str = "both",
    ) -> None:
        """Save evaluation results to files."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        model_name = results.get("model_name", "model")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if format in ["json", "both"]:
            json_path = output_dir / f"{model_name}_evaluation_{timestamp}.json"
            with open(json_path, "w") as f:
                json.dump(results, f, indent=2)
            logger.info(f"Results saved to {json_path}")

        if format in ["markdown", "both"]:
            md_path = output_dir / f"{model_name}_evaluation_{timestamp}.md"
            self._write_markdown_report(results, md_path)
            logger.info(f"Report saved to {md_path}")

    def _write_markdown_report(self, results: Dict[str, Any], path: Path) -> None:
        """Write evaluation results as markdown report."""
        with open(path, "w") as f:
            f.write(f"# Evaluation Report: {results.get('model_name', 'Model')}\n\n")
            f.write(f"**Generated:** {results.get('timestamp', 'N/A')}\n\n")

            f.write("## Rating Prediction Metrics\n\n")
            f.write("| Metric | Value |\n")
            f.write("|--------|-------|\n")
            for metric, value in results.get("rating_metrics", {}).items():
                f.write(f"| {metric} | {value:.4f} |\n")

            f.write("\n## Ranking Metrics\n\n")
            f.write("| Metric | Value |\n")
            f.write("|--------|-------|\n")
            for metric, value in results.get("ranking_metrics", {}).items():
                f.write(f"| {metric} | {value:.4f} |\n")

            f.write("\n## Beyond Accuracy Metrics\n\n")
            f.write("| Metric | Value |\n")
            f.write("|--------|-------|\n")
            for metric, value in results.get("beyond_accuracy_metrics", {}).items():
                f.write(f"| {metric} | {value:.4f} |\n")

    def compare_models(
        self,
        results_list: List[Dict[str, Any]],
    ) -> pd.DataFrame:
        """Compare multiple model evaluation results."""
        comparison_data = []

        for results in results_list:
            row = {"model": results.get("model_name", "unknown")}

            for metric, value in results.get("rating_metrics", {}).items():
                if isinstance(value, (int, float)):
                    row[metric] = value

            for metric, value in results.get("ranking_metrics", {}).items():
                if isinstance(value, (int, float)):
                    row[metric] = value

            for metric, value in results.get("beyond_accuracy_metrics", {}).items():
                if isinstance(value, (int, float)):
                    row[metric] = value

            comparison_data.append(row)

        return pd.DataFrame(comparison_data)
