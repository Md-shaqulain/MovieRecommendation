"""Tests for evaluation metrics."""
import numpy as np
import pytest

from src.evaluation.metrics import MetricsCalculator


class TestMetricsCalculator:
    """Test suite for MetricsCalculator."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        self.metrics = MetricsCalculator()

    def test_rmse(self) -> None:
        """Test RMSE calculation."""
        y_true = np.array([3.0, 4.0, 5.0, 2.0])
        y_pred = np.array([3.5, 3.5, 4.5, 2.5])

        rmse = self.metrics.rmse(y_true, y_pred)
        assert rmse == pytest.approx(0.5, rel=1e-3)

    def test_mae(self) -> None:
        """Test MAE calculation."""
        y_true = np.array([3.0, 4.0, 5.0, 2.0])
        y_pred = np.array([3.5, 3.5, 4.5, 2.5])

        mae = self.metrics.mae(y_true, y_pred)
        assert mae == pytest.approx(0.5, rel=1e-3)

    def test_precision_at_k(self) -> None:
        """Test Precision@K calculation."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {1, 3, 5, 7, 9}

        precision = self.metrics.precision_at_k(recommended, relevant, k=5)
        assert precision == pytest.approx(0.6, rel=1e-3)

        precision_3 = self.metrics.precision_at_k(recommended, relevant, k=3)
        assert precision_3 == pytest.approx(2 / 3, rel=1e-3)

    def test_recall_at_k(self) -> None:
        """Test Recall@K calculation."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {1, 3, 5, 7, 9}

        recall = self.metrics.recall_at_k(recommended, relevant, k=5)
        assert recall == pytest.approx(0.6, rel=1e-3)

    def test_recall_empty_relevant(self) -> None:
        """Test Recall@K with empty relevant set."""
        recommended = [1, 2, 3]
        relevant: set = set()

        recall = self.metrics.recall_at_k(recommended, relevant, k=3)
        assert recall == 0.0

    def test_ndcg_at_k(self) -> None:
        """Test NDCG@K calculation."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {1, 3}

        ndcg = self.metrics.ndcg_at_k(recommended, relevant, k=5)
        assert 0 <= ndcg <= 1

        perfect_recommended = [1, 3, 2, 4, 5]
        perfect_ndcg = self.metrics.ndcg_at_k(perfect_recommended, relevant, k=5)
        assert perfect_ndcg == pytest.approx(1.0, rel=1e-3)

    def test_coverage(self) -> None:
        """Test coverage calculation."""
        recommendations = {
            1: [1, 2, 3],
            2: [2, 3, 4],
            3: [1, 4, 5],
        }
        all_items = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}

        coverage = self.metrics.coverage(recommendations, all_items)
        assert coverage == pytest.approx(0.5, rel=1e-3)

    def test_average_precision(self) -> None:
        """Test Average Precision calculation."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {1, 3, 5}

        ap = self.metrics.average_precision(recommended, relevant)
        expected = (1 / 1 + 2 / 3 + 3 / 5) / 3
        assert ap == pytest.approx(expected, rel=1e-3)

    def test_map_at_k(self) -> None:
        """Test MAP@K calculation."""
        recommendations = {
            1: [1, 2, 3, 4, 5],
            2: [6, 7, 8, 9, 10],
        }
        relevants = {
            1: {1, 3, 5},
            2: {6, 8, 10},
        }

        map_score = self.metrics.map_at_k(recommendations, relevants, k=5)
        assert 0 <= map_score <= 1
