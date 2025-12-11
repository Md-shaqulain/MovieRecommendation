"""Evaluation script for recommendation models."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd

from .evaluation import ModelEvaluator
from .recommenders import SVDRecommender, ContentBasedRecommender, HybridRecommender
from .utils.config import Config
from .utils.logger import setup_logger, get_logger


def evaluate(
    model_type: str = "hybrid",
    config_path: Optional[str] = None,
) -> None:
    """Evaluate recommendation model."""
    if config_path:
        Config.reset()
        config = Config(config_path)
    else:
        config = Config()

    logger = setup_logger(
        "recommender",
        level=config.get("logging.level", "INFO"),
        log_file=config.get("logging.file"),
    )
    logger.info(f"Starting evaluation for model type: {model_type}")

    models_dir = Path(config.get("models.save_dir", "models"))

    test_df_path = models_dir / "test_df.pkl"
    if not test_df_path.exists():
        logger.error("Test data not found. Run training first.")
        return

    test_df = pd.read_pickle(test_df_path)

    evaluator = ModelEvaluator(
        relevance_threshold=config.get("evaluation.relevance_threshold", 3.5)
    )
    k_values = config.get("evaluation.k_values", [5, 10, 20])

    results_list = []

    if model_type in ["collaborative", "cf", "all"]:
        cf_path = models_dir / "cf_model.joblib"
        if cf_path.exists():
            logger.info("Evaluating collaborative filtering model")
            cf_model = SVDRecommender.load(cf_path)
            cf_results = evaluator.evaluate(cf_model, test_df, k_values)
            results_list.append(cf_results)
            evaluator.save_results(cf_results, models_dir / "evaluation")
        else:
            logger.warning("CF model not found")

    if model_type in ["content", "cb", "all"]:
        content_path = models_dir / "content_model.joblib"
        if content_path.exists():
            logger.info("Evaluating content-based model")
            content_model = ContentBasedRecommender.load(content_path)
            content_results = evaluator.evaluate(content_model, test_df, k_values)
            results_list.append(content_results)
            evaluator.save_results(content_results, models_dir / "evaluation")
        else:
            logger.warning("Content model not found")

    if model_type in ["hybrid", "all"]:
        hybrid_path = models_dir / "hybrid_model.joblib"
        if hybrid_path.exists():
            logger.info("Evaluating hybrid model")
            hybrid_model = HybridRecommender.load(hybrid_path)
            hybrid_results = evaluator.evaluate(hybrid_model, test_df, k_values)
            results_list.append(hybrid_results)
            evaluator.save_results(hybrid_results, models_dir / "evaluation")
        else:
            logger.warning("Hybrid model not found")

    if len(results_list) > 1:
        comparison_df = evaluator.compare_models(results_list)
        comparison_path = models_dir / "evaluation" / "model_comparison.csv"
        comparison_df.to_csv(comparison_path, index=False)
        logger.info(f"Model comparison saved to {comparison_path}")
        print("\nModel Comparison:")
        print(comparison_df.to_string(index=False))

    logger.info("Evaluation complete!")


def main() -> None:
    """Main entry point for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate recommendation models")
    parser.add_argument(
        "--model",
        type=str,
        default="hybrid",
        choices=["collaborative", "cf", "content", "cb", "hybrid", "all"],
        help="Model type to evaluate",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config file",
    )

    args = parser.parse_args()
    evaluate(model_type=args.model, config_path=args.config)


if __name__ == "__main__":
    main()
