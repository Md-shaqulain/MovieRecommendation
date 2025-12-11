"""Training script for recommendation models."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from .data_processing import DataDownloader, DataPreprocessor, DataSplitter
from .recommenders import SVDRecommender, ContentBasedRecommender, HybridRecommender
from .utils.config import Config
from .utils.logger import setup_logger, get_logger


def train(
    model_type: str = "hybrid",
    tune_hyperparameters: bool = False,
    config_path: Optional[str] = None,
) -> None:
    """Train recommendation model."""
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
    logger.info(f"Starting training for model type: {model_type}")

    data_dir = Path(config.get("data.data_dir", "data"))
    dataset = config.get("data.dataset", "ml-100k")

    downloader = DataDownloader(str(data_dir))
    if not downloader.check_dataset(dataset):
        logger.info(f"Downloading {dataset} dataset")
        downloader.download(dataset)

    data_path = data_dir / dataset
    preprocessor = DataPreprocessor(data_path, dataset)
    preprocessor.load_data()
    preprocessor.preprocess()

    splitter = DataSplitter()
    train_df, val_df, test_df = splitter.split(
        preprocessor.ratings_df,
        test_size=config.get("data.test_size", 0.2),
        val_size=config.get("data.val_size", 0.1),
        time_based=config.get("data.time_based_split", True),
    )

    models_dir = Path(config.get("models.save_dir", "models"))
    models_dir.mkdir(parents=True, exist_ok=True)

    if model_type in ["collaborative", "cf", "all"]:
        logger.info("Training collaborative filtering model")
        cf_model = SVDRecommender(
            n_factors=config.get("collaborative_filtering.n_factors", 100),
            n_epochs=config.get("collaborative_filtering.n_epochs", 20),
            lr_all=config.get("collaborative_filtering.lr_all", 0.005),
            reg_all=config.get("collaborative_filtering.reg_all", 0.02),
        )

        if tune_hyperparameters and config.get("collaborative_filtering.hyperparameter_tuning.enabled", False):
            logger.info("Tuning hyperparameters for CF model")
            param_ranges = config.get("collaborative_filtering.hyperparameter_tuning.param_ranges", {})
            cf_model.tune_hyperparameters(train_df, param_grid=param_ranges)

        cf_model.fit(train_df)
        cf_model.save(models_dir / "cf_model.joblib")
        logger.info("Collaborative filtering model saved")

    if model_type in ["content", "cb", "all"]:
        logger.info("Training content-based model")
        content_model = ContentBasedRecommender(
            max_features=config.get("content_based.tfidf.max_features", 5000),
            ngram_range=tuple(config.get("content_based.tfidf.ngram_range", [1, 2])),
            min_df=config.get("content_based.tfidf.min_df", 2),
            max_df=config.get("content_based.tfidf.max_df", 0.95),
        )
        content_model.fit(train_df, movies_df=preprocessor.movies_df)
        content_model.save(models_dir / "content_model.joblib")
        logger.info("Content-based model saved")

    if model_type in ["hybrid", "all"]:
        logger.info("Training hybrid model")

        cf_model_path = models_dir / "cf_model.joblib"
        content_model_path = models_dir / "content_model.joblib"

        if cf_model_path.exists():
            cf_model = SVDRecommender.load(cf_model_path)
        else:
            cf_model = SVDRecommender()
            cf_model.fit(train_df)

        if content_model_path.exists():
            content_model = ContentBasedRecommender.load(content_model_path)
        else:
            content_model = ContentBasedRecommender()
            content_model.fit(train_df, movies_df=preprocessor.movies_df)

        hybrid_model = HybridRecommender(
            cf_weight=config.get("hybrid.weights.collaborative", 0.6),
            content_weight=config.get("hybrid.weights.content", 0.4),
            method=config.get("hybrid.method", "weighted"),
        )
        hybrid_model.fit(
            train_df,
            movies_df=preprocessor.movies_df,
            cf_model=cf_model,
            content_model=content_model,
        )
        hybrid_model.save(models_dir / "hybrid_model.joblib")
        logger.info("Hybrid model saved")

    preprocessor.movies_df.to_pickle(models_dir / "movies_df.pkl")
    preprocessor.ratings_df.to_pickle(models_dir / "ratings_df.pkl")
    test_df.to_pickle(models_dir / "test_df.pkl")

    logger.info("Training complete!")


def main() -> None:
    """Main entry point for training."""
    parser = argparse.ArgumentParser(description="Train recommendation models")
    parser.add_argument(
        "--model",
        type=str,
        default="hybrid",
        choices=["collaborative", "cf", "content", "cb", "hybrid", "all"],
        help="Model type to train",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Enable hyperparameter tuning",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config file",
    )

    args = parser.parse_args()
    train(model_type=args.model, tune_hyperparameters=args.tune, config_path=args.config)


if __name__ == "__main__":
    main()
