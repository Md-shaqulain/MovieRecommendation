"""Hyperparameter tuning with Optuna."""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import optuna
import pandas as pd
from surprise import SVD, Dataset, Reader, accuracy
from surprise.model_selection import cross_validate

from ...utils.config import Config
from ...utils.logger import get_logger

logger = get_logger(__name__)


class OptunaTuner:
    """Hyperparameter tuning using Optuna."""

    def __init__(self, n_trials: int = 50, cv: int = 3) -> None:
        """Initialize tuner."""
        self.n_trials = n_trials
        self.cv = cv
        self.config = Config()
        self.best_params: Dict[str, Any] = {}
        self.study: Optional[optuna.Study] = None

    def tune(
        self,
        train_data: pd.DataFrame,
        metric: str = "rmse",
    ) -> Dict[str, Any]:
        """Run hyperparameter optimization."""
        logger.info(f"Starting Optuna tuning with {self.n_trials} trials")

        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            train_data[["user_id", "movie_id", "rating"]], reader
        )

        def objective(trial: optuna.Trial) -> float:
            n_factors = trial.suggest_int("n_factors", 20, 200)
            n_epochs = trial.suggest_int("n_epochs", 10, 50)
            lr_all = trial.suggest_float("lr_all", 0.001, 0.02, log=True)
            reg_all = trial.suggest_float("reg_all", 0.005, 0.1, log=True)

            model = SVD(
                n_factors=n_factors,
                n_epochs=n_epochs,
                lr_all=lr_all,
                reg_all=reg_all,
                random_state=42,
            )

            cv_results = cross_validate(
                model, data, measures=[metric.upper()], cv=self.cv, verbose=False
            )

            return np.mean(cv_results[f"test_{metric}"])

        self.study = optuna.create_study(direction="minimize")
        self.study.optimize(
            objective,
            n_trials=self.n_trials,
            show_progress_bar=True,
        )

        self.best_params = self.study.best_params
        logger.info(f"Best parameters: {self.best_params}")
        logger.info(f"Best {metric}: {self.study.best_value:.4f}")

        return {
            "best_params": self.best_params,
            "best_score": self.study.best_value,
            "n_trials": self.n_trials,
        }

    def get_optimization_history(self) -> pd.DataFrame:
        """Get optimization history as DataFrame."""
        if self.study is None:
            return pd.DataFrame()

        trials_data = []
        for trial in self.study.trials:
            row = {"trial": trial.number, "value": trial.value}
            row.update(trial.params)
            trials_data.append(row)

        return pd.DataFrame(trials_data)
