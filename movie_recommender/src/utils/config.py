"""Configuration management module."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


class Config:
    """Configuration manager for the recommendation system."""

    _instance: Optional[Config] = None
    _config: Dict[str, Any] = {}

    def __new__(cls, config_path: Optional[str] = None) -> Config:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_config(config_path)
        return cls._instance

    def _load_config(self, config_path: Optional[str] = None) -> None:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = os.environ.get(
                "RECOMMENDER_CONFIG",
                str(Path(__file__).parent.parent.parent / "config" / "config.yaml"),
            )

        with open(config_path, "r") as f:
            self._config = yaml.safe_load(f)

    @classmethod
    def reset(cls) -> None:
        """Reset singleton instance."""
        cls._instance = None
        cls._config = {}

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation."""
        keys = key.split(".")
        value = self._config
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
            else:
                return default
            if value is None:
                return default
        return value

    def __getitem__(self, key: str) -> Any:
        """Get configuration value."""
        return self.get(key)

    @property
    def data(self) -> Dict[str, Any]:
        """Get data configuration."""
        return self._config.get("data", {})

    @property
    def collaborative(self) -> Dict[str, Any]:
        """Get collaborative filtering configuration."""
        return self._config.get("collaborative_filtering", {})

    @property
    def content_based(self) -> Dict[str, Any]:
        """Get content-based filtering configuration."""
        return self._config.get("content_based", {})

    @property
    def hybrid(self) -> Dict[str, Any]:
        """Get hybrid model configuration."""
        return self._config.get("hybrid", {})

    @property
    def evaluation(self) -> Dict[str, Any]:
        """Get evaluation configuration."""
        return self._config.get("evaluation", {})

    @property
    def explainability(self) -> Dict[str, Any]:
        """Get explainability configuration."""
        return self._config.get("explainability", {})

    @property
    def models_dir(self) -> Path:
        """Get models directory path."""
        return Path(self._config.get("models", {}).get("save_dir", "models"))
