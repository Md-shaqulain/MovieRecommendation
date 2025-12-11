"""MovieLens dataset downloader."""
from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Optional

import requests
from tqdm import tqdm

from ..utils.logger import get_logger

logger = get_logger(__name__)

MOVIELENS_URLS = {
    "ml-100k": "https://files.grouplens.org/datasets/movielens/ml-100k.zip",
    "ml-1m": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
}


class DataDownloader:
    """Download and extract MovieLens datasets."""

    def __init__(self, data_dir: str = "data") -> None:
        """Initialize downloader."""
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def download(self, dataset: str = "ml-100k", force: bool = False) -> Path:
        """Download MovieLens dataset."""
        if dataset not in MOVIELENS_URLS:
            raise ValueError(f"Unknown dataset: {dataset}. Choose from {list(MOVIELENS_URLS.keys())}")

        dataset_path = self.data_dir / dataset
        if dataset_path.exists() and not force:
            logger.info(f"Dataset {dataset} already exists at {dataset_path}")
            return dataset_path

        url = MOVIELENS_URLS[dataset]
        zip_path = self.data_dir / f"{dataset}.zip"

        logger.info(f"Downloading {dataset} from {url}")
        self._download_file(url, zip_path)

        logger.info(f"Extracting {zip_path}")
        self._extract_zip(zip_path, self.data_dir)

        zip_path.unlink()
        logger.info(f"Dataset ready at {dataset_path}")
        return dataset_path

    def _download_file(self, url: str, dest: Path) -> None:
        """Download file with progress bar."""
        response = requests.get(url, stream=True)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))
        block_size = 8192

        with open(dest, "wb") as f:
            with tqdm(total=total_size, unit="B", unit_scale=True, desc="Downloading") as pbar:
                for chunk in response.iter_content(chunk_size=block_size):
                    f.write(chunk)
                    pbar.update(len(chunk))

    def _extract_zip(self, zip_path: Path, dest: Path) -> None:
        """Extract zip file."""
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(dest)

    def check_dataset(self, dataset: str = "ml-100k") -> bool:
        """Check if dataset exists."""
        dataset_path = self.data_dir / dataset
        return dataset_path.exists()
