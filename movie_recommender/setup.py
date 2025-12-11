"""Setup script for movie recommender."""
from setuptools import setup, find_packages

setup(
    name="movie-recommender",
    version="1.0.0",
    description="Production-ready ML Movie Recommendation System",
    author="ML Team",
    python_requires=">=3.9",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "scikit-surprise>=1.1.3",
        "scipy>=1.11.0",
        "pyyaml>=6.0",
        "click>=8.1.0",
        "tqdm>=4.66.0",
        "joblib>=1.3.0",
        "optuna>=3.4.0",
        "requests>=2.31.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "mypy>=1.5.0",
            "jupyter>=1.0.0",
            "matplotlib>=3.8.0",
            "seaborn>=0.13.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "recommend=src.recommend:main",
        ],
    },
)
