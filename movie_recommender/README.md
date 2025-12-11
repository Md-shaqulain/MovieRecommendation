# Movie Recommendation System

A production-ready, ML-only movie recommendation system featuring collaborative filtering, content-based filtering, and hybrid approaches.

## Features

- **Collaborative Filtering**: SVD-based matrix factorization using Surprise library
- **Content-Based Filtering**: TF-IDF with cosine similarity on movie genres/titles
- **Hybrid Recommender**: Weighted ensemble or meta-learner combining both approaches
- **Comprehensive Evaluation**: RMSE, MAE, Precision@K, Recall@K, NDCG, Coverage, Novelty
- **Explainability**: Human-readable explanations for recommendations
- **CLI Interface**: Easy-to-use command-line tools

## Project Structure

```
movie_recommender/
├── config/
│   └── config.yaml           # Configuration file
├── data/                     # Dataset storage
├── models/                   # Trained models
├── notebooks/
│   └── eda_and_model_comparison.ipynb
├── src/
│   ├── data_processing/      # Data loading & preprocessing
│   ├── recommenders/
│   │   ├── collaborative/    # SVD recommender
│   │   ├── content/          # TF-IDF recommender
│   │   └── hybrid/           # Hybrid recommender
│   ├── evaluation/           # Metrics & evaluation
│   ├── explainability/       # Recommendation explanations
│   ├── utils/                # Config & logging
│   ├── train.py
│   ├── evaluate.py
│   └── recommend.py          # CLI
├── tests/                    # Unit tests
├── requirements.txt
└── pyproject.toml
```

## Installation

```bash
# Clone and navigate to project
cd movie_recommender

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Or with Poetry
poetry install
```

## Quick Start

### 1. Train Models

```bash
# Train all models (downloads MovieLens automatically)
python -m src.recommend train --model all

# Train specific model
python -m src.recommend train --model hybrid

# Train with hyperparameter tuning
python -m src.recommend train --model cf --tune
```

### 2. Generate Recommendations

```bash
# Get top 10 recommendations for user 1
python -m src.recommend recommend 1 --top-k 10

# Use specific model
python -m src.recommend recommend 1 --top-k 10 --model cf
```

### 3. Explain Recommendations

```bash
# Explain why movie 50 is recommended for user 1
python -m src.recommend explain 1 50
```

### 4. Evaluate Models

```bash
# Evaluate all models
python -m src.recommend evaluate --model all

# Evaluate specific model
python -m src.recommend evaluate --model hybrid
```

### 5. Additional Commands

```bash
# View user's rating history
python -m src.recommend history 1 --limit 20

# Find similar movies
python -m src.recommend similar 50 --top-k 10
```

## CLI Reference

| Command | Description |
|---------|-------------|
| `train` | Train recommendation models |
| `evaluate` | Evaluate model performance |
| `recommend <user_id>` | Generate recommendations |
| `explain <user_id> <movie_id>` | Explain a recommendation |
| `history <user_id>` | Show user's rating history |
| `similar <movie_id>` | Find similar movies |

## Configuration

Edit `config/config.yaml` to customize:

```yaml
data:
  dataset: "ml-100k"  # ml-100k or ml-1m
  test_size: 0.2
  time_based_split: true

collaborative_filtering:
  n_factors: 100
  n_epochs: 20
  hyperparameter_tuning:
    enabled: true

hybrid:
  method: "weighted"  # weighted or meta_learner
  weights:
    collaborative: 0.6
    content: 0.4
```

## Model Architecture

### Collaborative Filtering (SVD)
- Matrix factorization using Singular Value Decomposition
- Learns latent factors for users and movies
- Handles implicit feedback through bias terms

### Content-Based Filtering
- TF-IDF vectorization of movie genres and titles
- Cosine similarity for movie-movie relationships
- User profiles built from weighted rating history

### Hybrid Model
- **Weighted**: Linear combination of CF and content scores
- **Meta-Learner**: Gradient boosting on features from both models

## Evaluation Metrics

| Metric | Description |
|--------|-------------|
| RMSE | Root Mean Squared Error |
| MAE | Mean Absolute Error |
| Precision@K | Relevant items in top-K |
| Recall@K | Coverage of relevant items |
| NDCG@K | Normalized Discounted Cumulative Gain |
| Coverage | Catalog coverage |
| Novelty | Inverse popularity |

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## Notebooks

The `notebooks/eda_and_model_comparison.ipynb` provides:
- Exploratory data analysis
- Rating distributions
- Genre analysis
- Model training and comparison
- Visualization of results

## License

MIT License
