"""CLI for movie recommendations."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import click
import pandas as pd

from .explainability import RecommendationExplainer
from .recommenders import HybridRecommender, SVDRecommender, ContentBasedRecommender
from .utils.config import Config
from .utils.logger import setup_logger


@click.group()
@click.option("--config", "-c", type=str, default=None, help="Path to config file")
@click.pass_context
def cli(ctx: click.Context, config: Optional[str]) -> None:
    """Movie Recommendation System CLI."""
    ctx.ensure_object(dict)

    if config:
        Config.reset()
        ctx.obj["config"] = Config(config)
    else:
        ctx.obj["config"] = Config()

    cfg = ctx.obj["config"]
    ctx.obj["logger"] = setup_logger(
        "recommender",
        level=cfg.get("logging.level", "INFO"),
    )


@cli.command()
@click.argument("user_id", type=int)
@click.option("--top-k", "-k", default=10, help="Number of recommendations")
@click.option("--model", "-m", default="hybrid", help="Model type: hybrid, cf, content")
@click.pass_context
def recommend(ctx: click.Context, user_id: int, top_k: int, model: str) -> None:
    """Generate recommendations for a user."""
    config = ctx.obj["config"]
    logger = ctx.obj["logger"]

    models_dir = Path(config.get("models.save_dir", "models"))
    movies_df_path = models_dir / "movies_df.pkl"

    if not movies_df_path.exists():
        click.echo("Error: Models not found. Run 'train' first.", err=True)
        sys.exit(1)

    movies_df = pd.read_pickle(movies_df_path)

    model_path = models_dir / f"{_get_model_filename(model)}"
    if not model_path.exists():
        click.echo(f"Error: Model '{model}' not found at {model_path}", err=True)
        sys.exit(1)

    recommender = _load_model(model, model_path)

    try:
        recommendations = recommender.recommend(user_id, n=top_k, exclude_seen=True)
    except Exception as e:
        click.echo(f"Error generating recommendations: {e}", err=True)
        sys.exit(1)

    click.echo(f"\nTop {top_k} Recommendations for User {user_id}:")
    click.echo("-" * 60)

    for rank, (movie_id, score) in enumerate(recommendations, 1):
        movie = movies_df[movies_df["movie_id"] == movie_id]
        if not movie.empty:
            title = movie.iloc[0]["title"]
            genres = movie.iloc[0].get("genres", "N/A")
        else:
            title = f"Movie {movie_id}"
            genres = "N/A"

        click.echo(f"{rank:2}. {title}")
        click.echo(f"    Score: {score:.3f} | Genres: {genres}")


@cli.command()
@click.argument("user_id", type=int)
@click.argument("movie_id", type=int)
@click.pass_context
def explain(ctx: click.Context, user_id: int, movie_id: int) -> None:
    """Explain why a movie is recommended for a user."""
    config = ctx.obj["config"]
    logger = ctx.obj["logger"]

    models_dir = Path(config.get("models.save_dir", "models"))

    movies_df_path = models_dir / "movies_df.pkl"
    ratings_df_path = models_dir / "ratings_df.pkl"
    model_path = models_dir / "hybrid_model.joblib"

    if not all(p.exists() for p in [movies_df_path, ratings_df_path, model_path]):
        click.echo("Error: Required files not found. Run 'train' first.", err=True)
        sys.exit(1)

    movies_df = pd.read_pickle(movies_df_path)
    ratings_df = pd.read_pickle(ratings_df_path)
    model = HybridRecommender.load(model_path)

    explainer = RecommendationExplainer(model, movies_df, ratings_df)

    try:
        explanation = explainer.explain(user_id, movie_id)
        formatted = explainer.format_explanation(explanation)
        click.echo(f"\nExplanation for User {user_id} - Movie {movie_id}:")
        click.echo("=" * 60)
        click.echo(formatted)
    except Exception as e:
        click.echo(f"Error generating explanation: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option("--model", "-m", default="hybrid", help="Model type to train")
@click.option("--tune", is_flag=True, help="Enable hyperparameter tuning")
@click.pass_context
def train(ctx: click.Context, model: str, tune: bool) -> None:
    """Train recommendation models."""
    from .train import train as train_models

    click.echo(f"Training {model} model...")
    train_models(model_type=model, tune_hyperparameters=tune)
    click.echo("Training complete!")


@cli.command()
@click.option("--model", "-m", default="hybrid", help="Model type to evaluate")
@click.pass_context
def evaluate(ctx: click.Context, model: str) -> None:
    """Evaluate recommendation models."""
    from .evaluate import evaluate as evaluate_models

    click.echo(f"Evaluating {model} model...")
    evaluate_models(model_type=model)
    click.echo("Evaluation complete!")


@cli.command()
@click.argument("user_id", type=int)
@click.option("--limit", "-l", default=20, help="Number of ratings to show")
@click.pass_context
def history(ctx: click.Context, user_id: int, limit: int) -> None:
    """Show user's rating history."""
    config = ctx.obj["config"]
    models_dir = Path(config.get("models.save_dir", "models"))

    ratings_df_path = models_dir / "ratings_df.pkl"
    movies_df_path = models_dir / "movies_df.pkl"

    if not ratings_df_path.exists():
        click.echo("Error: Data not found. Run 'train' first.", err=True)
        sys.exit(1)

    ratings_df = pd.read_pickle(ratings_df_path)
    movies_df = pd.read_pickle(movies_df_path)

    user_ratings = ratings_df[ratings_df["user_id"] == user_id]
    if user_ratings.empty:
        click.echo(f"No ratings found for user {user_id}")
        return

    user_ratings = user_ratings.merge(
        movies_df[["movie_id", "title", "genres"]], on="movie_id"
    )
    user_ratings = user_ratings.sort_values("rating", ascending=False).head(limit)

    click.echo(f"\nRating History for User {user_id} (Top {limit}):")
    click.echo("-" * 60)

    for _, row in user_ratings.iterrows():
        click.echo(f"★ {row['rating']:.1f} | {row['title']}")
        click.echo(f"       Genres: {row['genres']}")


@cli.command()
@click.argument("movie_id", type=int)
@click.option("--top-k", "-k", default=10, help="Number of similar movies")
@click.pass_context
def similar(ctx: click.Context, movie_id: int, top_k: int) -> None:
    """Find similar movies."""
    config = ctx.obj["config"]
    models_dir = Path(config.get("models.save_dir", "models"))

    content_path = models_dir / "content_model.joblib"
    movies_df_path = models_dir / "movies_df.pkl"

    if not content_path.exists():
        click.echo("Error: Content model not found. Run 'train' first.", err=True)
        sys.exit(1)

    content_model = ContentBasedRecommender.load(content_path)
    movies_df = pd.read_pickle(movies_df_path)

    target_movie = movies_df[movies_df["movie_id"] == movie_id]
    if target_movie.empty:
        click.echo(f"Movie {movie_id} not found")
        return

    click.echo(f"\nMovies similar to: {target_movie.iloc[0]['title']}")
    click.echo("-" * 60)

    similar_movies = content_model.get_similar_movies(movie_id, n=top_k)

    for rank, (mid, similarity) in enumerate(similar_movies, 1):
        movie = movies_df[movies_df["movie_id"] == mid]
        if not movie.empty:
            title = movie.iloc[0]["title"]
            genres = movie.iloc[0].get("genres", "N/A")
            click.echo(f"{rank:2}. {title}")
            click.echo(f"    Similarity: {similarity:.3f} | Genres: {genres}")


def _get_model_filename(model_type: str) -> str:
    """Get model filename from type."""
    mapping = {
        "hybrid": "hybrid_model.joblib",
        "cf": "cf_model.joblib",
        "collaborative": "cf_model.joblib",
        "content": "content_model.joblib",
        "cb": "content_model.joblib",
    }
    return mapping.get(model_type, "hybrid_model.joblib")


def _load_model(model_type: str, path: Path):
    """Load model from path."""
    if model_type in ["hybrid"]:
        return HybridRecommender.load(path)
    elif model_type in ["cf", "collaborative"]:
        return SVDRecommender.load(path)
    elif model_type in ["content", "cb"]:
        return ContentBasedRecommender.load(path)
    return HybridRecommender.load(path)


def main() -> None:
    """Main entry point."""
    cli(obj={})


if __name__ == "__main__":
    main()
