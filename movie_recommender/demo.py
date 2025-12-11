#!/usr/bin/env python3
"""
Complete Demo Script - Movie Recommendation System
Run this to test all features on your device.
"""
import sys
import os

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path


def print_header(title: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def print_section(title: str) -> None:
    print(f"\n--- {title} ---")


def main():
    print_header("MOVIE RECOMMENDATION SYSTEM - FULL DEMO")
    
    # 1. Data Download & Preprocessing
    print_section("1. DATA LOADING & PREPROCESSING")
    
    from src.data_processing import DataDownloader, DataPreprocessor, DataSplitter
    
    data_dir = Path("data")
    dataset = "ml-100k"
    
    # Download if needed
    downloader = DataDownloader(str(data_dir))
    if not downloader.check_dataset(dataset):
        print("Downloading MovieLens 100K dataset...")
        downloader.download(dataset)
    else:
        print("Dataset already exists.")
    
    # Preprocess
    print("Loading and preprocessing data...")
    preprocessor = DataPreprocessor(data_dir / dataset, dataset)
    preprocessor.load_data()
    preprocessor.preprocess()
    
    print(f"  - Total ratings: {len(preprocessor.ratings_df):,}")
    print(f"  - Users: {preprocessor.ratings_df['user_id'].nunique():,}")
    print(f"  - Movies: {preprocessor.ratings_df['movie_id'].nunique():,}")
    print(f"  - Genres: {preprocessor.get_all_genres()}")
    
    # Split data
    print_section("2. TRAIN/VAL/TEST SPLIT (Time-based)")
    splitter = DataSplitter()
    train_df, val_df, test_df = splitter.split(
        preprocessor.ratings_df,
        test_size=0.2,
        val_size=0.1,
        time_based=True,
    )
    print(f"  - Train: {len(train_df):,} ratings")
    print(f"  - Validation: {len(val_df):,} ratings")
    print(f"  - Test: {len(test_df):,} ratings")
    
    # 2. Train Models
    print_section("3. TRAINING MODELS")
    
    from src.recommenders import SVDRecommender, ContentBasedRecommender, HybridRecommender
    
    # Collaborative Filtering (SVD)
    print("\n[A] Training SVD Collaborative Filtering...")
    cf_model = SVDRecommender(n_factors=100, n_epochs=20)
    cf_model.fit(train_df)
    print(f"    SVD trained with {cf_model.n_factors} latent factors")
    
    # Content-Based (TF-IDF)
    print("\n[B] Training Content-Based (TF-IDF)...")
    content_model = ContentBasedRecommender(max_features=5000)
    content_model.fit(train_df, movies_df=preprocessor.movies_df)
    print(f"    TF-IDF matrix shape: {content_model.tfidf_matrix.shape}")
    
    # Hybrid
    print("\n[C] Training Hybrid Model...")
    hybrid_model = HybridRecommender(cf_weight=0.6, content_weight=0.4, method="weighted")
    hybrid_model.fit(
        train_df,
        movies_df=preprocessor.movies_df,
        cf_model=cf_model,
        content_model=content_model,
    )
    print(f"    Hybrid: CF weight={hybrid_model.cf_weight}, Content weight={hybrid_model.content_weight}")
    
    # 3. Generate Recommendations
    print_section("4. GENERATING RECOMMENDATIONS")
    
    test_user = 1
    print(f"\nTop 10 recommendations for User {test_user}:")
    print("-" * 60)
    
    recommendations = hybrid_model.recommend(test_user, n=10, exclude_seen=True)
    
    for rank, (movie_id, score) in enumerate(recommendations, 1):
        movie = preprocessor.movies_df[preprocessor.movies_df["movie_id"] == movie_id]
        if not movie.empty:
            title = movie.iloc[0]["title"]
            genres = movie.iloc[0]["genres"]
        else:
            title = f"Movie {movie_id}"
            genres = "N/A"
        print(f"  {rank:2}. {title[:45]:<45} Score: {score:.3f}")
        print(f"      Genres: {genres}")
    
    # 4. Explainability
    print_section("5. RECOMMENDATION EXPLAINABILITY")
    
    from src.explainability import RecommendationExplainer
    
    explainer = RecommendationExplainer(hybrid_model, preprocessor.movies_df, preprocessor.ratings_df)
    
    # Explain first recommendation
    movie_to_explain = recommendations[0][0]
    explanation = explainer.explain(test_user, movie_to_explain)
    
    print(f"\nWhy '{explanation['movie_info']['title']}' is recommended:")
    print("-" * 60)
    
    # Score breakdown
    breakdown = explanation["score_breakdown"]
    if breakdown:
        print(f"  CF Score: {breakdown.get('cf_score', 0):.3f}")
        print(f"  Content Score: {breakdown.get('content_score', 0):.3f}")
        print(f"  Final Score: {breakdown.get('final_score', 0):.3f}")
    
    # Matching genres
    matching = explanation["genre_analysis"].get("matching_genres", [])
    if matching:
        print(f"  Matching Genres: {', '.join(matching[:5])}")
    
    # Similar movies watched
    similar = explanation.get("similar_movies_watched", [])
    if similar:
        print(f"  Similar to movies you liked:")
        for s in similar[:3]:
            print(f"    - {s['title']} (Your rating: {s['user_rating']})")
    
    # Reasoning
    print(f"\n  Reasoning:")
    for reason in explanation.get("reasoning", []):
        print(f"    • {reason}")
    
    # 5. Find Similar Movies
    print_section("6. SIMILAR MOVIES")
    
    star_wars_id = 50  # Star Wars (1977)
    star_wars = preprocessor.movies_df[preprocessor.movies_df["movie_id"] == star_wars_id]
    if not star_wars.empty:
        print(f"\nMovies similar to '{star_wars.iloc[0]['title']}':")
        print("-" * 60)
        
        similar_movies = content_model.get_similar_movies(star_wars_id, n=5)
        for rank, (mid, sim) in enumerate(similar_movies, 1):
            movie = preprocessor.movies_df[preprocessor.movies_df["movie_id"] == mid]
            if not movie.empty:
                print(f"  {rank}. {movie.iloc[0]['title']:<40} Similarity: {sim:.3f}")
    
    # 6. Evaluation
    print_section("7. MODEL EVALUATION")
    
    from src.evaluation import ModelEvaluator
    
    evaluator = ModelEvaluator(relevance_threshold=3.5)
    
    print("\nEvaluating models on test set...")
    print("-" * 60)
    
    models = [
        ("SVD (CF)", cf_model),
        ("Content-Based", content_model),
        ("Hybrid", hybrid_model),
    ]
    
    results = []
    for name, model in models:
        result = evaluator.evaluate(model, test_df, k_values=[5, 10])
        results.append((name, result))
        
        rmse = result["rating_metrics"]["rmse"]
        prec10 = result["ranking_metrics"]["precision@10"]
        ndcg10 = result["ranking_metrics"]["ndcg@10"]
        
        print(f"  {name:<15} RMSE: {rmse:.4f}  Prec@10: {prec10:.4f}  NDCG@10: {ndcg10:.4f}")
    
    # 7. User History
    print_section("8. USER RATING HISTORY")
    
    user_history = preprocessor.get_user_history(test_user)
    user_history = user_history.sort_values("rating", ascending=False).head(5)
    
    print(f"\nUser {test_user}'s top-rated movies:")
    print("-" * 60)
    for _, row in user_history.iterrows():
        print(f"  ★ {row['rating']:.1f} | {row['title']}")
    
    # 8. Save Models
    print_section("9. SAVING MODELS")
    
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    cf_model.save(models_dir / "cf_model.joblib")
    content_model.save(models_dir / "content_model.joblib")
    hybrid_model.save(models_dir / "hybrid_model.joblib")
    
    print(f"  Models saved to {models_dir}/")
    print(f"    - cf_model.joblib")
    print(f"    - content_model.joblib")
    print(f"    - hybrid_model.joblib")
    
    # 9. Load and verify
    print_section("10. LOADING & VERIFYING SAVED MODELS")
    
    loaded_hybrid = HybridRecommender.load(models_dir / "hybrid_model.joblib")
    loaded_recs = loaded_hybrid.recommend(test_user, n=3)
    
    print(f"  Loaded model recommendations for User {test_user}:")
    for rank, (mid, score) in enumerate(loaded_recs, 1):
        movie = preprocessor.movies_df[preprocessor.movies_df["movie_id"] == mid]
        title = movie.iloc[0]["title"] if not movie.empty else f"Movie {mid}"
        print(f"    {rank}. {title} (Score: {score:.3f})")
    
    print_header("DEMO COMPLETE - ALL FEATURES WORKING!")
    
    print("""
Summary of tested features:
  ✓ Data downloading (MovieLens 100K)
  ✓ Data preprocessing (missing values, encoding, genre extraction)
  ✓ Time-based train/val/test splitting
  ✓ SVD Collaborative Filtering
  ✓ TF-IDF Content-Based Filtering
  ✓ Hybrid Recommender (weighted ensemble)
  ✓ Top-N Recommendations
  ✓ Recommendation Explainability
  ✓ Similar Movies Search
  ✓ Model Evaluation (RMSE, Precision@K, NDCG@K)
  ✓ User History Retrieval
  ✓ Model Save/Load
    """)


if __name__ == "__main__":
    main()
