#!/usr/bin/env python3
"""
CineMatch AI - Premium Movie Recommendation System
Flask REST API with stunning UI and Movie Posters
"""
import sys
import os
import re
import json
import urllib.request
import urllib.parse
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, jsonify, request, render_template_string
import pandas as pd

from src.recommenders import HybridRecommender, SVDRecommender, ContentBasedRecommender
from src.explainability import RecommendationExplainer

app = Flask(__name__)

hybrid_model = None
content_model = None
movies_df = None
ratings_df = None
explainer = None

# Poster cache
POSTER_CACHE = {}

# OMDb API key (free tier - 1000 requests/day)
OMDB_API_KEY = "3e974fca"


def get_movie_poster(title: str, year: str = None) -> str:
    """Fetch movie poster from OMDb API with better error handling."""
    cache_key = f"{title}_{year}"
    if cache_key in POSTER_CACHE:
        return POSTER_CACHE[cache_key]
    
    # Extract year from title if not provided
    if not year:
        match = re.search(r'\((\d{4})\)', title)
        if match:
            year = match.group(1)
    
    # Clean title for search
    clean_title = re.sub(r'\s*\(\d{4}\)\s*$', '', title).strip()
    # Handle "Movie, The" -> "The Movie" format
    if ', The' in clean_title:
        clean_title = 'The ' + clean_title.replace(', The', '')
    
    # Try multiple times with increasing timeout
    for timeout in [3, 8]:
        try:
            query = urllib.parse.quote(clean_title)
            url = f"http://www.omdbapi.com/?apikey={OMDB_API_KEY}&t={query}"
            if year:
                url += f"&y={year}"
            
            req = urllib.request.Request(url, headers={
                'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)',
                'Accept': 'application/json'
            })
            with urllib.request.urlopen(req, timeout=timeout) as response:
                data = json.loads(response.read().decode())
                
                if data.get('Response') == 'True' and data.get('Poster') and data.get('Poster') != 'N/A':
                    poster_url = data['Poster']
                    POSTER_CACHE[cache_key] = poster_url
                    return poster_url
                break  # Got response but no poster
        except Exception as e:
            if timeout == 8:  # Last attempt
                print(f"Poster fetch failed for {title}: {e}")
    
    # Return None if no poster found
    POSTER_CACHE[cache_key] = None
    return None


def get_poster_html(title: str, size: str = "medium") -> str:
    """Generate poster HTML that loads asynchronously via JavaScript."""
    sizes = {
        "small": ("60px", "90px", "1.5rem"),
        "medium": ("100px", "150px", "2rem"),
        "large": ("140px", "210px", "2.5rem"),
    }
    width, height, icon_size = sizes.get(size, sizes["medium"])
    
    # Generate a colorful placeholder based on title
    colors = ['#8b5cf6', '#ec4899', '#06b6d4', '#f59e0b', '#10b981', '#6366f1']
    color = colors[hash(title) % len(colors)]
    initial = clean_title_for_display(title)[0].upper() if title else '?'
    
    # Encode title for data attribute
    safe_title = title.replace('"', '&quot;').replace("'", "&#39;")
    
    return f'''
    <div class="movie-poster" data-title="{safe_title}" style="width: {width}; height: {height}; background: linear-gradient(135deg, {color} 0%, {color}88 100%);">
        <span class="poster-placeholder" style="font-size: {icon_size}; font-weight: 700; color: white;">{initial}</span>
    </div>
    '''


def clean_title_for_display(title: str) -> str:
    """Clean title for display (remove year)."""
    return re.sub(r'\s*\(\d{4}\)\s*$', '', title).strip()


def load_models():
    """Load trained models."""
    global hybrid_model, content_model, movies_df, ratings_df, explainer
    
    models_dir = Path("models")
    
    if not (models_dir / "hybrid_model.joblib").exists():
        raise FileNotFoundError("Models not found. Run 'python3 demo.py' first.")
    
    print("Loading models...")
    hybrid_model = HybridRecommender.load(models_dir / "hybrid_model.joblib")
    content_model = ContentBasedRecommender.load(models_dir / "content_model.joblib")
    movies_df = pd.read_pickle(models_dir / "movies_df.pkl")
    ratings_df = pd.read_pickle(models_dir / "ratings_df.pkl")
    explainer = RecommendationExplainer(hybrid_model, movies_df, ratings_df)
    print("Models loaded successfully!")


# Premium HTML Template with stunning UI
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CineMatch AI - Intelligent Movie Recommendations</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --primary: #8b5cf6;
            --primary-dark: #7c3aed;
            --primary-light: #a78bfa;
            --secondary: #06b6d4;
            --accent: #f59e0b;
            --accent-pink: #ec4899;
            --accent-emerald: #10b981;
            --bg-primary: #030014;
            --bg-secondary: #0a0a1a;
            --bg-card: rgba(15, 15, 35, 0.6);
            --bg-glass: rgba(255, 255, 255, 0.03);
            --bg-glass-hover: rgba(255, 255, 255, 0.06);
            --text-primary: #f8fafc;
            --text-secondary: #a1a1aa;
            --text-muted: #71717a;
            --border: rgba(255, 255, 255, 0.08);
            --border-light: rgba(255, 255, 255, 0.12);
            --glow-purple: rgba(139, 92, 246, 0.4);
            --glow-cyan: rgba(6, 182, 212, 0.4);
            --glow-pink: rgba(236, 72, 153, 0.3);
        }
        
        * { box-sizing: border-box; margin: 0; padding: 0; }
        html { scroll-behavior: smooth; }
        
        body {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            line-height: 1.6;
            overflow-x: hidden;
        }
        
        .bg-animation {
            position: fixed;
            top: 0; left: 0;
            width: 100%; height: 100%;
            z-index: -1;
            overflow: hidden;
        }
        
        .bg-animation::before {
            content: '';
            position: absolute;
            top: -50%; left: -50%;
            width: 200%; height: 200%;
            background: radial-gradient(ellipse at 20% 20%, var(--glow-purple) 0%, transparent 50%),
                        radial-gradient(ellipse at 80% 80%, var(--glow-cyan) 0%, transparent 50%),
                        radial-gradient(ellipse at 40% 60%, var(--glow-pink) 0%, transparent 40%);
            animation: bgMove 20s ease-in-out infinite;
        }
        
        @keyframes bgMove {
            0%, 100% { transform: translate(0, 0) rotate(0deg); }
            25% { transform: translate(2%, 2%) rotate(1deg); }
            50% { transform: translate(-1%, 3%) rotate(-1deg); }
            75% { transform: translate(3%, -2%) rotate(2deg); }
        }
        
        .container { max-width: 900px; margin: 0 auto; padding: 0 24px; position: relative; }
        
        .header {
            padding: 60px 24px 40px;
            text-align: center;
        }
        
        .logo-wrapper {
            display: inline-flex;
            align-items: center;
            gap: 16px;
            margin-bottom: 16px;
        }
        
        .logo-icon {
            width: 64px; height: 64px;
            background: linear-gradient(135deg, var(--primary) 0%, var(--accent-pink) 100%);
            border-radius: 20px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 32px;
            box-shadow: 0 20px 40px -10px var(--glow-purple);
            animation: float 3s ease-in-out infinite;
        }
        
        @keyframes float {
            0%, 100% { transform: translateY(0); }
            50% { transform: translateY(-8px); }
        }
        
        .logo-text {
            font-size: 2.8rem;
            font-weight: 800;
            background: linear-gradient(135deg, #fff 0%, var(--primary-light) 50%, var(--secondary) 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            letter-spacing: -1px;
        }
        
        .tagline {
            color: var(--text-secondary);
            font-size: 1.1rem;
        }
        
        .tagline span { color: var(--primary-light); font-weight: 500; }
        
        .nav-wrapper {
            position: sticky;
            top: 0;
            z-index: 100;
            padding: 16px 0;
            background: rgba(3, 0, 20, 0.8);
            backdrop-filter: blur(20px);
            border-bottom: 1px solid var(--border);
        }
        
        .nav {
            display: flex;
            gap: 8px;
            justify-content: center;
            flex-wrap: wrap;
            max-width: 900px;
            margin: 0 auto;
            padding: 0 24px;
        }
        
        .nav a {
            padding: 12px 20px;
            background: var(--bg-glass);
            color: var(--text-secondary);
            text-decoration: none;
            border-radius: 12px;
            font-weight: 500;
            font-size: 0.9rem;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            border: 1px solid var(--border);
            position: relative;
            overflow: hidden;
        }
        
        .nav a::before {
            content: '';
            position: absolute;
            inset: 0;
            background: linear-gradient(135deg, var(--primary) 0%, var(--accent-pink) 100%);
            opacity: 0;
            transition: opacity 0.3s;
        }
        
        .nav a span { position: relative; z-index: 1; }
        
        .nav a:hover {
            color: white;
            border-color: transparent;
            transform: translateY(-2px);
            box-shadow: 0 10px 30px -10px var(--glow-purple);
        }
        
        .nav a:hover::before { opacity: 1; }

        .card {
            background: var(--bg-glass);
            backdrop-filter: blur(20px);
            border-radius: 24px;
            padding: 28px;
            margin-bottom: 24px;
            border: 1px solid var(--border);
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
        }
        
        .card:hover {
            background: var(--bg-glass-hover);
            border-color: var(--border-light);
            transform: translateY(-4px);
            box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
        }
        
        .card-header {
            display: flex;
            align-items: center;
            gap: 16px;
            margin-bottom: 24px;
        }
        
        .card-icon {
            width: 52px; height: 52px;
            border-radius: 16px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 24px;
        }
        
        .card-icon.purple { background: linear-gradient(135deg, var(--primary) 0%, #6366f1 100%); box-shadow: 0 10px 30px -10px var(--glow-purple); }
        .card-icon.pink { background: linear-gradient(135deg, var(--accent-pink) 0%, #f472b6 100%); box-shadow: 0 10px 30px -10px var(--glow-pink); }
        .card-icon.cyan { background: linear-gradient(135deg, var(--secondary) 0%, #22d3ee 100%); box-shadow: 0 10px 30px -10px var(--glow-cyan); }
        .card-icon.amber { background: linear-gradient(135deg, var(--accent) 0%, #fbbf24 100%); }
        
        .card-title { font-size: 1.3rem; font-weight: 700; letter-spacing: -0.3px; }
        .card-subtitle { font-size: 0.85rem; color: var(--text-muted); margin-top: 2px; }
        
        .section-header {
            display: flex;
            align-items: center;
            gap: 20px;
            margin-bottom: 32px;
            padding: 24px 32px;
            background: linear-gradient(135deg, rgba(139, 92, 246, 0.15) 0%, rgba(236, 72, 153, 0.1) 100%);
            border-radius: 20px;
            border: 1px solid rgba(139, 92, 246, 0.2);
        }
        
        .section-header h2 { font-size: 1.5rem; font-weight: 700; letter-spacing: -0.5px; }
        .section-icon { font-size: 2rem; }
        
        /* Movie Cards with Posters */
        .movie-card {
            background: var(--bg-glass);
            backdrop-filter: blur(10px);
            border-radius: 20px;
            padding: 20px;
            margin-bottom: 16px;
            border: 1px solid var(--border);
            transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
            display: flex;
            gap: 20px;
            position: relative;
        }
        
        .movie-card:hover {
            transform: translateY(-4px);
            background: var(--bg-glass-hover);
            border-color: rgba(139, 92, 246, 0.3);
            box-shadow: 0 20px 40px -15px rgba(0, 0, 0, 0.5), 0 0 60px -20px var(--glow-purple);
        }
        
        .movie-poster {
            flex-shrink: 0;
            background: linear-gradient(135deg, var(--bg-secondary) 0%, rgba(139, 92, 246, 0.1) 100%);
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
            border: 1px solid var(--border);
            box-shadow: 0 8px 20px -8px rgba(0, 0, 0, 0.5);
        }
        
        .movie-poster img {
            transition: transform 0.4s ease;
        }
        
        .movie-card:hover .movie-poster img {
            transform: scale(1.05);
        }
        
        .movie-content {
            flex: 1;
            min-width: 0;
            display: flex;
            flex-direction: column;
        }
        
        .movie-rank {
            position: absolute;
            top: -8px;
            left: -8px;
            width: 36px; height: 36px;
            background: linear-gradient(135deg, var(--primary) 0%, var(--accent-pink) 100%);
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 0.9rem;
            box-shadow: 0 8px 20px -8px var(--glow-purple);
            z-index: 10;
        }
        
        .movie-title {
            font-size: 1.1rem;
            font-weight: 700;
            margin-bottom: 8px;
            letter-spacing: -0.3px;
        }
        
        .movie-year {
            color: var(--text-muted);
            font-size: 0.85rem;
            margin-bottom: 10px;
        }
        
        .movie-genres {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-bottom: 12px;
        }
        
        .genre-tag {
            padding: 5px 12px;
            background: rgba(139, 92, 246, 0.12);
            color: var(--primary-light);
            border-radius: 100px;
            font-size: 0.7rem;
            font-weight: 600;
            border: 1px solid rgba(139, 92, 246, 0.2);
        }
        
        .movie-score {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-top: auto;
        }
        
        .score-bar {
            flex: 1;
            height: 6px;
            background: rgba(255, 255, 255, 0.06);
            border-radius: 100px;
            overflow: hidden;
        }
        
        .score-fill {
            height: 100%;
            background: linear-gradient(90deg, var(--primary) 0%, var(--accent-pink) 50%, var(--secondary) 100%);
            border-radius: 100px;
            transition: width 0.8s cubic-bezier(0.4, 0, 0.2, 1);
        }
        
        .score-value {
            font-weight: 700;
            font-size: 0.9rem;
            min-width: 50px;
            text-align: right;
            background: linear-gradient(135deg, var(--accent) 0%, var(--accent-pink) 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        
        .movie-actions {
            margin-top: 14px;
            padding-top: 14px;
            border-top: 1px solid var(--border);
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
        }
        
        .movie-link {
            color: var(--text-secondary);
            text-decoration: none;
            font-size: 0.8rem;
            font-weight: 600;
            padding: 6px 12px;
            background: var(--bg-glass);
            border-radius: 8px;
            border: 1px solid var(--border);
            transition: all 0.3s;
        }
        
        .movie-link:hover {
            color: white;
            background: linear-gradient(135deg, var(--primary) 0%, var(--accent-pink) 100%);
            border-color: transparent;
        }

        /* Forms */
        .form-group { margin-bottom: 20px; }
        .form-label { display: block; font-size: 0.85rem; font-weight: 600; color: var(--text-secondary); margin-bottom: 10px; }
        
        input[type="number"], input[type="text"] {
            width: 100%;
            padding: 16px 20px;
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid var(--border);
            border-radius: 14px;
            color: var(--text-primary);
            font-size: 1rem;
            font-family: inherit;
            transition: all 0.3s;
        }
        
        input:focus {
            outline: none;
            border-color: var(--primary);
            background: rgba(139, 92, 246, 0.05);
            box-shadow: 0 0 0 4px rgba(139, 92, 246, 0.15);
        }
        
        input::placeholder { color: var(--text-muted); }
        
        button {
            width: 100%;
            padding: 18px 28px;
            background: linear-gradient(135deg, var(--primary) 0%, var(--accent-pink) 100%);
            border: none;
            border-radius: 14px;
            color: white;
            font-size: 1rem;
            font-weight: 700;
            font-family: inherit;
            cursor: pointer;
            transition: all 0.3s;
            margin-top: 8px;
        }
        
        button:hover {
            transform: translateY(-3px);
            box-shadow: 0 20px 40px -15px var(--glow-purple);
        }
        
        /* Stats */
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 16px;
            margin-bottom: 32px;
        }
        
        .stat-item {
            background: var(--bg-glass);
            padding: 24px 20px;
            border-radius: 20px;
            text-align: center;
            border: 1px solid var(--border);
            position: relative;
            overflow: hidden;
        }
        
        .stat-item::before {
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 3px;
            background: linear-gradient(90deg, var(--primary), var(--accent-pink), var(--secondary));
        }
        
        .stat-value {
            font-size: 2rem;
            font-weight: 800;
            background: linear-gradient(135deg, #fff 0%, var(--primary-light) 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        
        .stat-label {
            font-size: 0.8rem;
            color: var(--text-muted);
            margin-top: 6px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        /* Rating Stars */
        .rating-stars {
            font-size: 1.1rem;
            letter-spacing: 3px;
            background: linear-gradient(135deg, var(--accent) 0%, #fcd34d 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        
        .rating-stars .empty { opacity: 0.3; -webkit-text-fill-color: var(--text-muted); }
        
        /* Explanation */
        .explanation-card {
            background: rgba(255, 255, 255, 0.02);
            border-radius: 16px;
            padding: 20px;
            margin-bottom: 16px;
            border: 1px solid var(--border);
        }
        
        .explanation-title {
            font-size: 0.75rem;
            font-weight: 700;
            color: var(--text-muted);
            margin-bottom: 12px;
            text-transform: uppercase;
            letter-spacing: 1.5px;
        }
        
        .reason-item {
            display: flex;
            align-items: flex-start;
            gap: 14px;
            padding: 14px 0;
            border-bottom: 1px solid var(--border);
        }
        
        .reason-item:last-child { border-bottom: none; }
        
        .reason-icon {
            width: 28px; height: 28px;
            background: linear-gradient(135deg, var(--accent-emerald) 0%, #34d399 100%);
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.85rem;
            flex-shrink: 0;
        }
        
        .reason-text { color: var(--text-secondary); font-size: 0.95rem; }
        
        /* Quick Links */
        .quick-links {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 16px;
        }
        
        .quick-link {
            display: flex;
            align-items: center;
            gap: 16px;
            padding: 20px;
            background: var(--bg-glass);
            border-radius: 16px;
            text-decoration: none;
            color: var(--text-primary);
            transition: all 0.3s;
            border: 1px solid var(--border);
        }
        
        .quick-link:hover {
            border-color: rgba(139, 92, 246, 0.4);
            transform: translateY(-4px);
            box-shadow: 0 15px 30px -10px rgba(0, 0, 0, 0.4);
        }
        
        .quick-link-icon {
            width: 48px; height: 48px;
            background: linear-gradient(135deg, var(--primary) 0%, var(--accent-pink) 100%);
            border-radius: 14px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.4rem;
        }
        
        .quick-link-title { font-weight: 600; font-size: 0.95rem; }
        .quick-link-desc { font-size: 0.8rem; color: var(--text-muted); }
        
        /* API */
        .api-endpoint {
            background: rgba(0, 0, 0, 0.3);
            border-radius: 12px;
            padding: 14px 18px;
            margin-bottom: 10px;
            font-family: 'SF Mono', Monaco, monospace;
            font-size: 0.85rem;
            color: var(--text-secondary);
            border-left: 3px solid var(--primary);
        }
        
        .api-method { color: var(--accent-emerald); font-weight: 700; margin-right: 12px; }
        
        /* Footer */
        .footer {
            text-align: center;
            padding: 40px 24px;
            color: var(--text-muted);
            font-size: 0.85rem;
            border-top: 1px solid var(--border);
            margin-top: 60px;
        }
        
        .footer-logo {
            font-size: 1.2rem;
            font-weight: 700;
            background: linear-gradient(135deg, var(--primary-light) 0%, var(--secondary) 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 8px;
        }
        
        .footer-tech {
            display: flex;
            justify-content: center;
            gap: 16px;
            margin-top: 16px;
            flex-wrap: wrap;
        }
        
        .footer-tech span {
            padding: 6px 14px;
            background: var(--bg-glass);
            border-radius: 100px;
            font-size: 0.75rem;
            border: 1px solid var(--border);
        }
        
        @media (max-width: 640px) {
            .logo-text { font-size: 2rem; }
            .nav a { padding: 10px 14px; font-size: 0.8rem; }
            .stats-grid { grid-template-columns: repeat(3, 1fr); gap: 10px; }
            .quick-links { grid-template-columns: 1fr; }
            .movie-card { flex-direction: column; }
            .movie-poster { width: 100% !important; height: 200px !important; }
        }
    </style>
</head>
<body>
    <div class="bg-animation"></div>
    
    <header class="header">
        <div class="logo-wrapper">
            <div class="logo-icon">🎬</div>
            <span class="logo-text">CineMatch AI</span>
        </div>
        <p class="tagline">Discover your next favorite movie with <span>AI-powered</span> recommendations</p>
    </header>
    
    <nav class="nav-wrapper">
        <div class="nav">
            <a href="/"><span>🏠 Home</span></a>
            <a href="/ui/recommend"><span>🎯 Recommend</span></a>
            <a href="/ui/explain"><span>💡 Explain</span></a>
            <a href="/ui/similar"><span>🔗 Similar</span></a>
            <a href="/ui/history"><span>📊 History</span></a>
            <a href="/ui/search"><span>🔍 Search</span></a>
        </div>
    </nav>
    
    <main class="container">
        {{ content | safe }}
    </main>
    
    <footer class="footer">
        <div class="footer-logo">CineMatch AI</div>
        <p>Intelligent Movie Recommendations</p>
        <div class="footer-tech">
            <span>SVD Collaborative Filtering</span>
            <span>TF-IDF Content-Based</span>
            <span>Hybrid Ensemble</span>
        </div>
    </footer>
    
    <script>
        // Async poster loading
        document.addEventListener('DOMContentLoaded', function() {
            const posters = document.querySelectorAll('.movie-poster[data-title]');
            posters.forEach(function(poster) {
                const title = poster.getAttribute('data-title');
                if (title) {
                    fetch('/api/poster?title=' + encodeURIComponent(title))
                        .then(r => r.json())
                        .then(data => {
                            if (data.poster_url) {
                                const img = document.createElement('img');
                                img.src = data.poster_url;
                                img.alt = title;
                                img.style.cssText = 'width:100%;height:100%;object-fit:cover;border-radius:12px;opacity:0;transition:opacity 0.3s';
                                img.onload = function() {
                                    const placeholder = poster.querySelector('.poster-placeholder');
                                    if (placeholder) placeholder.style.display = 'none';
                                    poster.style.background = 'transparent';
                                    img.style.opacity = '1';
                                };
                                poster.appendChild(img);
                            }
                        })
                        .catch(() => {});
                }
            });
        });
    </script>
</body>
</html>
"""

HOME_CONTENT = """
<div class="stats-grid">
    <div class="stat-item">
        <div class="stat-value">943</div>
        <div class="stat-label">Users</div>
    </div>
    <div class="stat-item">
        <div class="stat-value">1,682</div>
        <div class="stat-label">Movies</div>
    </div>
    <div class="stat-item">
        <div class="stat-value">100K</div>
        <div class="stat-label">Ratings</div>
    </div>
</div>

<div class="card">
    <div class="card-header">
        <div class="card-icon purple">🚀</div>
        <div>
            <div class="card-title">Quick Start</div>
            <div class="card-subtitle">Jump right into exploring recommendations</div>
        </div>
    </div>
    <div class="quick-links">
        <a href="/recommend/1?k=5" class="quick-link">
            <div class="quick-link-icon">🎯</div>
            <div>
                <div class="quick-link-title">Get Recommendations</div>
                <div class="quick-link-desc">For User 1</div>
            </div>
        </a>
        <a href="/explain/1/50" class="quick-link">
            <div class="quick-link-icon">💡</div>
            <div>
                <div class="quick-link-title">Explain Why</div>
                <div class="quick-link-desc">Star Wars for User 1</div>
            </div>
        </a>
        <a href="/similar/50?k=5" class="quick-link">
            <div class="quick-link-icon">🔗</div>
            <div>
                <div class="quick-link-title">Find Similar</div>
                <div class="quick-link-desc">To Star Wars</div>
            </div>
        </a>
        <a href="/history/1" class="quick-link">
            <div class="quick-link-icon">📊</div>
            <div>
                <div class="quick-link-title">View History</div>
                <div class="quick-link-desc">User 1's ratings</div>
            </div>
        </a>
    </div>
</div>

<div class="card">
    <div class="card-header">
        <div class="card-icon cyan">⚡</div>
        <div>
            <div class="card-title">API Reference</div>
            <div class="card-subtitle">RESTful endpoints for developers</div>
        </div>
    </div>
    <div class="api-endpoint"><span class="api-method">GET</span>/recommend/&lt;user_id&gt;?k=10</div>
    <div class="api-endpoint"><span class="api-method">GET</span>/explain/&lt;user_id&gt;/&lt;movie_id&gt;</div>
    <div class="api-endpoint"><span class="api-method">GET</span>/similar/&lt;movie_id&gt;?k=10</div>
    <div class="api-endpoint"><span class="api-method">GET</span>/history/&lt;user_id&gt;?limit=10</div>
    <div class="api-endpoint"><span class="api-method">GET</span>/movies?search=star</div>
</div>
"""


@app.route("/api/poster")
def get_poster_api():
    """API endpoint to fetch movie poster asynchronously."""
    title = request.args.get("title", "")
    if not title:
        return jsonify({"error": "title required", "poster_url": None})
    
    poster_url = get_movie_poster(title)
    return jsonify({"title": title, "poster_url": poster_url})


@app.route("/")
def home():
    return render_template_string(HTML_TEMPLATE, content=HOME_CONTENT)


@app.route("/ui/recommend")
def ui_recommend():
    content = """
    <div class="card">
        <div class="card-header">
            <div class="card-icon purple">🎯</div>
            <div>
                <div class="card-title">Get Personalized Recommendations</div>
                <div class="card-subtitle">AI-powered movie suggestions with real posters</div>
            </div>
        </div>
        <form action="/recommend" method="get">
            <div class="form-group">
                <label class="form-label">User ID</label>
                <input type="number" name="user_id" placeholder="Enter user ID (1-943)" required min="1" max="943">
            </div>
            <div class="form-group">
                <label class="form-label">Number of Recommendations</label>
                <input type="number" name="k" placeholder="How many movies?" value="10" min="1" max="50">
            </div>
            <button type="submit">🎬 Generate Recommendations</button>
        </form>
    </div>
    """
    return render_template_string(HTML_TEMPLATE, content=content)


@app.route("/ui/explain")
def ui_explain():
    content = """
    <div class="card">
        <div class="card-header">
            <div class="card-icon pink">💡</div>
            <div>
                <div class="card-title">Explain Recommendation</div>
                <div class="card-subtitle">Understand why a movie is recommended</div>
            </div>
        </div>
        <form action="/explain" method="get">
            <div class="form-group">
                <label class="form-label">User ID</label>
                <input type="number" name="user_id" placeholder="Enter user ID (1-943)" required min="1" max="943">
            </div>
            <div class="form-group">
                <label class="form-label">Movie ID</label>
                <input type="number" name="movie_id" placeholder="Enter movie ID" required min="1">
            </div>
            <button type="submit">🔍 Explain Recommendation</button>
        </form>
    </div>
    """
    return render_template_string(HTML_TEMPLATE, content=content)


@app.route("/ui/similar")
def ui_similar():
    content = """
    <div class="card">
        <div class="card-header">
            <div class="card-icon cyan">🔗</div>
            <div>
                <div class="card-title">Find Similar Movies</div>
                <div class="card-subtitle">Discover movies with similar content</div>
            </div>
        </div>
        <form action="/similar" method="get">
            <div class="form-group">
                <label class="form-label">Movie ID</label>
                <input type="number" name="movie_id" placeholder="Enter movie ID" required min="1">
            </div>
            <div class="form-group">
                <label class="form-label">Number of Results</label>
                <input type="number" name="k" placeholder="How many similar movies?" value="10" min="1" max="50">
            </div>
            <button type="submit">🎯 Find Similar Movies</button>
        </form>
    </div>
    """
    return render_template_string(HTML_TEMPLATE, content=content)


@app.route("/ui/history")
def ui_history():
    content = """
    <div class="card">
        <div class="card-header">
            <div class="card-icon amber">📊</div>
            <div>
                <div class="card-title">User Rating History</div>
                <div class="card-subtitle">View a user's movie ratings</div>
            </div>
        </div>
        <form action="/history" method="get">
            <div class="form-group">
                <label class="form-label">User ID</label>
                <input type="number" name="user_id" placeholder="Enter user ID (1-943)" required min="1" max="943">
            </div>
            <div class="form-group">
                <label class="form-label">Number of Ratings</label>
                <input type="number" name="limit" placeholder="How many to show?" value="10" min="1" max="100">
            </div>
            <button type="submit">📜 View Rating History</button>
        </form>
    </div>
    """
    return render_template_string(HTML_TEMPLATE, content=content)


@app.route("/ui/search")
def ui_search():
    content = """
    <div class="card">
        <div class="card-header">
            <div class="card-icon pink">🔍</div>
            <div>
                <div class="card-title">Search Movies</div>
                <div class="card-subtitle">Find movies by title</div>
            </div>
        </div>
        <form action="/movies" method="get">
            <div class="form-group">
                <label class="form-label">Search Term</label>
                <input type="text" name="search" placeholder="Enter movie title...">
            </div>
            <div class="form-group">
                <label class="form-label">Results Limit</label>
                <input type="number" name="limit" placeholder="Number of results" value="20" min="1" max="100">
            </div>
            <button type="submit">🔎 Search Movies</button>
        </form>
    </div>
    """
    return render_template_string(HTML_TEMPLATE, content=content)


@app.route("/recommend/<int:user_id>")
@app.route("/recommend")
def recommend(user_id=None):
    if user_id is None:
        user_id = request.args.get("user_id", type=int)
    k = request.args.get("k", 10, type=int)
    
    if not user_id:
        return jsonify({"error": "user_id required"}), 400
    
    try:
        recs = hybrid_model.recommend(user_id, n=k, exclude_seen=True)
        
        results = []
        for rank, (movie_id, score) in enumerate(recs, 1):
            movie = movies_df[movies_df["movie_id"] == movie_id]
            if not movie.empty:
                results.append({
                    "rank": rank,
                    "movie_id": int(movie_id),
                    "title": movie.iloc[0]["title"],
                    "genres": movie.iloc[0]["genres"],
                    "score": round(score, 3),
                })
        
        if "text/html" in request.headers.get("Accept", ""):
            content = f'''
            <div class="section-header">
                <span class="section-icon">🎯</span>
                <h2>Top {len(results)} Recommendations for User {user_id}</h2>
            </div>
            '''
            for r in results:
                score_pct = min(r['score'] * 20, 100)
                genres_html = ''.join([f'<span class="genre-tag">{g.strip()}</span>' for g in r['genres'].split('|')[:4]])
                poster_html = get_poster_html(r['title'], "medium")
                
                # Extract year from title
                year_match = re.search(r'\((\d{4})\)', r['title'])
                year = year_match.group(1) if year_match else ""
                clean_title = re.sub(r'\s*\(\d{4}\)\s*$', '', r['title'])
                
                content += f'''
                <div class="movie-card">
                    <div class="movie-rank">{r['rank']}</div>
                    {poster_html}
                    <div class="movie-content">
                        <div class="movie-title">{clean_title}</div>
                        <div class="movie-year">{year}</div>
                        <div class="movie-genres">{genres_html}</div>
                        <div class="movie-score">
                            <div class="score-bar"><div class="score-fill" style="width: {score_pct}%"></div></div>
                            <div class="score-value">{r['score']}</div>
                        </div>
                        <div class="movie-actions">
                            <a href="/explain/{user_id}/{r['movie_id']}" class="movie-link">💡 Why this?</a>
                            <a href="/similar/{r['movie_id']}?k=5" class="movie-link">🔗 Similar</a>
                        </div>
                    </div>
                </div>
                '''
            return render_template_string(HTML_TEMPLATE, content=content)
        
        return jsonify({"user_id": user_id, "recommendations": results})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/explain/<int:user_id>/<int:movie_id>")
@app.route("/explain")
def explain(user_id=None, movie_id=None):
    if user_id is None:
        user_id = request.args.get("user_id", type=int)
    if movie_id is None:
        movie_id = request.args.get("movie_id", type=int)
    
    if not user_id or not movie_id:
        return jsonify({"error": "user_id and movie_id required"}), 400
    
    try:
        explanation = explainer.explain(user_id, movie_id)
        
        if "text/html" in request.headers.get("Accept", ""):
            movie_info = explanation["movie_info"]
            breakdown = explanation["score_breakdown"]
            title = movie_info.get('title', 'Unknown')
            
            genres_html = ''.join([f'<span class="genre-tag">{g.strip()}</span>' for g in movie_info.get('genres', '').split('|')[:5]])
            poster_html = get_poster_html(title, "large")
            
            cf_pct = min(breakdown.get('cf_score', 0) * 20, 100)
            content_pct = min(breakdown.get('content_score', 0) * 20, 100)
            final_pct = min(breakdown.get('final_score', 0) * 20, 100)
            
            year_match = re.search(r'\((\d{4})\)', title)
            year = year_match.group(1) if year_match else ""
            clean_title = re.sub(r'\s*\(\d{4}\)\s*$', '', title)
            
            content = f'''
            <div class="section-header">
                <span class="section-icon">💡</span>
                <h2>Why "{clean_title}"?</h2>
            </div>
            
            <div class="card">
                <div style="display: flex; gap: 24px; align-items: flex-start;">
                    {poster_html}
                    <div style="flex: 1;">
                        <div class="card-title" style="font-size: 1.5rem; margin-bottom: 8px;">{clean_title}</div>
                        <div class="movie-year" style="margin-bottom: 12px;">{year}</div>
                        <div class="movie-genres">{genres_html}</div>
                    </div>
                </div>
            </div>
            
            <div class="card">
                <div class="card-header">
                    <div class="card-icon pink">📊</div>
                    <div>
                        <div class="card-title">Score Breakdown</div>
                        <div class="card-subtitle">How the recommendation score was calculated</div>
                    </div>
                </div>
                
                <div class="explanation-card">
                    <div class="explanation-title">Collaborative Filtering</div>
                    <div class="movie-score">
                        <div class="score-bar"><div class="score-fill" style="width: {cf_pct}%"></div></div>
                        <div class="score-value">{breakdown.get('cf_score', 0):.3f}</div>
                    </div>
                </div>
                
                <div class="explanation-card">
                    <div class="explanation-title">Content-Based</div>
                    <div class="movie-score">
                        <div class="score-bar"><div class="score-fill" style="width: {content_pct}%; background: linear-gradient(90deg, #ec4899, #f472b6);"></div></div>
                        <div class="score-value">{breakdown.get('content_score', 0):.3f}</div>
                    </div>
                </div>
                
                <div class="explanation-card">
                    <div class="explanation-title">Final Hybrid Score</div>
                    <div class="movie-score">
                        <div class="score-bar"><div class="score-fill" style="width: {final_pct}%; background: linear-gradient(90deg, #06b6d4, #22d3ee);"></div></div>
                        <div class="score-value">{breakdown.get('final_score', 0):.3f}</div>
                    </div>
                </div>
            </div>
            '''
            
            matching = explanation["genre_analysis"].get("matching_genres", [])
            if matching:
                content += f'''
                <div class="card">
                    <div class="card-header">
                        <div class="card-icon cyan">🎭</div>
                        <div>
                            <div class="card-title">Matching Genres</div>
                            <div class="card-subtitle">Genres you've enjoyed before</div>
                        </div>
                    </div>
                    <div class="movie-genres">
                        {''.join([f'<span class="genre-tag">{g}</span>' for g in matching])}
                    </div>
                </div>
                '''
            
            similar = explanation.get("similar_movies_watched", [])
            if similar:
                content += '''
                <div class="card">
                    <div class="card-header">
                        <div class="card-icon amber">🎥</div>
                        <div>
                            <div class="card-title">Similar Movies You've Watched</div>
                            <div class="card-subtitle">Based on your viewing history</div>
                        </div>
                    </div>
                '''
                for s in similar[:5]:
                    stars = "★" * int(s['user_rating']) + '<span class="empty">☆</span>' * (5 - int(s['user_rating']))
                    s_poster = get_poster_html(s['title'], "small")
                    s_clean = re.sub(r'\s*\(\d{4}\)\s*$', '', s['title'])
                    content += f'''
                    <div class="explanation-card" style="display: flex; align-items: center; gap: 16px;">
                        {s_poster}
                        <div style="flex: 1;">
                            <div style="font-weight: 600;">{s_clean}</div>
                            <div class="rating-stars">{stars}</div>
                        </div>
                    </div>
                    '''
                content += '</div>'
            
            reasons = explanation.get("reasoning", [])
            if reasons:
                content += '''
                <div class="card">
                    <div class="card-header">
                        <div class="card-icon purple">🧠</div>
                        <div>
                            <div class="card-title">AI Reasoning</div>
                            <div class="card-subtitle">Why we think you'll like this</div>
                        </div>
                    </div>
                '''
                for r in reasons:
                    content += f'''
                    <div class="reason-item">
                        <div class="reason-icon">✓</div>
                        <span class="reason-text">{r}</span>
                    </div>
                    '''
                content += '</div>'
            
            return render_template_string(HTML_TEMPLATE, content=content)
        
        return jsonify(explanation)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/similar/<int:movie_id>")
@app.route("/similar")
def similar(movie_id=None):
    if movie_id is None:
        movie_id = request.args.get("movie_id", type=int)
    k = request.args.get("k", 10, type=int)
    
    if not movie_id:
        return jsonify({"error": "movie_id required"}), 400
    
    try:
        target = movies_df[movies_df["movie_id"] == movie_id]
        target_title = target.iloc[0]["title"] if not target.empty else f"Movie {movie_id}"
        target_genres = target.iloc[0]["genres"] if not target.empty else ""
        
        similar_movies = content_model.get_similar_movies(movie_id, n=k)
        
        results = []
        for mid, sim in similar_movies:
            movie = movies_df[movies_df["movie_id"] == mid]
            if not movie.empty:
                results.append({
                    "movie_id": int(mid),
                    "title": movie.iloc[0]["title"],
                    "genres": movie.iloc[0]["genres"],
                    "similarity": round(sim, 3),
                })
        
        if "text/html" in request.headers.get("Accept", ""):
            target_genres_html = ''.join([f'<span class="genre-tag">{g.strip()}</span>' for g in target_genres.split('|')[:5]])
            target_poster = get_poster_html(target_title, "large")
            
            year_match = re.search(r'\((\d{4})\)', target_title)
            year = year_match.group(1) if year_match else ""
            clean_title = re.sub(r'\s*\(\d{4}\)\s*$', '', target_title)
            
            content = f'''
            <div class="section-header">
                <span class="section-icon">🔗</span>
                <h2>Movies Similar to "{clean_title}"</h2>
            </div>
            
            <div class="card" style="margin-bottom: 32px;">
                <div style="display: flex; gap: 24px; align-items: flex-start;">
                    {target_poster}
                    <div style="flex: 1;">
                        <div class="card-subtitle" style="margin-bottom: 8px;">Source Movie</div>
                        <div class="card-title" style="font-size: 1.4rem; margin-bottom: 8px;">{clean_title}</div>
                        <div class="movie-year" style="margin-bottom: 12px;">{year}</div>
                        <div class="movie-genres">{target_genres_html}</div>
                    </div>
                </div>
            </div>
            '''
            
            for i, r in enumerate(results, 1):
                sim_pct = r['similarity'] * 100
                genres_html = ''.join([f'<span class="genre-tag">{g.strip()}</span>' for g in r['genres'].split('|')[:4]])
                poster_html = get_poster_html(r['title'], "medium")
                
                r_year_match = re.search(r'\((\d{4})\)', r['title'])
                r_year = r_year_match.group(1) if r_year_match else ""
                r_clean = re.sub(r'\s*\(\d{4}\)\s*$', '', r['title'])
                
                content += f'''
                <div class="movie-card">
                    <div class="movie-rank">{i}</div>
                    {poster_html}
                    <div class="movie-content">
                        <div class="movie-title">{r_clean}</div>
                        <div class="movie-year">{r_year}</div>
                        <div class="movie-genres">{genres_html}</div>
                        <div class="movie-score">
                            <div class="score-bar"><div class="score-fill" style="width: {sim_pct}%; background: linear-gradient(90deg, #06b6d4, #22d3ee);"></div></div>
                            <div class="score-value">{r['similarity']:.1%}</div>
                        </div>
                        <div class="movie-actions">
                            <a href="/similar/{r['movie_id']}?k={k}" class="movie-link">🔗 Find Similar</a>
                            <a href="/explain/1/{r['movie_id']}" class="movie-link">💡 Explain</a>
                        </div>
                    </div>
                </div>
                '''
            return render_template_string(HTML_TEMPLATE, content=content)
        
        return jsonify({"movie_id": movie_id, "title": target_title, "similar": results})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/history/<int:user_id>")
@app.route("/history")
def history(user_id=None):
    if user_id is None:
        user_id = request.args.get("user_id", type=int)
    limit = request.args.get("limit", 10, type=int)
    
    if not user_id:
        return jsonify({"error": "user_id required"}), 400
    
    try:
        user_ratings = ratings_df[ratings_df["user_id"] == user_id]
        total_ratings = len(user_ratings)
        user_ratings = user_ratings.merge(
            movies_df[["movie_id", "title", "genres"]], on="movie_id"
        )
        user_ratings = user_ratings.sort_values("rating", ascending=False).head(limit)
        
        results = []
        for _, row in user_ratings.iterrows():
            results.append({
                "movie_id": int(row["movie_id"]),
                "title": row["title"],
                "genres": row["genres"],
                "rating": float(row["rating"]),
            })
        
        if "text/html" in request.headers.get("Accept", ""):
            avg_rating = sum(r['rating'] for r in results) / len(results) if results else 0
            
            content = f'''
            <div class="section-header">
                <span class="section-icon">📊</span>
                <h2>User {user_id}'s Top Rated Movies</h2>
            </div>
            
            <div class="stats-grid" style="margin-bottom: 32px;">
                <div class="stat-item">
                    <div class="stat-value">{total_ratings}</div>
                    <div class="stat-label">Total Ratings</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{avg_rating:.1f}</div>
                    <div class="stat-label">Avg Rating</div>
                </div>
                <div class="stat-item">
                    <div class="stat-value">{len(results)}</div>
                    <div class="stat-label">Showing</div>
                </div>
            </div>
            '''
            
            for r in results:
                stars = "★" * int(r["rating"]) + '<span class="empty">☆</span>' * (5 - int(r["rating"]))
                genres_html = ''.join([f'<span class="genre-tag">{g.strip()}</span>' for g in r['genres'].split('|')[:4]])
                poster_html = get_poster_html(r['title'], "medium")
                
                year_match = re.search(r'\((\d{4})\)', r['title'])
                year = year_match.group(1) if year_match else ""
                clean_title = re.sub(r'\s*\(\d{4}\)\s*$', '', r['title'])
                
                content += f'''
                <div class="movie-card">
                    {poster_html}
                    <div class="movie-content">
                        <div class="movie-title">{clean_title}</div>
                        <div class="movie-year">{year}</div>
                        <div class="rating-stars" style="margin: 8px 0; font-size: 1.2rem;">{stars}</div>
                        <div class="movie-genres">{genres_html}</div>
                        <div class="movie-actions">
                            <a href="/similar/{r['movie_id']}" class="movie-link">🔗 Find Similar</a>
                            <a href="/explain/{user_id}/{r['movie_id']}" class="movie-link">💡 Explain</a>
                        </div>
                    </div>
                </div>
                '''
            return render_template_string(HTML_TEMPLATE, content=content)
        
        return jsonify({"user_id": user_id, "ratings": results})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/movies")
def search_movies():
    search = request.args.get("search", "").lower()
    limit = request.args.get("limit", 20, type=int)
    
    if search:
        filtered = movies_df[movies_df["title"].str.lower().str.contains(search)]
    else:
        filtered = movies_df
    
    results = []
    for _, row in filtered.head(limit).iterrows():
        results.append({
            "movie_id": int(row["movie_id"]),
            "title": row["title"],
            "genres": row["genres"],
        })
    
    if "text/html" in request.headers.get("Accept", ""):
        search_text = f'matching "{search}"' if search else f'(showing first {limit})'
        content = f'''
        <div class="section-header">
            <span class="section-icon">🔍</span>
            <h2>Movies {search_text}</h2>
        </div>
        '''
        
        if not results:
            content += '''
            <div class="card">
                <div style="text-align: center; padding: 40px;">
                    <div style="font-size: 3rem; margin-bottom: 16px;">🎬</div>
                    <div class="card-title" style="margin-bottom: 8px;">No movies found</div>
                    <div class="card-subtitle">Try a different search term</div>
                </div>
            </div>
            '''
        else:
            for r in results:
                genres_html = ''.join([f'<span class="genre-tag">{g.strip()}</span>' for g in r['genres'].split('|')[:4]])
                poster_html = get_poster_html(r['title'], "medium")
                
                year_match = re.search(r'\((\d{4})\)', r['title'])
                year = year_match.group(1) if year_match else ""
                clean_title = re.sub(r'\s*\(\d{4}\)\s*$', '', r['title'])
                
                content += f'''
                <div class="movie-card">
                    {poster_html}
                    <div class="movie-content">
                        <div class="movie-title">{clean_title}</div>
                        <div class="movie-year">{year} • ID: {r['movie_id']}</div>
                        <div class="movie-genres">{genres_html}</div>
                        <div class="movie-actions">
                            <a href="/similar/{r['movie_id']}" class="movie-link">🔗 Similar</a>
                            <a href="/explain/1/{r['movie_id']}" class="movie-link">💡 Explain</a>
                        </div>
                    </div>
                </div>
                '''
        return render_template_string(HTML_TEMPLATE, content=content)
    
    return jsonify({"movies": results})


# Auto-load models when imported (for gunicorn)
try:
    load_models()
except Exception as e:
    print(f"Warning: Could not load models on import: {e}")
    print("Models will be loaded on first request or run demo.py first")


if __name__ == "__main__":
    # Ensure models are loaded for direct execution
    if hybrid_model is None:
        load_models()
    
    import socket
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    
    port = int(os.environ.get("PORT", 8080))
    
    print("\n" + "=" * 56)
    print("  🎬 CineMatch AI - Movie Recommendation Server")
    print("=" * 56)
    print(f"\n  🖥️  Local:   http://localhost:{port}")
    print(f"  📱 Network: http://{local_ip}:{port}")
    print("\n  ✨ Now with real movie posters!")
    print("=" * 56 + "\n")
    
    app.run(host="0.0.0.0", port=port, debug=False)
