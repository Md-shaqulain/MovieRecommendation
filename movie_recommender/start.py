#!/usr/bin/env python3
"""
Startup script for deployment.
Trains models if not present, then starts the server.
"""
import os
import subprocess
import sys
from pathlib import Path

def main():
    models_dir = Path("models")
    
    # Check if models exist
    if not (models_dir / "hybrid_model.joblib").exists():
        print("=" * 50)
        print("Models not found. Training (this takes ~2 minutes)...")
        print("=" * 50)
        
        # Run demo.py to train models
        result = subprocess.run([sys.executable, "demo.py"], capture_output=False)
        if result.returncode != 0:
            print("Training failed!")
            sys.exit(1)
        print("Training complete!")
    else:
        print("Models found. Skipping training.")
    
    # Start the Flask server with gunicorn
    print("Starting server...")
    port = os.environ.get("PORT", "8080")
    
    # Use gunicorn for production
    os.execvp("gunicorn", [
        "gunicorn",
        "server:app",
        "--bind", f"0.0.0.0:{port}",
        "--timeout", "120",
        "--workers", "1",
        "--preload"
    ])

if __name__ == "__main__":
    main()
