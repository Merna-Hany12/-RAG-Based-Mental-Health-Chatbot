"""
index_qdrant.py — One-time dataset indexing script
====================================================
Run this ONCE before starting the FastAPI server
to embed and index the mental health counseling dataset
into your Qdrant Cloud collection.

Usage:
    python index_qdrant.py

Environment variables required:
    QDRANT_URL      — your Qdrant Cloud cluster URL
    QDRANT_API_KEY  — your Qdrant API key
"""

import os
import logging
from dotenv import load_dotenv

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s | %(levelname)-8s | %(message)s",
)

load_dotenv()

qdrant_url     = os.getenv("qdrant_url", "")
qdrant_api_key = os.getenv("qdrant_api_key", "")

if not qdrant_url or not qdrant_api_key:
    raise SystemExit(
        "❌  Please set QDRANT_URL and QDRANT_API_KEY in your .env file first."
    )

from modules.rag_pipeline import RAGPipeline

print("🚀  Starting Qdrant indexing …")
print(f"    Target: {qdrant_url}")
print()

RAGPipeline.index_dataset(
    qdrant_url     = qdrant_url,
    qdrant_api_key = qdrant_api_key,
)

print()
print("✅  Indexing complete! You can now start the API server:")
print("    uvicorn main:app --host 0.0.0.0 --port 8000 --reload")
