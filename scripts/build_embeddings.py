"""Generate dense vectors for the policy section manifest.

Run after scripts/build_index.py. The first run downloads the configured local
embedding model; later runs can reuse its model cache.
"""
from pathlib import Path
import os

from app.services.retrieval import (
    SentenceTransformerEmbedder,
    build_embedding_manifest,
    read_sections,
)

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = ROOT / "indexes" / "policy_sections.jsonl"
OUTPUT = ROOT / "indexes" / "policy_embeddings.jsonl"
MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")


def main() -> None:
    sections = read_sections(SECTIONS)
    embedder = SentenceTransformerEmbedder(MODEL_NAME)
    build_embedding_manifest(sections, embedder, OUTPUT, model_name=MODEL_NAME)
    print(f"Embedded {len(sections)} policy sections using {MODEL_NAME}")
    print(f"Wrote vectors to {OUTPUT}")


if __name__ == "__main__":
    main()
