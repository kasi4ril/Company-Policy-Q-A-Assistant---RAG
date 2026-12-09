# Inspect top retrieval candidates before wiring in answer generation.

from __future__ import annotations

from argparse import ArgumentParser
import os
from pathlib import Path

from app.services.retrieval import (
    HybridRetriever,
    read_embedding_manifest,
    read_sections,
)

ROOT = Path(__file__).resolve().parents[1]
SECTIONS_PATH = ROOT / "indexes" / "policy_sections.jsonl"
EMBEDDINGS_PATH = ROOT / "indexes" / "policy_embeddings.jsonl"


def main() -> None:
    # Run retrieval for one query and print the top matches so that ranking can be debug.
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("query", help="Question to search for")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--dense", action="store_true", help="Use the optional local embedding model"
    )
    args = parser.parse_args()

    sections = read_sections(SECTIONS_PATH)
    embedder = None
    vectors = None
    if args.dense:
        if not EMBEDDINGS_PATH.exists():
            raise SystemExit(
                "Embedding index missing; run python scripts/build_embeddings.py first"
            )
        from app.services.retrieval import SentenceTransformerEmbedder

        model_name = os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
        embedder = SentenceTransformerEmbedder(model_name)
        vectors = read_embedding_manifest(
            EMBEDDINGS_PATH, sections, expected_model=model_name
        )

    retriever = HybridRetriever(sections, embedder=embedder, vectors=vectors)
    hits = retriever.retrieve(args.query, top_k=args.top_k)
    if not hits:
        print("No lexical matches. Try --dense after building embeddings.")
        return
    for rank, hit in enumerate(hits, start=1):
        print(
            f"{rank}. {hit.section.doc_id}#{hit.section.section} "
            f"BM25={hit.bm25_score} dense={hit.dense_score} fused={hit.fused_score:.5f}"
        )
        print(
            f"   {hit.section.heading}: {hit.section.text[:280].replace(chr(10), ' ')}"
        )


if __name__ == "__main__":
    main()
