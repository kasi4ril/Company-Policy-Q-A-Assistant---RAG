"""Hybrid keyword + dense retrieval with reciprocal-rank fusion.
The small corpus uses an in-process BM25 implementation and precomputed dense
embeddings. There is no external vector database dependency at this scale.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from collections import Counter
from pathlib import Path
import re
from typing import Protocol, Sequence

from app.ingestion.parse_policies import PolicySection

TOKEN_RE = re.compile(r"[a-z]+|\d+(?:,\d{3})*(?:\.\d+)?", re.IGNORECASE)


class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class SearchHit:
    section: PolicySection
    bm25_score: float | None
    dense_score: float | None
    fused_score: float


def tokenize(text: str) -> list[str]:
    """Simple deterministic tokenizer; preserves policy amounts and numbers."""
    return [token.lower().replace(",", "") for token in TOKEN_RE.findall(text)]


class BM25Index:
    """A compact BM25 index appropriate for the supplied small policy corpus."""

    def __init__(self, documents: Sequence[str], *, k1: float = 1.5, b: float = 0.75):
        self.documents = list(documents)
        self.tokens = [tokenize(text) for text in self.documents]
        self.k1 = k1
        self.b = b
        self.n_docs = len(self.tokens)
        self.avgdl = sum(map(len, self.tokens)) / self.n_docs if self.n_docs else 0.0
        self.doc_freq: dict[str, int] = {}
        for tokens in self.tokens:
            for token in set(tokens):
                self.doc_freq[token] = self.doc_freq.get(token, 0) + 1
        self.term_freqs = [dict(Counter(tokens)) for tokens in self.tokens]

    def scores(self, query: str) -> list[float]:
        """Score every indexed section against `query` using Okapi BM25."""
        if not self.n_docs:
            return []
        query_terms = set(tokenize(query))
        if not query_terms:
            return [0.0] * self.n_docs
        results: list[float] = []
        for index, term_freq in enumerate(self.term_freqs):
            doc_len = len(self.tokens[index])
            score = 0.0
            for term in query_terms:
                tf = term_freq.get(term, 0)
                if tf == 0:
                    continue
                df = self.doc_freq[term]
                idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
                norm = tf + self.k1 * (
                    1.0 - self.b + self.b * doc_len / (self.avgdl or 1.0)
                )
                score += idf * tf * (self.k1 + 1.0) / norm
            results.append(score)
        return results


class SentenceTransformerEmbedder:
    """Optional local embedding adapter; loaded only during index build/query."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "Dense retrieval needs the optional 'rag' dependencies. "
                "Install them with: pip install -e '.[rag]'"
            ) from exc
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        matrix = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return matrix.tolist()


def read_sections(path: Path) -> list[PolicySection]:
    """Load the generated JSONL section manifest"""
    sections: list[PolicySection] = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                sections.append(PolicySection(**payload))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid section manifest at {path}:{line_no}"
                ) from exc
    if not sections:
        raise ValueError(f"Section manifest is empty: {path}")
    return sections


def build_embedding_manifest(
    sections: Sequence[PolicySection],
    embedder: Embedder,
    output_path: Path,
    *,
    model_name: str,
) -> None:
    """Embed section text and persist vectors with source fingerprints."""
    vectors = embedder.encode([section.text for section in sections])
    if len(vectors) != len(sections):
        raise ValueError(
            "Embedder returned a different number of vectors than sections"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        for section, vector in zip(sections, vectors, strict=True):
            if not vector or any(not math.isfinite(float(value)) for value in vector):
                raise ValueError(f"Invalid embedding for {section.chunk_id}")
            record = {
                "chunk_id": section.chunk_id,
                "source_sha256": section.source_sha256,
                "model_name": model_name,
                "vector": [float(value) for value in vector],
            }
            stream.write(json.dumps(record, separators=(",", ":")) + "\n")


def read_embedding_manifest(
    path: Path, sections: Sequence[PolicySection], *, expected_model: str
) -> dict[str, list[float]]:
    """Load vectors and reject stale, mismatched, or mixed-model artifacts."""
    by_id = {section.chunk_id: section for section in sections}
    vectors: dict[str, list[float]] = {}
    dimensions: int | None = None
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                chunk_id = record["chunk_id"]
                section = by_id[chunk_id]
                vector = [float(value) for value in record["vector"]]
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid embedding manifest at {path}:{line_no}"
                ) from exc
            if record.get("model_name") != expected_model:
                raise ValueError(f"Embedding model mismatch for {chunk_id}")
            if record.get("source_sha256") != section.source_sha256:
                raise ValueError(
                    f"Stale embedding: source changed for {chunk_id}; rebuild the index"
                )
            if not vector or any(not math.isfinite(value) for value in vector):
                raise ValueError(f"Invalid vector for {chunk_id}")
            if dimensions is None:
                dimensions = len(vector)
            elif dimensions != len(vector):
                raise ValueError("Embedding vectors have inconsistent dimensions")
            if chunk_id in vectors:
                raise ValueError(f"Duplicate embedding for {chunk_id}")
            vectors[chunk_id] = vector
    if set(vectors) != set(by_id):
        missing = sorted(set(by_id) - set(vectors))
        extra = sorted(set(vectors) - set(by_id))
        raise ValueError(
            f"Embedding manifest does not match sections; missing={missing}, extra={extra}"
        )
    return vectors


class HybridRetriever:
    """Retrieve from BM25 and optional dense vectors, then fuse rankings."""

    def __init__(
        self,
        sections: Sequence[PolicySection],
        *,
        embedder: Embedder | None = None,
        vectors: dict[str, list[float]] | None = None,
        rrf_k: int = 60,
    ):
        if not sections:
            raise ValueError("HybridRetriever requires at least one policy section")
        if (embedder is None) != (vectors is None):
            raise ValueError(
                "Provide both embedder and vectors for dense retrieval, or neither"
            )
        self.sections = list(sections)

        # Boost semantic labels for retrieval without changing cited source text.
        # The heading and file stem are deliberately repeated as lightweight
        # title fields; this helps distinguish, for example, annual-leave carryover
        # from an unused training budget that also does not carry over.
        search_texts = [
            f"{section.doc_id.replace('_', ' ')} {section.heading} {section.heading} {section.text}"
            for section in self.sections
        ]
        self.bm25 = BM25Index(search_texts)
        self.embedder = embedder
        self.vectors = vectors
        self.rrf_k = rrf_k
        if vectors is not None and set(vectors) != {
            section.chunk_id for section in self.sections
        }:
            raise ValueError("Dense vector IDs do not match policy section IDs")

    def retrieve(self, query: str, *, top_k: int = 5) -> list[SearchHit]:
        """Rank sections with Reciprocal Rank Fusion (RRF) and return the top_k.
        I fuse ranks (1 / (rrf_k + rank)) instead of raw BM25 and cosine
        scores because those two scales don't mix cleanly without tuning.
        """
        if not query.strip():
            raise ValueError("query must not be blank")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        bm25_scores = self.bm25.scores(query)
        bm25_order = sorted(
            range(len(self.sections)), key=lambda i: bm25_scores[i], reverse=True
        )
        bm25_order = [i for i in bm25_order if bm25_scores[i] > 0]

        dense_scores: list[float] | None = None
        dense_order: list[int] = []
        if self.embedder is not None and self.vectors is not None:
            query_vectors = self.embedder.encode([query])
            if len(query_vectors) != 1 or not query_vectors[0]:
                raise ValueError("Embedder returned an invalid query vector")
            query_vector = query_vectors[0]
            dense_scores = []
            for section in self.sections:
                vector = self.vectors[section.chunk_id]
                if len(vector) != len(query_vector):
                    raise ValueError("Query and corpus embedding dimensions differ")
                dense_scores.append(_cosine(query_vector, vector))
            dense_order = sorted(
                range(len(self.sections)), key=lambda i: dense_scores[i], reverse=True
            )

        fused: dict[int, float] = {}
        for rank, index in enumerate(bm25_order, start=1):
            fused[index] = fused.get(index, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, index in enumerate(dense_order, start=1):
            fused[index] = fused.get(index, 0.0) + 1.0 / (self.rrf_k + rank)

        ordered = sorted(fused, key=lambda i: fused[i], reverse=True)[:top_k]
        return [
            SearchHit(
                section=self.sections[index],
                bm25_score=bm25_scores[index] if bm25_scores[index] > 0 else None,
                dense_score=dense_scores[index] if dense_scores is not None else None,
                fused_score=fused[index],
            )
            for index in ordered
        ]


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Standard cosine similarity between two equal-length vectors."""
    if len(left) != len(right):
        raise ValueError("Cannot compare vectors with different dimensions")
    left_norm = math.sqrt(sum(float(x) * float(x) for x in left))
    right_norm = math.sqrt(sum(float(x) * float(x) for x in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return sum(float(x) * float(y) for x, y in zip(left, right, strict=True)) / (
        left_norm * right_norm
    )
