import json
from pathlib import Path

import pytest

from app.ingestion.parse_policies import PolicySection, load_policy_sections
from app.services.retrieval import (
    BM25Index,
    HybridRetriever,
    read_embedding_manifest,
    tokenize,
)

ROOT = Path(__file__).resolve().parents[2]


class FakeEmbedder:
    def __init__(self, mapping):
        self.mapping = mapping

    def encode(self, texts):
        return [self.mapping[text] for text in texts]


def section(chunk_id, text, doc_id="demo_policy", number="1"):
    return PolicySection(
        chunk_id=chunk_id,
        doc_id=doc_id,
        section=number,
        heading="Test",
        text=text,
        source_path="policies/demo_policy.md",
        source_sha256="abc123",
    )


def test_tokenizer_keeps_currency_and_normalizes_formatted_amounts():
    assert tokenize("NGN 80,000 per night on 31 March") == [
        "ngn",
        "80000",
        "per",
        "night",
        "on",
        "31",
        "march",
    ]


def test_bm25_ranks_exact_policy_terms():
    index = BM25Index(
        [
            "Domestic hotels maximum NGN 80000 per night",
            "Annual leave carry over days",
            "Paternity leave working days",
        ]
    )
    scores = index.scores("domestic hotel NGN 80000")
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]


def test_dense_search_can_find_paraphrased_semantic_match():
    sections = [
        section("leave", "Annual leave and vacation entitlement"),
        section("parental", "Paternity leave for fathers and partners"),
    ]
    embedder = FakeEmbedder({"new dad time off": [0.0, 1.0]})
    vectors = {"leave": [1.0, 0.0], "parental": [0.0, 1.0]}
    hits = HybridRetriever(sections, embedder=embedder, vectors=vectors).retrieve(
        "new dad time off", top_k=2
    )
    assert hits[0].section.chunk_id == "parental"
    assert hits[0].dense_score == pytest.approx(1.0)


def test_hybrid_retrieval_combines_keyword_and_dense_rankings():
    sections = [
        section("keyword", "hotel accommodation business travel"),
        section("semantic", "lodging for an overnight company trip"),
    ]
    embedder = FakeEmbedder({"hotel on a work trip": [0.0, 1.0]})
    vectors = {"keyword": [1.0, 0.0], "semantic": [0.0, 1.0]}
    hits = HybridRetriever(sections, embedder=embedder, vectors=vectors).retrieve(
        "hotel on a work trip", top_k=2
    )
    ids = {hit.section.chunk_id for hit in hits}
    assert ids == {"keyword", "semantic"}
    assert all(hit.fused_score > 0 for hit in hits)


def test_corpus_has_expected_dense_retrieval_targets():
    sections = load_policy_sections(ROOT / "data" / "policies")
    ids = {(s.doc_id, s.section) for s in sections}
    assert ("04_business_travel_policy", "4") in ids
    assert ("08_parental_leave_policy", "2") in ids


def test_embedding_manifest_rejects_source_hash_mismatch(tmp_path: Path):
    policy_section = section("demo_policy:1:0", "## 1. Test\nEvidence")
    manifest = tmp_path / "embeddings.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "chunk_id": policy_section.chunk_id,
                "source_sha256": "outdated",
                "model_name": "test-model",
                "vector": [1.0, 0.0],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Stale embedding"):
        read_embedding_manifest(manifest, [policy_section], expected_model="test-model")
