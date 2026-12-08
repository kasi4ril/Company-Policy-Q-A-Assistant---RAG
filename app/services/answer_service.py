"""Orchestrate retrieval, generation, refusal, and citation validation."""
from __future__ import annotations
import logging
import os
from pathlib import Path

from app.config import get_llm_settings
from app.ingestion.chunking import chunk_sections
from app.ingestion.parse_policies import load_policy_sections
from app.schemas import AskResponse
from app.services.citations import validate_citations
from app.services.generation import OpenAICompatibleChatClient
from app.services.prompts import SYSTEM_PROMPT, build_user_prompt
from app.services.retrieval import (
    HybridRetriever,
    SentenceTransformerEmbedder,
    read_embedding_manifest,
)

LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]


class AnswerService:
    """Ties retrieval, the LLM call, and citation verification together."""

    def __init__(self, retriever: HybridRetriever, llm: OpenAICompatibleChatClient):
        self.retriever = retriever
        self.llm = llm

    async def answer(self, question: str) -> AskResponse:
        """Find relevant policy sections and return a verified answer or refusal."""
        hits = self.retriever.retrieve(question, top_k=5)
        if not hits:
            # No lexical evidence at all: fail closed without asking the model.
            return AskResponse(
                question=question,
                answered=False,
                answer="The policy documents do not contain information about this.",
                citations=[],
            )

        generated = await self.llm.generate_json(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=build_user_prompt(question, hits),
        )
        citations = validate_citations(generated, hits)
        return AskResponse(
            question=question,
            answered=generated.answered,
            answer=generated.answer,
            citations=citations,
        )


def build_default_answer_service() -> AnswerService:
    """Build service from source files and optional precomputed dense vectors."""
    policies_dir = ROOT / "data" / "policies"
    sections = chunk_sections(load_policy_sections(policies_dir))
    embedding_path = ROOT / "indexes" / "policy_embeddings.jsonl"
    embedding_model = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedder = None
    vectors = None
    if embedding_path.exists():
        embedder = SentenceTransformerEmbedder(embedding_model)
        vectors = read_embedding_manifest(
            embedding_path, sections, expected_model=embedding_model
        )
    else:
        LOGGER.info("Dense embeddings not built; using BM25 retrieval only")
    retriever = HybridRetriever(sections, embedder=embedder, vectors=vectors)
    llm = OpenAICompatibleChatClient(get_llm_settings())
    return AnswerService(retriever, llm)
