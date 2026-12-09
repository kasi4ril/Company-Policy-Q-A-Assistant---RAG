"""Validate model citations against the exact retrieved policy evidence."""

from __future__ import annotations

import re
from typing import Sequence

from app.schemas import Citation, GeneratedAnswer
from app.services.retrieval import SearchHit

MARKDOWN_MARKS = re.compile(r"[*#-]")
WHITESPACE = re.compile(r"\s+")


class CitationValidationError(ValueError):
    """Generated citation does not match a retrieved source section."""


def normalize_for_contract_check(text: str) -> str:
    """Normalize only differences the assessment contract ignores."""
    without_markdown_marks = MARKDOWN_MARKS.sub("", text)
    return WHITESPACE.sub(" ", without_markdown_marks).strip()


def validate_citations(
    output: GeneratedAnswer, hits: Sequence[SearchHit]
) -> list[Citation]:
    """Require every returned citation to match a retrieved section and quote."""
    if not output.answered:
        if output.citations:
            raise CitationValidationError("A refusal must have an empty citation list")
        return []
    if not output.citations:
        raise CitationValidationError(
            "An answered response needs at least one citation"
        )

    allowed = {
        (hit.section.doc_id, hit.section.section): hit.section.text for hit in hits
    }
    for citation in output.citations:
        source = allowed.get((citation.doc_id, citation.section))
        if source is None:
            raise CitationValidationError(
                "Citation refers to evidence that was not retrieved"
            )
        quote = normalize_for_contract_check(citation.quote)
        if not quote:
            raise CitationValidationError("Citation quote is empty")
        if quote not in normalize_for_contract_check(source):
            raise CitationValidationError(
                "Citation quote does not match the source text"
            )
    return output.citations
