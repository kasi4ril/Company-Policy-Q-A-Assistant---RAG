import pytest

from app.schemas import GeneratedAnswer
from app.services.citations import CitationValidationError, validate_citations
from app.services.retrieval import SearchHit
from app.ingestion.parse_policies import PolicySection


def hit():
    source = PolicySection(
        chunk_id="04_business_travel_policy:4:0",
        doc_id="04_business_travel_policy",
        section="4",
        heading="Accommodation",
        text="## 4. Accommodation\n- Domestic hotels: maximum **NGN 80,000 per night**.",
        source_path="policies/04_business_travel_policy.md",
        source_sha256="fingerprint",
    )
    return SearchHit(source, 1.0, 0.9, 0.02)


def test_valid_quote_is_accepted_with_markdown_normalization():
    answer = GeneratedAnswer(
        answered=True,
        answer="The domestic hotel limit is NGN 80,000 per night.",
        citations=[
            {
                "doc_id": "04_business_travel_policy",
                "section": "4",
                "quote": "Domestic hotels: maximum NGN 80,000 per night.",
            }
        ],
    )
    assert validate_citations(answer, [hit()]) == answer.citations


def test_quote_must_be_from_retrieved_text():
    answer = GeneratedAnswer(
        answered=True,
        answer="Hotels cost up to NGN 100,000.",
        citations=[
            {
                "doc_id": "04_business_travel_policy",
                "section": "4",
                "quote": "Domestic hotels: maximum NGN 100,000 per night.",
            }
        ],
    )
    with pytest.raises(CitationValidationError, match="does not match"):
        validate_citations(answer, [hit()])


def test_quote_must_contain_text_after_markdown_normalization():
    answer = GeneratedAnswer(
        answered=True,
        answer="The domestic hotel limit is NGN 80,000 per night.",
        citations=[
            {"doc_id": "04_business_travel_policy", "section": "4", "quote": "*** ---"}
        ],
    )
    with pytest.raises(CitationValidationError, match="quote is empty"):
        validate_citations(answer, [hit()])


def test_model_cannot_cite_a_non_retrieved_section():
    answer = GeneratedAnswer(
        answered=True,
        answer="There is a hotel limit.",
        citations=[
            {
                "doc_id": "04_business_travel_policy",
                "section": "3",
                "quote": "Economy class for all flights of 6 hours or less.",
            }
        ],
    )
    with pytest.raises(CitationValidationError, match="not retrieved"):
        validate_citations(answer, [hit()])


def test_refusal_has_no_citations():
    answer = GeneratedAnswer(
        answered=False,
        answer="The policy documents do not contain information about this.",
        citations=[],
    )
    assert validate_citations(answer, [hit()]) == []
