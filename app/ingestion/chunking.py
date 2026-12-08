"""Section-aware chunking policy for the supplied, short Markdown documents."""
from app.ingestion.parse_policies import PolicySection


def chunk_sections(sections: list[PolicySection]) -> list[PolicySection]:
    """Use each numbered section as one chunk for this small corpus.

    Keeping each section whole preserves qualifications and exceptions and
    gives citations a direct source section. If future documents contain very
    long sections, add subchunking here while preserving source offsets.
    """
    return [section for section in sections if section.text.strip()]
