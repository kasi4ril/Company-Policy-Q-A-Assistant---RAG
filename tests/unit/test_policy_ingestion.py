from pathlib import Path

from app.ingestion.chunking import chunk_sections
from app.ingestion.parse_policies import load_policy_sections, parse_policy

ROOT = Path(__file__).resolve().parents[2]
POLICIES_DIR = ROOT / "data" / "policies"


def test_all_ten_policies_load_and_have_stable_ids():
    sections = load_policy_sections(POLICIES_DIR)
    assert len(list(POLICIES_DIR.glob("*.md"))) == 10
    assert sections
    assert all(section.doc_id.endswith("_policy") for section in sections)
    assert all(
        section.chunk_id == f"{section.doc_id}:{section.section}:0"
        for section in sections
    )


def test_section_parse_preserves_exact_citable_text():
    path = POLICIES_DIR / "04_business_travel_policy.md"
    sections = parse_policy(path, data_root=POLICIES_DIR.parent)
    accommodation = next(section for section in sections if section.section == "4")
    source = path.read_text(encoding="utf-8")
    exact_quote = "Domestic hotels: maximum **NGN 80,000 per night**."
    assert exact_quote in source
    assert exact_quote in accommodation.text
    assert accommodation.heading == "Accommodation"
    assert accommodation.doc_id == "04_business_travel_policy"


def test_chunking_keeps_each_policy_section_whole():
    sections = load_policy_sections(POLICIES_DIR)
    chunks = chunk_sections(sections)
    assert len(chunks) == len(sections)
    assert all(chunk.text.startswith("## ") for chunk in chunks)
