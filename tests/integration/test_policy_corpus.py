from pathlib import Path

from app.ingestion.parse_policies import load_policy_sections

ROOT = Path(__file__).resolve().parents[2]


def test_corpus_contains_source_sections_for_key_evaluation_questions():
    sections = load_policy_sections(ROOT / "data" / "policies")
    keys = {(section.doc_id, section.section) for section in sections}
    assert ("01_annual_leave_policy", "5") in keys
    assert ("04_business_travel_policy", "4") in keys
    assert ("05_expense_reimbursement_policy", "3") in keys
    assert ("07_learning_and_development_policy", "4") in keys
    assert ("08_parental_leave_policy", "2") in keys
