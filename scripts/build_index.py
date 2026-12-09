"""Build an inspectable section-level corpus manifest (retrieval comes next)."""

from __future__ import annotations

from pathlib import Path

from app.ingestion.chunking import chunk_sections
from app.ingestion.parse_policies import load_policy_sections, write_sections_jsonl

ROOT = Path(__file__).resolve().parents[1]
POLICIES_DIR = ROOT / "data" / "policies"
OUTPUT = ROOT / "indexes" / "policy_sections.jsonl"


def main() -> None:
    # Parsing the policy Markdown files and save indexes/policy_sections.jsonl.

    sections = chunk_sections(load_policy_sections(POLICIES_DIR))
    write_sections_jsonl(sections, OUTPUT)
    doc_count = len(list(POLICIES_DIR.glob("*.md")))
    print(
        f"Loaded {doc_count} policies; wrote {len(sections)} section chunks to {OUTPUT}"
    )


if __name__ == "__main__":
    main()
