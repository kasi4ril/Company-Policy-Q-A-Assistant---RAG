"""Parse source Markdown into section-level evidence records.
For this assessment corpus, numbered Markdown H2 headings define evidence
boundaries. We retain the original text verbatim so later citation checks can
compare generated quotes against the exact source.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import re

SECTION_HEADING = re.compile(
    r"^##\s+(?P<section>\d+)\.\s+(?P<heading>.+?)\s*$", re.MULTILINE
)


@dataclass(frozen=True)
class PolicySection:
    """One numbered H2 section from a policy file.
    I use `<doc_id>:<section>:0` as the chunk_id and keep the file's SHA-256
    hash so we catch stale embeddings right away if a policy file is edited.
    """

    chunk_id: str
    doc_id: str
    section: str
    heading: str
    text: str
    source_path: str
    source_sha256: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def parse_policy(path: Path, *, data_root: Path | None = None) -> list[PolicySection]:
    """Return one evidence record per numbered H2 section in a policy file."""

    source_bytes = path.read_bytes()
    source = source_bytes.decode("utf-8")
    source_digest = sha256(source_bytes).hexdigest()
    matches = list(SECTION_HEADING.finditer(source))
    if not matches:
        raise ValueError(f"No numbered level-2 policy sections found in {path}")

    doc_id = path.stem
    if data_root is None:
        source_path = path.as_posix()
    else:
        source_path = path.resolve().relative_to(data_root.resolve()).as_posix()

    sections: list[PolicySection] = []
    for index, match in enumerate(matches):
        section_end = (
            matches[index + 1].start() if index + 1 < len(matches) else len(source)
        )

        # Keep the heading and body exactly as present in the policy file.
        raw_text = source[match.start() : section_end].strip()
        if not raw_text:
            continue
        section_no = match.group("section")
        sections.append(
            PolicySection(
                chunk_id=f"{doc_id}:{section_no}:0",
                doc_id=doc_id,
                section=section_no,
                heading=match.group("heading").strip(),
                text=raw_text,
                source_path=source_path,
                source_sha256=source_digest,
            )
        )
    return sections


def load_policy_sections(policies_dir: Path) -> list[PolicySection]:
    """Load all policy Markdown files in deterministic filename order."""
    if not policies_dir.is_dir():
        raise FileNotFoundError(f"Policy directory not found: {policies_dir}")
    paths = sorted(policies_dir.glob("*.md"))
    if not paths:
        raise ValueError(f"No Markdown policy files found in {policies_dir}")

    sections: list[PolicySection] = []
    for path in paths:
        sections.extend(parse_policy(path, data_root=policies_dir.parent))
    return sections


def write_sections_jsonl(sections: list[PolicySection], output_path: Path) -> None:
    """Write deterministic JSONL records for inspection/debugging."""
    import json

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        for section in sections:
            output.write(json.dumps(section.to_dict(), ensure_ascii=False) + "\n")
