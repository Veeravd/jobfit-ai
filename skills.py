"""Skill extraction for JobFit AI using an editable JSON skills list."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

DEFAULT_SKILLS_PATH = Path(__file__).resolve().parent / "skills_list.json"

# Terms that look like everyday words/initials, so we match exact case.
CASE_SENSITIVE_TERMS = {"R", "Go"}


def load_skills(path: str | Path = DEFAULT_SKILLS_PATH) -> dict[str, list[str]]:
    """Load canonical skill names and their optional aliases from JSON."""
    skills_path = Path(path)
    if not skills_path.exists():
        raise FileNotFoundError(f"Skills file not found: {skills_path}")

    data = json.loads(skills_path.read_text(encoding="utf-8"))
    raw_skills = data.get("skills", {})
    if not isinstance(raw_skills, dict):
        raise ValueError("Invalid skills file format: 'skills' must be a JSON object.")

    return raw_skills


def build_skill_pattern(term: str) -> re.Pattern[str]:
    """Compile a whole-word regex pattern for one skill term."""
    clean_term = term.strip()
    parts = [re.escape(part) for part in clean_term.split()]
    escaped = r"\s+".join(parts)

    lower_term = clean_term.lower()
    if lower_term == "c":
        prefix = r"(?<![A-Za-z0-9_-])"
        suffix = r"(?![A-Za-z0-9_+#])(?![-\s]sharp\b)"
    elif clean_term == "R":
        prefix = r"(?<![A-Za-z0-9_.&])"
        suffix = r"(?![A-Za-z0-9_+#&])(?!(?:\s*&\s*D\b))(?!(?:\.\s*[A-Z](?:[a-z]|\.)))"
    else:
        prefix = r"(?<![A-Za-z0-9_])"
        suffix = r"(?![A-Za-z0-9_+#])"

    flags = 0 if clean_term in CASE_SENSITIVE_TERMS else re.IGNORECASE
    return re.compile(f"{prefix}{escaped}{suffix}", flags)


def extract_skills(
    text: str,
    skills_map: dict[str, list[str]] | None = None,
) -> list[str]:
    """Return sorted unique canonical skills found in the given text."""
    if not text or not text.strip():
        return []

    if skills_map is None:
        skills_map = load_skills()

    found: set[str] = set()

    for canonical_name, aliases in skills_map.items():
        terms_to_check = [canonical_name, *aliases]
        for term in terms_to_check:
            if not term or not term.strip():
                continue
            pattern = build_skill_pattern(term)
            if pattern.search(text):
                found.add(canonical_name)
                break

    return sorted(found)


def main() -> None:
    """Simple CLI check: python skills.py path/to/resume.pdf"""
    if len(sys.argv) < 2:
        print("Usage: python skills.py <path-to-pdf>")
        sys.exit(1)

    from reader import ResumeReadError, extract_text_from_pdf

    try:
        resume_text = extract_text_from_pdf(sys.argv[1])
    except ResumeReadError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)

    skills = extract_skills(resume_text)
    print(f"=== EXTRACTED SKILLS ({len(skills)}) ===")
    print(", ".join(skills) if skills else "No skills found.")


if __name__ == "__main__":
    main()
