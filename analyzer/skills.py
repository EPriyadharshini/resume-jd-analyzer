"""Skill loading and word-boundary skill extraction with alias resolution."""

import json
import re
from pathlib import Path

_SKILLS_PATH = Path(__file__).resolve().parent.parent / "data" / "skills.json"


def load_skills_data(skills_path: Path = _SKILLS_PATH) -> tuple[set[str], dict[str, str]]:
    """Load canonical skills and alias mappings from JSON."""
    with skills_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    canonical_skills: set[str] = set()
    for category, items in data.items():
        if category == "aliases":
            continue
        for skill in items:
            canonical_skills.add(skill.lower())

    aliases: dict[str, str] = {
        alias.lower(): target.lower()
        for alias, target in data.get("aliases", {}).items()
    }
    return canonical_skills, aliases


_CASE_SENSITIVE_SKILLS: dict[str, str] = {
    "go": "Go",
    "c": "C",
    "r": "R",
}


def _compile_skill_pattern(term: str) -> re.Pattern[str]:
    """Compile a word-boundary regex for a skill term (case-sensitive for ambiguous short names)."""
    if term in _CASE_SENSITIVE_SKILLS:
        exact = re.escape(_CASE_SENSITIVE_SKILLS[term])
        return re.compile(rf"(?<!\w){exact}(?!\w)")
    escaped = re.escape(term)
    return re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)


def extract_skills(
    text: str,
    skills_path: Path = _SKILLS_PATH,
) -> set[str]:
    """Extract canonical skills from text using word-boundary and alias matching."""
    if not text or not text.strip():
        return set()

    canonical_skills, aliases = load_skills_data(skills_path)
    matched: set[str] = set()

    for skill in canonical_skills:
        if _compile_skill_pattern(skill).search(text):
            matched.add(skill)

    for alias, target in aliases.items():
        if _compile_skill_pattern(alias).search(text):
            matched.add(target)

    return matched
