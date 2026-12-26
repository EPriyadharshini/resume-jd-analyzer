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


_CUSTOM_SKILL_PATTERNS: dict[str, re.Pattern[str]] = {
    "go": re.compile(
        r"(?<!\w)Go(?!\w)(?!\s+(?:to|through|over|for|into|on|with|back|ahead|up|down|out|away|beyond)\b)"
    ),
    "c": re.compile(r"(?<!\w)C(?![\w+#])"),
    "r": re.compile(r"(?<!\w)R(?![\w&])"),
}


def _compile_skill_pattern(term: str) -> re.Pattern[str]:
    """Compile a word-boundary regex for a skill term (with custom rules for ambiguous short names)."""
    if term in _CUSTOM_SKILL_PATTERNS:
        return _CUSTOM_SKILL_PATTERNS[term]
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


_BULLET_START_RE = re.compile(r"^\s*(?:[-*]\s+|[•●○▪▫‣◦➢–—]\s*)")


def _split_evidence_units(text: str) -> list[str]:
    """Join wrapped PDF lines into full sentences or bullet points."""
    units: list[str] = []
    buffer: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if buffer:
                units.append(" ".join(buffer))
                buffer = []
            continue

        if _BULLET_START_RE.match(line) and buffer:
            units.append(" ".join(buffer))
            buffer = [line]
        else:
            buffer.append(line)
            if line.endswith((".", "!", "?")):
                units.append(" ".join(buffer))
                buffer = []

    if buffer:
        units.append(" ".join(buffer))
    return units


def extract_skills_with_evidence(
    text: str,
    skills_path: Path = _SKILLS_PATH,
) -> dict[str, list[str]]:
    """Extract canonical skills mapped to the full sentence or bullet where each was found."""
    if not text or not text.strip():
        return {}

    canonical_skills, aliases = load_skills_data(skills_path)
    patterns: list[tuple[str, re.Pattern[str]]] = [
        (skill, _compile_skill_pattern(skill)) for skill in canonical_skills
    ] + [
        (target, _compile_skill_pattern(alias)) for alias, target in aliases.items()
    ]

    evidence: dict[str, list[str]] = {}
    for unit in _split_evidence_units(text):
        for canonical, pattern in patterns:
            if pattern.search(unit):
                lines = evidence.setdefault(canonical, [])
                if unit not in lines:
                    lines.append(unit)

    return evidence
