"""Section-wise resume parsing and scoring against a job description."""

import re

from analyzer.scoring import calculate_tfidf_score

_SECTION_HEADERS: dict[str, tuple[str, ...]] = {
    "skills": (
        "skills",
        "technical skills",
        "core competencies",
        "technologies",
        "tech stack",
        "technical proficiencies",
    ),
    "experience": (
        "experience",
        "work experience",
        "employment",
        "professional experience",
        "work history",
        "career history",
    ),
    "education": (
        "education",
        "academic",
        "academic background",
        "qualifications",
        "certifications",
    ),
    "projects": (
        "projects",
        "personal projects",
        "key projects",
        "selected projects",
    ),
}


def _match_inline_header(line: str) -> tuple[str | None, str]:
    """Match standalone or inline section headers (e.g. 'Skills: Python, SQL' or '1. Experience')."""
    cleaned = re.sub(r"^[\d\.\)\-\*\#\s]+", "", line.strip())
    if ":" in cleaned:
        prefix, rest = cleaned.split(":", 1)
        candidate = prefix.strip().lower()
        for section_name, aliases in _SECTION_HEADERS.items():
            if candidate in aliases:
                return section_name, rest.strip()

    lowered = re.sub(r"[:\-_]+$", "", cleaned.lower()).strip()
    for section_name, aliases in _SECTION_HEADERS.items():
        if lowered in aliases:
            return section_name, ""
    return None, ""


def split_resume_sections(text: str) -> dict[str, str]:
    """Split resume text into common sections, supporting standalone and inline headers."""
    sections: dict[str, list[str]] = {key: [] for key in _SECTION_HEADERS}
    current_section: str | None = None

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        matched_section, inline_content = _match_inline_header(stripped)
        if matched_section is not None:
            current_section = matched_section
            if inline_content:
                sections[current_section].append(inline_content)
            continue

        if current_section is not None:
            sections[current_section].append(stripped)

    return {name: "\n".join(lines) for name, lines in sections.items()}


def score_sections(resume_text: str, jd_text: str) -> dict[str, float]:
    """Compute TF-IDF similarity score for each detected resume section against the JD."""
    sections = split_resume_sections(resume_text)
    scores: dict[str, float] = {}
    for name, content in sections.items():
        if content.strip():
            scores[name] = round(calculate_tfidf_score(content, jd_text), 1)
        else:
            scores[name] = 0.0
    return scores
