"""Section-wise resume parsing and scoring against a job description."""

import re

from analyzer.scoring import calculate_tfidf_score

_SECTION_HEADERS: dict[str, tuple[str, ...]] = {
    "skills": ("skills", "technical skills", "core competencies", "technologies"),
    "experience": ("experience", "work experience", "employment", "professional experience"),
    "education": ("education", "academic", "qualifications"),
    "projects": ("projects", "personal projects", "key projects"),
}


def split_resume_sections(text: str) -> dict[str, str]:
    """Split resume text into common sections based on header keywords."""
    sections: dict[str, list[str]] = {key: [] for key in _SECTION_HEADERS}
    current_section: str | None = None

    for line in text.splitlines():
        stripped = line.strip()
        lowered = re.sub(r"[:\-_]+$", "", stripped.lower()).strip()

        matched_section = None
        for section_name, aliases in _SECTION_HEADERS.items():
            if lowered in aliases:
                matched_section = section_name
                break

        if matched_section is not None:
            current_section = matched_section
            continue

        if current_section is not None and stripped:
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
