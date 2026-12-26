"""Resume format and quality checks."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class FormatCheckResult:
    """Results of basic resume formatting and completeness checks."""

    word_count: int
    has_email: bool
    has_phone: bool
    has_linkedin: bool
    has_bullets: bool
    warnings: list[str]


def check_resume_format(text: str) -> FormatCheckResult:
    """Inspect extracted resume text for common formatting and completeness issues."""
    words = text.split()
    word_count = len(words)

    has_email = bool(re.search(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+", text))
    has_phone = bool(re.search(r"(\+?\d[\d\s\-\(\)]{7,}\d)", text))
    has_linkedin = bool(re.search(r"linkedin\.com|linkedin\s*/\s*in/", text, re.IGNORECASE))
    has_bullets = bool(
        re.search(r"(?m)^\s*(?:[-*]\s+|[•●○▪▫‣◦➢–—]\s*)", text)
    )

    warnings: list[str] = []
    if word_count < 150:
        warnings.append("Resume looks too short (< 150 words). Consider adding more detail.")
    elif word_count > 1200:
        warnings.append("Resume looks long (> 1200 words). Consider tightening to 1-2 pages.")

    if not has_email:
        warnings.append("No email address detected.")
    if not has_phone:
        warnings.append("No phone number detected.")
    if not has_bullets:
        warnings.append("No bullet points detected; bullets improve readability.")

    return FormatCheckResult(
        word_count=word_count,
        has_email=has_email,
        has_phone=has_phone,
        has_linkedin=has_linkedin,
        has_bullets=has_bullets,
        warnings=warnings,
    )
