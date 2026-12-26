"""Experience and seniority extraction for resume vs job description."""

import re
from dataclasses import dataclass
from datetime import datetime

_JD_YEARS_RE = re.compile(r"(\d+)\s*\+?\s*(?:years?|yrs?)\b", re.IGNORECASE)
_RESUME_YEARS_RE = re.compile(r"(\d+)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?experience", re.IGNORECASE)
_DATE_RANGE_RE = re.compile(
    r"(19\d{2}|20\d{2})\s*[-–—to]+\s*(19\d{2}|20\d{2}|present|current)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExperienceCheckResult:
    """Comparison of JD required years vs resume experience years."""

    jd_required_years: int | None
    resume_years: int | None
    meets_requirement: bool | None


def extract_jd_required_years(jd_text: str) -> int | None:
    """Extract the highest minimum years of experience mentioned in a JD."""
    matches = [int(m.group(1)) for m in _JD_YEARS_RE.finditer(jd_text)]
    return max(matches) if matches else None


def extract_resume_years(resume_text: str) -> int | None:
    """Estimate years of experience from explicit mentions or year date ranges."""
    explicit = [int(m.group(1)) for m in _RESUME_YEARS_RE.finditer(resume_text)]
    current_year = datetime.now().year
    span_years = 0
    for start_str, end_str in _DATE_RANGE_RE.findall(resume_text):
        start = int(start_str)
        end = current_year if end_str.lower() in ("present", "current") else int(end_str)
        if end >= start:
            span_years += end - start

    candidates = explicit + ([span_years] if span_years > 0 else [])
    return max(candidates) if candidates else None


def check_experience(resume_text: str, jd_text: str) -> ExperienceCheckResult:
    """Compare resume experience years against JD requirement."""
    jd_years = extract_jd_required_years(jd_text)
    resume_years = extract_resume_years(resume_text)
    meets = None
    if jd_years is not None and resume_years is not None:
        meets = resume_years >= jd_years
    return ExperienceCheckResult(
        jd_required_years=jd_years,
        resume_years=resume_years,
        meets_requirement=meets,
    )
