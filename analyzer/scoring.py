"""Scoring logic combining weighted keyword overlap and TF-IDF cosine similarity."""

import re
from dataclasses import dataclass, field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from analyzer.preprocess import preprocess_text
from analyzer.skills import extract_skills, extract_skills_with_evidence

KEYWORD_WEIGHT = 0.6
TFIDF_WEIGHT = 0.4
REQUIRED_SKILL_WEIGHT = 1.0
NICE_TO_HAVE_SKILL_WEIGHT = 0.4

_NICE_TO_HAVE_RE = re.compile(
    r"^\s*(?:nice[\s\-]to[\s\-]have|preferred(?:\s+skills|\s+qualifications)?|bonus(?:\s+skills)?|good to have|optional|desired)\s*[:\-]?\s*$",
    re.IGNORECASE,
)
_NICE_TO_HAVE_INLINE_RE = re.compile(
    r"^\s*(?:nice[\s\-]to[\s\-]have|preferred|bonus|good to have|optional)\s*:",
    re.IGNORECASE,
)
_SECTION_BREAK_RE = re.compile(
    r"^\s*(?:required|requirements|must[\s\-]have|qualifications|core skills|responsibilities|what you(?:'ll| will) do|about (?:us|the role)|benefits|overview)\s*[:\-]?\s*$",
    re.IGNORECASE,
)
_INLINE_NICE_PHRASE_RE = re.compile(
    r"\b(?:is\s+a\s+plus|as\s+a\s+plus|nice[\s\-]to[\s\-]have|preferred|bonus|optional)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MatchResult:
    """Structured result of comparing a resume against a job description."""

    overall_score: float
    keyword_score: float
    tfidf_score: float
    matched_skills: list[str]
    missing_skills: list[str]
    matched_required: list[str] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)
    matched_nice_to_have: list[str] = field(default_factory=list)
    missing_nice_to_have: list[str] = field(default_factory=list)
    skill_evidence: dict[str, list[str]] = field(default_factory=dict)


def split_jd_requirements(jd_text: str) -> tuple[set[str], set[str]]:
    """Split JD skills into (required_skills, nice_to_have_skills)."""
    required_lines: list[str] = []
    nice_lines: list[str] = []
    in_nice_section = False

    for line in jd_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if _NICE_TO_HAVE_RE.match(stripped) or _NICE_TO_HAVE_INLINE_RE.match(stripped):
            in_nice_section = True
            nice_lines.append(stripped)
            continue
        if _SECTION_BREAK_RE.match(stripped):
            in_nice_section = False
            required_lines.append(stripped)
            continue
        if _INLINE_NICE_PHRASE_RE.search(stripped):
            nice_lines.append(stripped)
            continue
        if in_nice_section:
            nice_lines.append(stripped)
        else:
            required_lines.append(stripped)

    required_skills = extract_skills("\n".join(required_lines))
    nice_skills = extract_skills("\n".join(nice_lines)) - required_skills
    return required_skills, nice_skills


def extract_jd_alternative_groups(jd_text: str) -> list[set[str]]:
    """Find skill alternative groups like 'Next.js or Vite' in JD text."""
    groups: list[set[str]] = []
    for match in re.finditer(r"([^\n,;.]+?)\s+\bor\b\s+([^\n,;.]+)", jd_text, re.IGNORECASE):
        left_skills = extract_skills(match.group(1))
        right_skills = extract_skills(match.group(2))
        if left_skills and right_skills:
            groups.append(left_skills | right_skills)
    return groups


def calculate_keyword_score(resume_skills: set[str], jd_skills: set[str]) -> float:
    """Compute percentage of job description skills present in the resume."""
    if not jd_skills:
        return 0.0
    matched = resume_skills & jd_skills
    return (len(matched) / len(jd_skills)) * 100.0


def calculate_weighted_keyword_score(
    resume_skills: set[str],
    required_skills: set[str],
    nice_skills: set[str],
) -> float:
    """Compute weighted keyword score where required skills count more than nice-to-have."""
    total_weight = (
        len(required_skills) * REQUIRED_SKILL_WEIGHT
        + len(nice_skills) * NICE_TO_HAVE_SKILL_WEIGHT
    )
    if total_weight == 0.0:
        return 0.0
    matched_weight = (
        len(resume_skills & required_skills) * REQUIRED_SKILL_WEIGHT
        + len(resume_skills & nice_skills) * NICE_TO_HAVE_SKILL_WEIGHT
    )
    return (matched_weight / total_weight) * 100.0


def calculate_tfidf_score(resume_text: str, jd_text: str) -> float:
    """Compute TF-IDF cosine similarity percentage between resume and JD."""
    clean_resume = preprocess_text(resume_text)
    clean_jd = preprocess_text(jd_text)

    if not clean_resume or not clean_jd:
        return 0.0

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform([clean_resume, clean_jd])
    similarity = float(cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0])
    return max(0.0, min(100.0, similarity * 100.0))


def calculate_match_score(resume_text: str, jd_text: str) -> MatchResult:
    """Compute overall Resume-JD Match Score, requirement breakdown, and evidence."""
    skill_evidence = extract_skills_with_evidence(resume_text)
    resume_skills = set(skill_evidence.keys())
    required_skills, nice_skills = split_jd_requirements(jd_text)
    for group in extract_jd_alternative_groups(jd_text):
        if resume_skills & group:
            satisfied_alts = group - resume_skills
            required_skills -= satisfied_alts
            nice_skills -= satisfied_alts

    all_jd_skills = required_skills | nice_skills

    keyword_score = calculate_weighted_keyword_score(
        resume_skills, required_skills, nice_skills
    )
    tfidf_score = calculate_tfidf_score(resume_text, jd_text)
    overall_score = KEYWORD_WEIGHT * keyword_score + TFIDF_WEIGHT * tfidf_score

    return MatchResult(
        overall_score=round(overall_score, 1),
        keyword_score=round(keyword_score, 1),
        tfidf_score=round(tfidf_score, 1),
        matched_skills=sorted(resume_skills & all_jd_skills),
        missing_skills=sorted(all_jd_skills - resume_skills),
        matched_required=sorted(resume_skills & required_skills),
        missing_required=sorted(required_skills - resume_skills),
        matched_nice_to_have=sorted(resume_skills & nice_skills),
        missing_nice_to_have=sorted(nice_skills - resume_skills),
        skill_evidence={
            skill: skill_evidence[skill]
            for skill in sorted(resume_skills & all_jd_skills)
        },
    )


def rank_job_descriptions(
    resume_text: str,
    jds: list[tuple[str, str]],
) -> list[dict[str, object]]:
    """Rank multiple (title, jd_text) pairs against a single resume."""
    ranked: list[dict[str, object]] = []
    for title, jd_text in jds:
        if not jd_text.strip():
            continue
        res = calculate_match_score(resume_text, jd_text)
        ranked.append(
            {
                "Job Title": title.strip() or "Untitled JD",
                "Match Score (%)": res.overall_score,
                "Keyword Score (%)": res.keyword_score,
                "TF-IDF (%)": res.tfidf_score,
                "Matched Skills": len(res.matched_skills),
                "Missing Required": len(res.missing_required),
            }
        )
    ranked.sort(key=lambda row: float(row["Match Score (%)"]), reverse=True)
    return ranked
