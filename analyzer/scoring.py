"""Scoring logic combining keyword overlap and TF-IDF cosine similarity."""

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from analyzer.preprocess import preprocess_text
from analyzer.skills import extract_skills

KEYWORD_WEIGHT = 0.6
TFIDF_WEIGHT = 0.4


@dataclass(frozen=True)
class MatchResult:
    """Structured result of comparing a resume against a job description."""

    overall_score: float
    keyword_score: float
    tfidf_score: float
    matched_skills: list[str]
    missing_skills: list[str]


def calculate_keyword_score(resume_skills: set[str], jd_skills: set[str]) -> float:
    """Compute percentage of job description skills present in the resume."""
    if not jd_skills:
        return 0.0
    matched = resume_skills & jd_skills
    return (len(matched) / len(jd_skills)) * 100.0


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
    """Compute overall Resume-JD Match Score and skill breakdown."""
    resume_skills = extract_skills(resume_text)
    jd_skills = extract_skills(jd_text)

    keyword_score = calculate_keyword_score(resume_skills, jd_skills)
    tfidf_score = calculate_tfidf_score(resume_text, jd_text)
    overall_score = KEYWORD_WEIGHT * keyword_score + TFIDF_WEIGHT * tfidf_score

    matched_skills = sorted(resume_skills & jd_skills)
    missing_skills = sorted(jd_skills - resume_skills)

    return MatchResult(
        overall_score=round(overall_score, 1),
        keyword_score=round(keyword_score, 1),
        tfidf_score=round(tfidf_score, 1),
        matched_skills=matched_skills,
        missing_skills=missing_skills,
    )
