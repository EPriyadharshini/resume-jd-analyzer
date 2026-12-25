"""Unit tests for skills extraction and match scoring."""

import pytest

from analyzer.scoring import (
    calculate_keyword_score,
    calculate_match_score,
    calculate_tfidf_score,
)
from analyzer.skills import extract_skills


def test_extract_skills_word_boundary_and_case_insensitive() -> None:
    """Ensure skills match case-insensitively and respect word boundaries."""
    text = "Experienced in PYTHON, Go, and SQL, plus JavaScript."
    skills = extract_skills(text)
    assert "python" in skills
    assert "go" in skills
    assert "sql" in skills
    assert "java" not in skills


def test_extract_skills_aliases() -> None:
    """Ensure aliases like js, reactjs, node, and postgres resolve to canonical names."""
    text = "Built apps with JS, ReactJS, Node, and Postgres."
    skills = extract_skills(text)
    assert "javascript" in skills
    assert "react" in skills
    assert "node.js" in skills
    assert "postgresql" in skills


def test_calculate_keyword_score_empty_jd() -> None:
    """Return 0.0 when job description has no recognized skills."""
    assert calculate_keyword_score({"python", "sql"}, set()) == 0.0


def test_calculate_keyword_score_partial_match() -> None:
    """Compute exact percentage of JD skills present in resume."""
    resume_skills = {"python", "docker"}
    jd_skills = {"python", "docker", "kubernetes", "aws"}
    assert calculate_keyword_score(resume_skills, jd_skills) == pytest.approx(50.0)


def test_calculate_tfidf_score_identical_and_empty() -> None:
    """Identical texts should score ~100 and empty text should score 0."""
    assert calculate_tfidf_score("", "python developer") == 0.0
    score = calculate_tfidf_score(
        "Python backend developer with FastAPI and PostgreSQL",
        "Python backend developer with FastAPI and PostgreSQL",
    )
    assert score == pytest.approx(100.0, abs=0.1)


def test_calculate_match_score_overall_breakdown() -> None:
    """Verify overall score weighting and matched/missing skill lists."""
    resume = "Python developer experienced with FastAPI, PostgreSQL, and Docker."
    jd = "Looking for a Python developer with FastAPI, PostgreSQL, Docker, and Kubernetes."
    result = calculate_match_score(resume, jd)

    assert result.matched_skills == ["docker", "fastapi", "postgresql", "python"]
    assert result.missing_skills == ["kubernetes"]
    assert result.keyword_score == pytest.approx(80.0)
    expected_overall = round(0.6 * result.keyword_score + 0.4 * result.tfidf_score, 1)
    assert result.overall_score == pytest.approx(expected_overall, abs=0.2)


def test_extract_skills_no_false_positives_for_go_c_r() -> None:
    """Lowercase prose 'go', 'c', 'r', and C++/C#/R&D/Go to market should not false-match."""
    prose = "Ready to go on a trip, option c or r."
    assert extract_skills(prose) == set()

    assert "c" not in extract_skills("Experienced in C++ and C#.")
    assert "r" not in extract_skills("Led R&D initiatives.")
    assert "go" not in extract_skills("Go to market strategy.")

    assert extract_skills("Skills: C, R, Go") == {"c", "r", "go"}
