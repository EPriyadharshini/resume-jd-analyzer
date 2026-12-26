"""Unit tests for skills extraction and match scoring."""

import pytest

from analyzer.scoring import (
    calculate_keyword_score,
    calculate_match_score,
    calculate_tfidf_score,
    rank_job_descriptions,
    split_jd_requirements,
)
from analyzer.skills import extract_skills, extract_skills_with_evidence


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


def test_extract_skills_with_evidence() -> None:
    """Verify each matched skill includes the resume line where it was found."""
    resume = "Built REST APIs with FastAPI.\nDeployed services using Docker."
    evidence = extract_skills_with_evidence(resume)
    assert evidence["fastapi"] == ["Built REST APIs with FastAPI."]
    assert evidence["docker"] == ["Deployed services using Docker."]


def test_required_vs_nice_to_have_weighting() -> None:
    """Missing a required skill should hurt more than missing a nice-to-have skill."""
    jd = (
        "Required:\nPython, FastAPI\n"
        "Nice to have:\nKubernetes"
    )
    req, nice = split_jd_requirements(jd)
    assert req == {"python", "fastapi"}
    assert nice == {"kubernetes"}

    missing_nice = calculate_match_score("Python, FastAPI", jd)
    missing_req = calculate_match_score("Python, Kubernetes", jd)
    assert missing_nice.keyword_score > missing_req.keyword_score
    assert missing_nice.missing_nice_to_have == ["kubernetes"]
    assert missing_req.missing_required == ["fastapi"]


def test_rank_job_descriptions() -> None:
    """Verify multiple JDs are ranked descending by Match Score."""
    resume = "Python developer with FastAPI, PostgreSQL, and Docker."
    jds = [
        ("Frontend Role", "React, TypeScript, CSS"),
        ("Backend Role", "Python, FastAPI, PostgreSQL"),
    ]
    ranked = rank_job_descriptions(resume, jds)
    assert len(ranked) == 2
    assert ranked[0]["Job Title"] == "Backend Role"
    assert ranked[0]["Match Score (%)"] > ranked[1]["Match Score (%)"]


def test_plus_in_sentence_does_not_start_nice_to_have() -> None:
    """The word 'plus' in a normal sentence must not mark skills as nice-to-have."""
    jd = "Must know Python, plus strong Docker and PostgreSQL skills."
    req, nice = split_jd_requirements(jd)
    assert req == {"python", "docker", "postgresql"}
    assert nice == set()


def test_new_heading_ends_nice_to_have_section() -> None:
    """A new heading like 'Responsibilities:' must end the nice-to-have section."""
    jd = (
        "Nice to have:\n"
        "Kubernetes\n"
        "Responsibilities:\n"
        "Build backend services in Python and FastAPI."
    )
    req, nice = split_jd_requirements(jd)
    assert nice == {"kubernetes"}
    assert req == {"python", "fastapi"}


def test_inline_is_a_plus_marks_only_that_line_nice_to_have() -> None:
    """Phrases like 'Docker is a plus' mark only that line nice-to-have, not later lines."""
    jd = "Requirements:\nPython\nDocker is a plus\nSQL"
    req, nice = split_jd_requirements(jd)
    assert req == {"python", "sql"}
    assert nice == {"docker"}

    req_only, nice_only = split_jd_requirements("Strong Python plus SQL")
    assert req_only == {"python", "sql"}
    assert nice_only == set()


def test_jd_or_alternatives_satisfied_by_either_skill() -> None:
    """Having either skill in 'Next.js or Vite' satisfies the requirement."""
    jd = "Required:\nPython\nNext.js or Vite"
    res = calculate_match_score("Experienced in Python and Next.js.", jd)
    assert res.keyword_score == pytest.approx(100.0)
    assert res.missing_skills == []
    assert res.missing_required == []


def test_jd_or_alternatives_with_dotted_skill_name() -> None:
    """Dots inside skill names like 'Next.js' must not break 'X or Y' matching."""
    res = calculate_match_score(
        "Skills: Vite",
        "Requirements:\nExperience with Next.js or Vite.",
    )
    assert res.missing_skills == []
    assert res.missing_required == []
    assert res.keyword_score == pytest.approx(100.0)


def test_extract_skills_with_evidence_joins_wrapped_lines() -> None:
    """Wrapped PDF lines in a bullet or sentence should be joined into full evidence."""
    resume = (
        "• Built scalable backend microservices\n"
        "using Python, FastAPI, and Docker\n"
        "for production workloads."
    )
    evidence = extract_skills_with_evidence(resume)
    expected = "• Built scalable backend microservices using Python, FastAPI, and Docker for production workloads."
    assert evidence["python"] == [expected]
    assert evidence["fastapi"] == [expected]
    assert evidence["docker"] == [expected]
