"""Unit tests for v2 modules: format_check, sections, and report."""

from analyzer.format_check import check_resume_format
from analyzer.gemini_ai import redact_pii
from analyzer.report import generate_markdown_report
from analyzer.scoring import MatchResult
from analyzer.sections import score_sections, split_resume_sections


def test_check_resume_format_complete_and_warnings() -> None:
    """Verify contact info, bullets, and word-count warning detection."""
    short_resume = "Jane Doe\njane@example.com\n+1-555-123-4567\nlinkedin.com/in/janedoe\n- Built APIs"
    res = check_resume_format(short_resume)
    assert res.has_email is True
    assert res.has_phone is True
    assert res.has_linkedin is True
    assert res.has_bullets is True
    assert any("short" in w.lower() for w in res.warnings)


def test_split_resume_sections_and_score() -> None:
    """Verify section splitting and section-wise scoring against JD."""
    resume = (
        "Skills:\nPython, FastAPI, PostgreSQL\n\n"
        "Experience:\nBuilt backend microservices with Python and Docker.\n\n"
        "Education:\nB.S. Computer Science"
    )
    sections = split_resume_sections(resume)
    assert "FastAPI" in sections["skills"]
    assert "microservices" in sections["experience"]
    assert "Computer Science" in sections["education"]

    scores = score_sections(resume, "Looking for Python FastAPI backend developer")
    assert scores["skills"] > 0.0
    assert scores["experience"] > 0.0
    assert scores["projects"] == 0.0


def test_split_resume_sections_inline_and_numbered_headers() -> None:
    """Verify inline ('Skills: ...') and numbered ('1. Experience') headers are parsed."""
    resume = (
        "Skills: Python, Docker, SQL\n"
        "1. Experience\n"
        "Built data pipelines."
    )
    sections = split_resume_sections(resume)
    assert "Python, Docker, SQL" in sections["skills"]
    assert "Built data pipelines." in sections["experience"]


def test_generate_markdown_report() -> None:
    """Verify Markdown report includes score, skills, sections, and format checks."""
    match_res = MatchResult(
        overall_score=75.0,
        keyword_score=80.0,
        tfidf_score=67.5,
        matched_skills=["python", "docker"],
        missing_skills=["kubernetes"],
    )
    fmt = check_resume_format("jane@example.com\n- Python developer")
    report = generate_markdown_report(
        result=match_res,
        section_scores={"skills": 70.0, "experience": 50.0, "education": 0.0, "projects": 0.0},
        format_result=fmt,
        embedding_score=82.5,
        ai_suggestions="- Highlight Kubernetes experience.",
    )
    assert "75.0%" in report
    assert "82.5%" in report
    assert "kubernetes" in report
    assert "Highlight Kubernetes experience." in report


def test_redact_pii_removes_emails_and_phones() -> None:
    """Verify emails and phone numbers are redacted before Gemini calls."""
    raw = "Contact Jane at jane.doe@example.com or +1 (555) 123-4567."
    redacted = redact_pii(raw)
    assert "jane.doe@example.com" not in redacted
    assert "555" not in redacted
    assert "[EMAIL_REDACTED]" in redacted
    assert "[PHONE_REDACTED]" in redacted
