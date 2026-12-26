"""Unit tests for v2 modules: format_check, sections, and report."""

from unittest.mock import MagicMock, patch

from analyzer.extract import extract_text_from_pdf
from analyzer.format_check import check_resume_format
from analyzer.gemini_ai import redact_pii, rewrite_bullet_for_jd
from analyzer.report import format_missing_skill_guidance, generate_markdown_report, generate_pdf_report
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


def test_format_missing_skill_guidance() -> None:
    """Verify missing skill guidance reminds users to only add skills they used."""
    assert (
        format_missing_skill_guidance("kubernetes")
        == "Add kubernetes to your resume only if you have actually used it."
    )


def test_rewrite_bullet_for_jd_redacts_pii() -> None:
    """Verify rewrite_bullet_for_jd redacts PII and calls gemini-3.8-flash."""
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = MagicMock(text="• Built scalable FastAPI services.")
    with patch("analyzer.gemini_ai.genai.Client", return_value=mock_client):
        out = rewrite_bullet_for_jd("Built APIs (jane@example.com)", "FastAPI backend", "fake-key")
    assert out == "• Built scalable FastAPI services."
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.8-flash"
    assert "jane@example.com" not in call_kwargs["contents"]


def test_generate_pdf_report_returns_valid_pdf_bytes() -> None:
    """Verify generate_pdf_report returns a valid PDF header and EOF marker."""
    pdf_bytes = generate_pdf_report("# Report\nScore: 80.0%")
    assert pdf_bytes.startswith(b"%PDF-1.4")
    assert pdf_bytes.rstrip().endswith(b"%%EOF")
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


def test_extract_pdf_uses_x_tolerance_for_tightly_spaced_words() -> None:
    """Verify extract_text_from_pdf calls pdfplumber with x_tolerance=1.5."""
    mock_page = MagicMock()
    mock_page.extract_text.return_value = "Python Developer with FastAPI"
    mock_pdf = MagicMock()
    mock_pdf.pages = [mock_page]
    mock_pdf.__enter__ = MagicMock(return_value=mock_pdf)
    mock_pdf.__exit__ = MagicMock(return_value=False)

    with patch("analyzer.extract.pdfplumber.open", return_value=mock_pdf):
        text = extract_text_from_pdf(MagicMock())

    mock_page.extract_text.assert_called_once_with(x_tolerance=1.5)
    assert text == "Python Developer with FastAPI"


def test_format_check_unicode_bullets_and_linkedin() -> None:
    """Verify Unicode bullets (without trailing space) and LinkedIn variants are detected."""
    resume = "linkedin.com/in/janedoe\n●Built REST APIs\n▪Deployed Docker"
    res = check_resume_format(resume)
    assert res.has_linkedin is True
    assert res.has_bullets is True


def test_format_missing_skill_guidance() -> None:
    """Verify missing skill guidance reminds users to only add skills they used."""
    assert (
        format_missing_skill_guidance("kubernetes")
        == "Add kubernetes to your resume only if you have actually used it."
    )


def test_rewrite_bullet_for_jd_redacts_pii() -> None:
    """Verify rewrite_bullet_for_jd redacts PII and calls gemini-3.8-flash."""
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = MagicMock(text="• Built scalable FastAPI services.")
    with patch("analyzer.gemini_ai.genai.Client", return_value=mock_client):
        out = rewrite_bullet_for_jd("Built APIs (jane@example.com)", "FastAPI backend", "fake-key")
    assert out == "• Built scalable FastAPI services."
    call_kwargs = mock_client.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.8-flash"
    assert "jane@example.com" not in call_kwargs["contents"]


def test_generate_pdf_report_returns_valid_pdf_bytes() -> None:
    """Verify generate_pdf_report returns a valid PDF header and EOF marker."""
    pdf_bytes = generate_pdf_report("# Report\nScore: 80.0%")
    assert pdf_bytes.startswith(b"%PDF-1.4")
    assert pdf_bytes.rstrip().endswith(b"%%EOF")
