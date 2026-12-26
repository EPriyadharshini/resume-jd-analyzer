"""Tests for FastAPI endpoints in server.py."""

import json
from io import BytesIO
import docx
from fastapi.testclient import TestClient

from server import app

client = TestClient(app)


def _make_docx_bytes(text: str) -> bytes:
    """Create an in-memory DOCX file containing the given text."""
    doc = docx.Document()
    doc.add_paragraph(text)
    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_compare_resumes_before_vs_after() -> None:
    """Verify /compare-resumes returns both scores, diff, and gained/lost skills."""
    old_bytes = _make_docx_bytes("Skills: Python, MySQL")
    new_bytes = _make_docx_bytes("Skills: Python, FastAPI, Docker")
    jd = "Required: Python, FastAPI, Docker, MySQL"

    resp = client.post(
        "/compare-resumes",
        files={
            "old_resume": ("old.docx", old_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
            "new_resume": ("new.docx", new_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        },
        data={"jd": jd},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["new_score"] > body["old_score"]
    assert body["score_diff"] == round(body["new_score"] - body["old_score"], 1)
    assert body["skills_gained"] == ["docker", "fastapi"]
    assert body["skills_lost"] == ["mysql"]


def test_skill_gap_tracker() -> None:
    """Verify /skill-gap ranks missing skills by frequency across JDs."""
    resume_bytes = _make_docx_bytes("Skills: Python")
    jds = [
        "Required: Python, TypeScript, Docker",
        "Required: Python, TypeScript",
        "Required: Python, TypeScript, Kubernetes",
    ]
    resp = client.post(
        "/skill-gap",
        files={
            "resume": ("resume.docx", resume_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
        },
        data={"jds": json.dumps(jds)},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_jds"] == 3
    assert body["gaps"][0]["label"] == "typescript: 3 of 3"


def test_web_pages_return_200() -> None:
    """Verify main, compare, and skill-gap HTML pages load."""
    for path in ("/", "/compare", "/skill-gap-page"):
        resp = client.get(path)
        assert resp.status_code == 200


def test_gemini_rate_limit_enforced() -> None:
    """Verify _check_gemini_rate_limit raises HTTP 429 after max requests."""
    import pytest
    from fastapi import HTTPException
    from server import _RATE_LIMIT_MAX, _check_gemini_rate_limit, _gemini_requests

    _gemini_requests["test-ip"] = []
    for _ in range(_RATE_LIMIT_MAX):
        _check_gemini_rate_limit("test-ip")
    with pytest.raises(HTTPException) as exc:
        _check_gemini_rate_limit("test-ip")
    assert exc.value.status_code == 429
