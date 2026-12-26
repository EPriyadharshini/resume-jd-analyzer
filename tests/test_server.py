"""Tests for FastAPI endpoints in server.py."""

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
