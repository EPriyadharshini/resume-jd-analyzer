"""Optional Gemini AI suggestions and semantic embedding similarity."""

import math
import re
from google import genai

_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
_PHONE_RE = re.compile(r"\+?\d[\d\s\-\(\)]{7,}\d")


def redact_pii(text: str) -> str:
    """Redact email addresses and phone numbers from text before external API calls."""
    redacted = _EMAIL_RE.sub("[EMAIL_REDACTED]", text)
    return _PHONE_RE.sub("[PHONE_REDACTED]", redacted)


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def calculate_embedding_similarity(
    resume_text: str,
    jd_text: str,
    api_key: str,
) -> float:
    """Compute semantic similarity (0-100) using Gemini embeddings."""
    client = genai.Client(api_key=api_key)
    safe_resume = redact_pii(resume_text[:8000])
    safe_jd = redact_pii(jd_text[:8000])
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=[safe_resume, safe_jd],
    )
    embeddings = response.embeddings
    if not embeddings or len(embeddings) < 2:
        return 0.0

    sim = _cosine_similarity(embeddings[0].values, embeddings[1].values)
    return round(max(0.0, min(100.0, sim * 100.0)), 1)


def get_gemini_suggestions(
    resume_text: str,
    jd_text: str,
    missing_skills: list[str],
    api_key: str,
) -> str:
    """Generate tailored resume improvement suggestions using Gemini."""
    client = genai.Client(api_key=api_key)
    missing_str = ", ".join(missing_skills) if missing_skills else "None"
    prompt = (
        "You are a concise technical career coach. Compare the resume and job description below.\n"
        f"Missing skills detected: {missing_str}\n\n"
        "Provide 4-5 actionable bullet points on:\n"
        "1. How to naturally incorporate relevant missing skills (only if truthful).\n"
        "2. Specific bullet-point improvements to better align with the JD.\n"
        "3. Any key experience gaps to address.\n\n"
        f"--- RESUME ---\n{redact_pii(resume_text[:6000])}\n\n"
        f"--- JOB DESCRIPTION ---\n{redact_pii(jd_text[:4000])}"
    )
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt,
    )
    return (response.text or "").strip()


def rewrite_bullet_for_jd(bullet: str, jd_text: str, api_key: str) -> str:
    """Rewrite a single resume bullet point to better align with the JD."""
    client = genai.Client(api_key=api_key)
    prompt = (
        "Rewrite this resume bullet point to be more impactful and aligned with the job description, "
        "using only truthful details from the original bullet.\n\n"
        f"Original bullet: {redact_pii(bullet)}\n\n"
        f"Job description excerpt:\n{redact_pii(jd_text[:2000])}"
    )
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt,
    )
    return (response.text or "").strip()
