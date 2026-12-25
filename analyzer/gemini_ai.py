"""Optional Gemini AI suggestions and semantic embedding similarity."""

import math
from google import genai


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
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=[resume_text[:8000], jd_text[:8000]],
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
        f"--- RESUME ---\n{resume_text[:6000]}\n\n"
        f"--- JOB DESCRIPTION ---\n{jd_text[:4000]}"
    )
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return (response.text or "").strip()
