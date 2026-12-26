"""Exportable Markdown report generator."""

from analyzer.format_check import FormatCheckResult
from analyzer.scoring import MatchResult


def format_missing_skill_guidance(skill: str) -> str:
    """Return honest guidance text for a missing skill."""
    return f"Add {skill} to your resume only if you have actually used it."


def generate_markdown_report(
    result: MatchResult,
    section_scores: dict[str, float],
    format_result: FormatCheckResult,
    embedding_score: float | None = None,
    ai_suggestions: str | None = None,
) -> str:
    """Generate a downloadable Markdown summary report of the analysis."""
    lines = [
        "# Resume-JD Match Analyzer Report",
        "",
        f"## Resume-JD Match Score: **{result.overall_score:.1f}%**",
        f"- Keyword Score (60%): {result.keyword_score:.1f}%",
        f"- TF-IDF Similarity (40%): {result.tfidf_score:.1f}%",
    ]
    if embedding_score is not None:
        lines.append(f"- Semantic Embedding Similarity (Gemini): {embedding_score:.1f}%")

    lines.extend(
        [
            "",
            f"## Matched Skills ({len(result.matched_skills)})",
            ", ".join(result.matched_skills) if result.matched_skills else "None",
            "",
            f"## Missing Skills ({len(result.missing_skills)})",
            ", ".join(result.missing_skills) if result.missing_skills else "None",
            "",
            "## Section-wise Scores",
        ]
    )
    for section, score in section_scores.items():
        lines.append(f"- **{section.title()}**: {score:.1f}%")

    lines.extend(
        [
            "",
            "## Format Checks",
            f"- Word count: {format_result.word_count}",
            f"- Email detected: {'Yes' if format_result.has_email else 'No'}",
            f"- Phone detected: {'Yes' if format_result.has_phone else 'No'}",
            f"- LinkedIn detected: {'Yes' if format_result.has_linkedin else 'No'}",
            f"- Bullet points detected: {'Yes' if format_result.has_bullets else 'No'}",
        ]
    )
    if format_result.warnings:
        lines.append("- Warnings:")
        for warning in format_result.warnings:
            lines.append(f"  - {warning}")

    if ai_suggestions:
        lines.extend(["", "## Gemini AI Suggestions", ai_suggestions])

    return "\n".join(lines)


def generate_pdf_report(markdown_text: str) -> bytes:
    """Render a plain-text/Markdown report into a minimal valid PDF byte stream."""
    safe_lines = [
        line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        for line in markdown_text.splitlines()[:45]
    ]
    text_ops = ["BT", "/F1 10 Tf", "50 760 Td", "14 TL"]
    for idx, line in enumerate(safe_lines):
        if idx > 0:
            text_ops.append("T*")
        text_ops.append(f"({line[:95]}) Tj")
    text_ops.append("ET")
    stream = "\n".join(text_ops).encode("latin-1", errors="replace")

    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(pdf))
        pdf.extend(obj)
    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    pdf.extend(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return bytes(pdf)
