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
