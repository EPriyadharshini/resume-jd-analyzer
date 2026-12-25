"""Streamlit UI for the Resume-JD Match Analyzer (v2)."""

import os
import streamlit as st

from analyzer.extract import ExtractionError, extract_resume_text
from analyzer.format_check import check_resume_format
from analyzer.gemini_ai import calculate_embedding_similarity, get_gemini_suggestions
from analyzer.report import generate_markdown_report
from analyzer.scoring import calculate_match_score
from analyzer.sections import score_sections


def get_score_color(score: float) -> str:
    """Return hex color code based on Resume-JD Match Score thresholds."""
    if score < 40:
        return "#e74c3c"
    if score <= 70:
        return "#f39c12"
    return "#2ecc71"


def main() -> None:
    """Render the Resume-JD Match Analyzer Streamlit application."""
    st.set_page_config(page_title="Resume-JD Match Analyzer", layout="wide")
    st.title("Resume-JD Match Analyzer")
    st.write(
        "Upload your resume (PDF or DOCX) and paste a job description to see "
        "your match score, section breakdown, format checks, and optional AI suggestions."
    )

    with st.sidebar:
        st.header("Optional AI Settings (v2)")
        api_key_input = st.text_input(
            "Gemini API Key",
            type="password",
            value=os.environ.get("GEMINI_API_KEY", ""),
            help="Optional. Enables Gemini semantic embeddings and tailored suggestions.",
        )
        enable_ai = bool(api_key_input.strip())
        if enable_ai:
            st.success("Gemini AI features enabled.")
        else:
            st.info("Running in local-only mode (no API key required).")

    uploaded_file = st.file_uploader("Upload Resume (PDF or DOCX)", type=["pdf", "docx"])
    jd_text = st.text_area(
        "Paste Job Description (JD)",
        height=220,
        placeholder="Paste the full job description here...",
    )

    if st.button("Analyze Match", type="primary"):
        if uploaded_file is None:
            st.error("Please upload a resume file (PDF or DOCX).")
            return
        if not jd_text.strip():
            st.error("Please paste a job description.")
            return

        try:
            resume_text = extract_resume_text(uploaded_file.name, uploaded_file.getvalue())
        except ExtractionError as exc:
            st.error(str(exc))
            return

        result = calculate_match_score(resume_text, jd_text)
        section_scores = score_sections(resume_text, jd_text)
        format_result = check_resume_format(resume_text)

        embedding_score: float | None = None
        ai_suggestions: str | None = None
        if enable_ai:
            with st.spinner("Running Gemini embeddings and suggestions..."):
                try:
                    embedding_score = calculate_embedding_similarity(
                        resume_text, jd_text, api_key_input.strip()
                    )
                    ai_suggestions = get_gemini_suggestions(
                        resume_text, jd_text, result.missing_skills, api_key_input.strip()
                    )
                except Exception as exc:
                    st.warning(f"Gemini AI step skipped: {exc}")

        color = get_score_color(result.overall_score)
        st.subheader("Resume-JD Match Score")
        st.markdown(
            f"<div style='font-size: 3.5rem; font-weight: 700; color: {color};'>"
            f"{result.overall_score:.1f}%</div>",
            unsafe_allow_html=True,
        )
        caption = (
            f"Keyword Score: {result.keyword_score:.1f}% (60% weight) | "
            f"TF-IDF Similarity: {result.tfidf_score:.1f}% (40% weight)"
        )
        if embedding_score is not None:
            caption += f" | Gemini Embedding Similarity: {embedding_score:.1f}%"
        st.caption(caption)

        col_matched, col_missing = st.columns(2)
        with col_matched:
            st.subheader(f"Matched skills ({len(result.matched_skills)})")
            if result.matched_skills:
                st.write(", ".join(result.matched_skills))
            else:
                st.info("No matching skills found.")

        with col_missing:
            st.subheader(f"Missing skills ({len(result.missing_skills)})")
            if result.missing_skills:
                st.write(", ".join(result.missing_skills))
            else:
                st.success("No missing skills from the job description!")

        st.divider()
        col_sec, col_fmt = st.columns(2)
        with col_sec:
            st.subheader("Section-wise Similarity")
            for section_name, score in section_scores.items():
                st.progress(min(int(score), 100), text=f"{section_name.title()}: {score:.1f}%")

        with col_fmt:
            st.subheader("Format Checks")
            st.write(f"**Word count:** {format_result.word_count}")
            st.write(
                f"**Contact:** Email {'✅' if format_result.has_email else '❌'} | "
                f"Phone {'✅' if format_result.has_phone else '❌'} | "
                f"LinkedIn {'✅' if format_result.has_linkedin else '❌'}"
            )
            st.write(f"**Bullet points:** {'✅' if format_result.has_bullets else '❌'}")
            for warning in format_result.warnings:
                st.warning(warning)

        if ai_suggestions:
            st.divider()
            st.subheader("Gemini AI Suggestions")
            st.markdown(ai_suggestions)

        report_md = generate_markdown_report(
            result=result,
            section_scores=section_scores,
            format_result=format_result,
            embedding_score=embedding_score,
            ai_suggestions=ai_suggestions,
        )
        st.download_button(
            label="Download Report (.md)",
            data=report_md,
            file_name="resume_jd_match_report.md",
            mime="text/markdown",
        )

        with st.expander("Extracted Resume Text"):
            st.text(resume_text)


if __name__ == "__main__":
    main()
