"""Streamlit UI for the Resume-JD Match Analyzer."""

import os
import pandas as pd
import streamlit as st

from analyzer.experience import check_experience
from analyzer.extract import ExtractionError, extract_resume_text
from analyzer.format_check import check_resume_format
from analyzer.gemini_ai import calculate_embedding_similarity, get_gemini_suggestions
from analyzer.report import (
    format_missing_skill_guidance,
    generate_markdown_report,
    generate_pdf_report,
)
from analyzer.scoring import calculate_match_score, rank_job_descriptions
from analyzer.sections import score_sections


def get_score_color(score: float) -> str:
    """Return hex color code for Resume-JD Match Score."""
    return "#C4421E"


def _inject_theme_css() -> None:
    """Apply dark-theme styling for layout width, buttons, progress bars, borders, and skill tags."""
    st.markdown(
        """
        <style>
        .stApp, header[data-testid="stHeader"] {
            background-color: #000000 !important;
        }
        .block-container {
            max-width: 1000px;
            margin: 0 auto;
        }
        section[data-testid="stSidebar"] {
            background-color: #111111 !important;
        }
        .stButton > button, .stDownloadButton > button {
            color: #FFFFFF !important;
            border: 1px solid #2A2A2A !important;
        }
        .stProgress > div > div > div > div {
            background-color: #C4421E !important;
        }
        div[data-testid="stExpander"], div[data-baseweb="textarea"], div[data-baseweb="input"],
        div[data-baseweb="textarea"] textarea, div[data-baseweb="input"] input {
            background-color: #111111 !important;
            border-color: #2A2A2A !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stAlert"] {
            background-color: #111111 !important;
            color: #F2F2F2 !important;
            border: 1px solid #2A2A2A !important;
        }
        .skill-tag-matched {
            display: inline-block;
            background-color: #303161;
            color: #F2F2F2;
            border: 1px solid #2A2A2A;
            border-radius: 6px;
            padding: 3px 9px;
            margin: 2px 4px 2px 0;
            font-size: 0.9rem;
        }
        .skill-tag-missing {
            display: inline-block;
            background-color: #903015;
            color: #F2F2F2;
            border: 1px solid #2A2A2A;
            border-radius: 6px;
            padding: 3px 9px;
            margin: 2px 4px 2px 0;
            font-size: 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_single_jd_tab(uploaded_file, enable_ai: bool, api_key: str) -> None:
    """Render the single Resume vs JD analysis tab."""
    jd_text = st.text_area(
        "Paste Job Description (JD)",
        height=220,
        placeholder="Paste the full job description here (supports Required vs Nice-to-have sections)...",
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
        exp_result = check_experience(resume_text, jd_text)

        embedding_score: float | None = None
        ai_suggestions: str | None = None
        if enable_ai:
            with st.spinner("Running Gemini embeddings and suggestions..."):
                try:
                    embedding_score = calculate_embedding_similarity(
                        resume_text, jd_text, api_key
                    )
                    ai_suggestions = get_gemini_suggestions(
                        resume_text, jd_text, result.missing_skills, api_key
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
            f"Weighted Keyword Score: {result.keyword_score:.1f}% (60% weight) | "
            f"TF-IDF Similarity: {result.tfidf_score:.1f}% (40% weight)"
        )
        if embedding_score is not None:
            caption += f" | Gemini Embedding Similarity: {embedding_score:.1f}%"
        st.caption(caption)

        col_matched, col_missing = st.columns(2)
        with col_matched:
            st.subheader(f"Matched skills ({len(result.matched_skills)})")
            if result.matched_skills:
                for skill in result.matched_skills:
                    tag = "Nice-to-have" if skill in result.matched_nice_to_have else "Required"
                    evidence_lines = result.skill_evidence.get(skill, [])
                    snippet = evidence_lines[0] if evidence_lines else ""
                    st.markdown(
                        f"<span class='skill-tag-matched'>✓ {skill} ({tag})</span> "
                        f"<code>{snippet}</code>",
                        unsafe_allow_html=True,
                    )
            else:
                st.info("No matching skills found.")

        with col_missing:
            st.subheader(f"Missing skills ({len(result.missing_skills)})")
            if result.missing_required:
                st.markdown("**Required:**")
                for skill in result.missing_required:
                    st.markdown(
                        f"<span class='skill-tag-missing'>✗ {skill}</span> — "
                        f"{format_missing_skill_guidance(skill)}",
                        unsafe_allow_html=True,
                    )
            if result.missing_nice_to_have:
                st.markdown("**Nice-to-have:**")
                for skill in result.missing_nice_to_have:
                    st.markdown(
                        f"<span class='skill-tag-missing'>✗ {skill}</span> — "
                        f"{format_missing_skill_guidance(skill)}",
                        unsafe_allow_html=True,
                    )
            if not result.missing_skills:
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
            if exp_result.jd_required_years is not None:
                exp_status = "✅" if exp_result.meets_requirement else "⚠️"
                st.write(
                    f"**Experience:** {exp_status} Resume ~{exp_result.resume_years or 0} yrs "
                    f"(JD asks {exp_result.jd_required_years}+ yrs)"
                )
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
        col_dl_md, col_dl_pdf = st.columns(2)
        with col_dl_md:
            st.download_button(
                label="Download Report (.md)",
                data=report_md,
                file_name="resume_jd_match_report.md",
                mime="text/markdown",
            )
        with col_dl_pdf:
            st.download_button(
                label="Download Report (.pdf)",
                data=generate_pdf_report(report_md),
                file_name="resume_jd_match_report.pdf",
                mime="application/pdf",
            )

        with st.expander("Extracted Resume Text"):
            st.text(resume_text)


def _render_multi_jd_tab(uploaded_file) -> None:
    """Render the multi-JD comparison tab."""
    st.write("Paste up to 3 job descriptions to rank how well your resume matches each role.")
    jds: list[tuple[str, str]] = []
    for idx in range(1, 4):
        col_title, col_jd = st.columns([1, 3])
        with col_title:
            title = st.text_input(f"Job {idx} Title", value=f"Role {idx}", key=f"jd_title_{idx}")
        with col_jd:
            text = st.text_area(f"Job {idx} Description", height=110, key=f"jd_text_{idx}")
        if text.strip():
            jds.append((title, text))

    if st.button("Compare Jobs"):
        if uploaded_file is None:
            st.error("Please upload a resume file (PDF or DOCX).")
            return
        if not jds:
            st.error("Please paste at least one job description.")
            return

        try:
            resume_text = extract_resume_text(uploaded_file.name, uploaded_file.getvalue())
        except ExtractionError as exc:
            st.error(str(exc))
            return

        ranked = rank_job_descriptions(resume_text, jds)
        st.subheader("Ranked Job Matches")
        st.dataframe(pd.DataFrame(ranked), use_container_width=True, hide_index=True)


def main() -> None:
    """Render the Resume-JD Match Analyzer Streamlit application."""
    st.set_page_config(page_title="Resume-JD Match Analyzer", layout="wide")
    _inject_theme_css()
    st.title("Resume-JD Match Analyzer")

    with st.sidebar:
        st.header("Optional AI Settings")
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

    tab_single, tab_multi = st.tabs(["Single JD Analysis", "Compare Multiple JDs"])
    with tab_single:
        _render_single_jd_tab(uploaded_file, enable_ai, api_key_input.strip())
    with tab_multi:
        _render_multi_jd_tab(uploaded_file)


if __name__ == "__main__":
    main()
