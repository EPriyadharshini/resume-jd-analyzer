"""Streamlit UI for the Resume-JD Match Analyzer."""

import streamlit as st

from analyzer.extract import ExtractionError, extract_resume_text
from analyzer.scoring import calculate_match_score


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
    st.write("Upload your resume (PDF or DOCX) and paste a job description to see how well they match.")

    uploaded_file = st.file_uploader("Upload Resume (PDF or DOCX)", type=["pdf", "docx"])
    jd_text = st.text_area("Paste Job Description (JD)", height=220, placeholder="Paste the full job description here...")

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
        color = get_score_color(result.overall_score)

        st.subheader("Resume-JD Match Score")
        st.markdown(
            f"<div style='font-size: 3.5rem; font-weight: 700; color: {color};'>"
            f"{result.overall_score:.1f}%</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            f"Keyword Score: {result.keyword_score:.1f}% (60% weight) | "
            f"TF-IDF Similarity: {result.tfidf_score:.1f}% (40% weight)"
        )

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

        with st.expander("Extracted Resume Text"):
            st.text(resume_text)


if __name__ == "__main__":
    main()
