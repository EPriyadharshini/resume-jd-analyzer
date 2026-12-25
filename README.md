# Resume-JD Match Analyzer (v2)

A Python + Streamlit application that compares an uploaded resume (PDF or DOCX) against a pasted job description (JD) and reports a **Resume-JD Match Score**, matched/missing skills, section-wise scores, format checks, an exportable Markdown report, and optional Gemini AI suggestions & semantic embeddings.

## What It Does

- Extracts text from uploaded PDF (`pdfplumber`) and DOCX (`python-docx`) resumes, with clear error handling for scanned/image PDFs.
- Extracts technical skills from both the resume and job description using word-boundary matching against a 200+ skill catalog (`data/skills.json`) with alias resolution (e.g., `js` -> `javascript`, `reactjs` -> `react`, `node` -> `node.js`, `postgres` -> `postgresql`).
- Displays the overall **Resume-JD Match Score** with color coding (red `< 40%`, yellow `40% - 70%`, green `> 70%`), alongside **Matched skills**, **Missing skills**, and an expandable view of the extracted resume text.
- **v2 Features**:
  - **Section-wise Similarity**: Scores `Skills`, `Experience`, `Education`, and `Projects` against the JD.
  - **Format Checks**: Checks word count, email, phone, LinkedIn, and bullet-point usage.
  - **Exportable Report**: Download a Markdown summary (`resume_jd_match_report.md`).
  - **Optional Gemini AI** (with `GEMINI_API_KEY` in sidebar or env): Semantic embedding similarity (`gemini-embedding-001`) and tailored improvement suggestions (`gemini-2.5-flash`).

## How Scoring Works

The **Resume-JD Match Score** combines two signals:

- **Weighted Keyword Score (60% weight):**
  Required JD skills carry weight `1.0`, while Nice-to-have / Preferred / Bonus skills carry weight `0.4`:
  $$\text{keyword\_score} = \frac{\sum w_{\text{matched}}}{\sum w_{\text{total JD skills}}} \times 100$$
- **TF-IDF Cosine Similarity (40% weight):**
  Text is lowercased, normalized, and stripped of English stopwords, then vectorized with `TfidfVectorizer` to compute cosine similarity ($\times 100$).
- **Overall Score:**
  $$\text{overall} = 0.6 \times \text{keyword\_score} + 0.4 \times \text{tfidf\_score}$$

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the Streamlit app:
   ```bash
   streamlit run app.py
   ```
3. Run unit tests:
   ```bash
   pytest -v
   ```

## Screenshots

> _Placeholder: Add screenshots of the Resume-JD Match Score view, Matched/Missing skills columns, Section-wise & Format Checks, and Extracted Resume Text expander._
