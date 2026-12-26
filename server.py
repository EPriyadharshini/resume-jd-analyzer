"""Web version of the analyzer. Run: uvicorn server:app --reload"""
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from analyzer.extract import ExtractionError, extract_resume_text
from analyzer.format_check import check_resume_format
from analyzer.gemini_ai import get_gemini_suggestions
from analyzer.scoring import calculate_match_score
from analyzer.sections import score_sections

app = FastAPI()


def _read_resume_text(upload: UploadFile) -> str:
    """Read an uploaded resume (max 5 MB) and extract its text."""
    data = upload.file.read(5_000_001)
    if len(data) > 5_000_000:
        raise HTTPException(400, "Resume must be under 5 MB.")
    try:
        return extract_resume_text(upload.filename or "", data)
    except (ExtractionError, ValueError) as exc:
        raise HTTPException(400, str(exc))


@app.get("/")
def home():
    return FileResponse(Path(__file__).parent / "web" / "index.html")


@app.post("/analyze")
def analyze(resume: UploadFile = File(...), jd: str = Form(...), api_key: str = Form("")):
    text = _read_resume_text(resume)
    result = calculate_match_score(text, jd)
    advice = None
    if api_key.strip():
        try:
            advice = get_gemini_suggestions(text, jd, result.missing_skills, api_key.strip())
        except Exception:
            advice = "Gemini request failed. Check your key and try again."
    return {
        **asdict(result),
        "sections": score_sections(text, jd),
        "warnings": check_resume_format(text).warnings,
        "advice": advice,
    }


@app.post("/compare-resumes")
def compare_resumes(
    old_resume: UploadFile = File(...),
    new_resume: UploadFile = File(...),
    jd: str = Form(...),
):
    """Compare an old resume and a new resume against one JD."""
    old_text = _read_resume_text(old_resume)
    new_text = _read_resume_text(new_resume)
    old_res = calculate_match_score(old_text, jd)
    new_res = calculate_match_score(new_text, jd)

    old_matched = set(old_res.matched_skills)
    new_matched = set(new_res.matched_skills)
    return {
        "old_score": old_res.overall_score,
        "new_score": new_res.overall_score,
        "score_diff": round(new_res.overall_score - old_res.overall_score, 1),
        "skills_gained": sorted(new_matched - old_matched),
        "skills_lost": sorted(old_matched - new_matched),
    }


@app.post("/skill-gap")
def skill_gap(resume: UploadFile = File(...), jds: str = Form(...)):
    """Rank missing skills by how many JDs (up to 10) require them."""
    text = _read_resume_text(resume)
    try:
        parsed = json.loads(jds)
        jd_list = [str(item).strip() for item in parsed if str(item).strip()] if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        jd_list = [block.strip() for block in jds.split("\n---\n") if block.strip()]

    jd_list = jd_list[:10]
    if not jd_list:
        raise HTTPException(400, "Provide at least one job description.")

    counts: Counter[str] = Counter()
    for jd in jd_list:
        res = calculate_match_score(text, jd)
        for skill in res.missing_skills:
            counts[skill] += 1

    total = len(jd_list)
    ranked = [
        {"skill": skill, "count": count, "total": total, "label": f"{skill}: {count} of {total}"}
        for skill, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return {"total_jds": total, "gaps": ranked}
