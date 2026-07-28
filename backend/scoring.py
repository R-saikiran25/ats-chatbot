"""
ATS Scoring Engine.

Combines:
  - Keyword/skill match (LLM extracts required skills from JD, checks presence in resume)
  - Semantic similarity (TF-IDF cosine similarity between JD and resume text — no external
    embeddings API needed, keeps this cheap and dependency-light)
  - Experience/education match (LLM structured extraction + rule-based comparison)
  - Format score (simple heuristics: length, presence of sections, contact info)

Final score is a weighted blend. Weights are tunable in WEIGHTS below.
"""
import json
import re
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from llm_client import call_llm_json

WEIGHTS = {
    "keyword": 0.40,
    "semantic": 0.25,
    "experience": 0.25,
    "format": 0.10,
}


def semantic_similarity(jd_text: str, resume_text: str) -> float:
    """TF-IDF cosine similarity, scaled to 0-100."""
    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        tfidf = vectorizer.fit_transform([jd_text, resume_text])
        sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    except ValueError:
        sim = 0.0
    return round(sim * 100, 1)


def format_score(resume_text: str) -> tuple[float, list[str]]:
    """Cheap heuristic ATS-friendliness check. Returns (score, notes)."""
    notes = []
    score = 100.0

    word_count = len(resume_text.split())
    if word_count < 150:
        score -= 25
        notes.append("Resume seems very short — may be missing detail ATS parsers look for.")
    if word_count > 1200:
        score -= 10
        notes.append("Resume is long — consider trimming to 1-2 pages for readability.")

    if not re.search(r"[\w\.-]+@[\w\.-]+\.\w+", resume_text):
        score -= 20
        notes.append("No email address detected — make sure contact info is plain text, not an image.")

    if not re.search(r"\+?\d[\d\-\s\(\)]{7,}\d", resume_text):
        score -= 10
        notes.append("No phone number detected in plain text.")

    section_keywords = ["experience", "education", "skills"]
    missing_sections = [s for s in section_keywords if s not in resume_text.lower()]
    if missing_sections:
        score -= 10 * len(missing_sections)
        notes.append(f"Missing clearly labeled section(s): {', '.join(missing_sections)}.")

    return max(score, 0.0), notes


def extract_jd_requirements(jd_text: str) -> dict[str, Any]:
    """Use the LLM to pull structured requirements out of the JD."""
    prompt = f"""Extract structured hiring requirements from this job description.

Return ONLY valid JSON, no markdown fences, no preamble, in this exact shape:
{{
  "required_skills": ["skill1", "skill2", ...],
  "nice_to_have_skills": ["skill1", ...],
  "min_years_experience": <number or null>,
  "education_requirement": "<string or null>",
  "role_title": "<string>"
}}

Job description:
---
{jd_text[:6000]}
---"""
    return call_llm_json(prompt)


def extract_resume_profile(resume_text: str) -> dict[str, Any]:
    """Use the LLM to pull structured candidate info out of a resume."""
    prompt = f"""Extract structured candidate info from this resume.

Return ONLY valid JSON, no markdown fences, no preamble, in this exact shape:
{{
  "skills": ["skill1", "skill2", ...],
  "years_experience": <number or null, best estimate from work history>,
  "education_level": "<string or null, e.g. 'Bachelors in CS'>",
  "job_titles": ["title1", ...]
}}

Resume:
---
{resume_text[:8000]}
---"""
    return call_llm_json(prompt)


def keyword_match(jd_requirements: dict, resume_profile: dict) -> tuple[float, list[str], list[str]]:
    """Compare required skills against resume skills. Case-insensitive substring-tolerant match."""
    required = [s.lower().strip() for s in jd_requirements.get("required_skills", [])]
    resume_skills = [s.lower().strip() for s in resume_profile.get("skills", [])]
    resume_blob = " ".join(resume_skills)

    matched, missing = [], []
    for skill in required:
        if skill in resume_blob or any(skill in rs or rs in skill for rs in resume_skills):
            matched.append(skill)
        else:
            missing.append(skill)

    if not required:
        return 50.0, [], []  # neutral score if JD had no extractable requirements

    score = round(100 * len(matched) / len(required), 1)
    return score, matched, missing


def experience_match(jd_requirements: dict, resume_profile: dict) -> float:
    """Compare years of experience and education level."""
    score = 100.0

    min_years = jd_requirements.get("min_years_experience")
    candidate_years = resume_profile.get("years_experience")
    if min_years is not None:
        if candidate_years is None:
            score -= 30
        elif candidate_years < min_years:
            gap = min_years - candidate_years
            score -= min(50, gap * 15)

    edu_req = (jd_requirements.get("education_requirement") or "").lower()
    edu_have = (resume_profile.get("education_level") or "").lower()
    if edu_req and edu_req not in ("none", "n/a"):
        if not edu_have:
            score -= 20
        elif not any(word in edu_have for word in edu_req.split() if len(word) > 3):
            score -= 10

    return max(score, 0.0)


def generate_suggestions(jd_requirements: dict, resume_profile: dict, missing_skills: list[str]) -> dict:
    """Ask the LLM for concrete, actionable improvement suggestions + a short verdict."""
    prompt = f"""You are an ATS resume consultant. Given the job requirements and candidate profile below,
write concrete, actionable improvement suggestions for the candidate.

Job requirements: {json.dumps(jd_requirements)}
Candidate profile: {json.dumps(resume_profile)}
Missing skills: {missing_skills}

Return ONLY valid JSON, no markdown fences, no preamble, in this exact shape:
{{
  "suggestions": ["specific actionable suggestion 1", "suggestion 2", "suggestion 3"],
  "summary": "one or two sentence overall verdict on fit"
}}"""
    return call_llm_json(prompt)


def score_resume(jd_text: str, resume_text: str) -> dict[str, Any]:
    """Full pipeline: extract, compare, score, and generate suggestions for one resume vs one JD."""
    jd_requirements = extract_jd_requirements(jd_text)
    resume_profile = extract_resume_profile(resume_text)

    kw_score, matched, missing = keyword_match(jd_requirements, resume_profile)
    sem_score = semantic_similarity(jd_text, resume_text)
    exp_score = experience_match(jd_requirements, resume_profile)
    fmt_score, fmt_notes = format_score(resume_text)

    final = (
        kw_score * WEIGHTS["keyword"]
        + sem_score * WEIGHTS["semantic"]
        + exp_score * WEIGHTS["experience"]
        + fmt_score * WEIGHTS["format"]
    )

    suggestion_data = generate_suggestions(jd_requirements, resume_profile, missing)
    suggestions = suggestion_data.get("suggestions", []) + fmt_notes

    return {
        "final_score": round(final, 1),
        "keyword_score": kw_score,
        "semantic_score": sem_score,
        "experience_score": exp_score,
        "format_score": round(fmt_score, 1),
        "matched_skills": matched,
        "missing_skills": missing,
        "suggestions": suggestions,
        "summary": suggestion_data.get("summary", ""),
        "jd_requirements": jd_requirements,
        "resume_profile": resume_profile,
    }
