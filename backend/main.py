"""
FastAPI backend for the ATS system.

Core idea: every chat platform (Telegram/Slack/Discord) is a thin adapter that calls
these HTTP endpoints. All the real logic (parsing, scoring, Q&A) lives here ONCE.

Run with:
    uvicorn main:app --reload --port 8000

Endpoints:
  POST /session                 -> create a new session for a platform+chat_id
  POST /session/{id}/upload     -> upload a JD or resume file into a session
  POST /session/{id}/score      -> score all resumes in the session against the JD
  POST /session/{id}/ask        -> ask a free-form question over all uploaded docs in session
  GET  /session/{id}/documents  -> list uploaded docs in a session
"""
import os
import shutil
import uuid
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

from models import get_engine, get_session_factory, Session as SessionModel, Document, Score
from parser import parse_file, guess_candidate_name
from scoring import score_resume
from llm_client import answer_question_over_documents

load_dotenv()

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

engine = get_engine()
SessionLocal = get_session_factory(engine)

app = FastAPI(title="ATS System API")


def get_or_create_session(db, platform: str, chat_id: str) -> SessionModel:
    session = (
        db.query(SessionModel)
        .filter_by(platform=platform, chat_id=chat_id)
        .order_by(SessionModel.id.desc())
        .first()
    )
    if session is None:
        session = SessionModel(platform=platform, chat_id=chat_id)
        db.add(session)
        db.commit()
        db.refresh(session)
    return session


class SessionCreateRequest(BaseModel):
    platform: str
    chat_id: str


class AskRequest(BaseModel):
    question: str


@app.post("/session")
def create_or_get_session(req: SessionCreateRequest):
    db = SessionLocal()
    try:
        session = get_or_create_session(db, req.platform, req.chat_id)
        return {"session_id": session.id, "platform": session.platform, "chat_id": session.chat_id}
    finally:
        db.close()


@app.post("/session/{session_id}/upload")
async def upload_document(session_id: int, doc_type: str = Form(...), file: UploadFile = File(...)):
    if doc_type not in ("jd", "resume"):
        raise HTTPException(400, "doc_type must be 'jd' or 'resume'")

    db = SessionLocal()
    try:
        session = db.get(SessionModel, session_id)
        if session is None:
            raise HTTPException(404, "Session not found")

        ext = os.path.splitext(file.filename)[1]
        safe_name = f"{session_id}_{uuid.uuid4().hex[:8]}{ext}"
        filepath = os.path.join(UPLOAD_DIR, safe_name)
        with open(filepath, "wb") as f:
            shutil.copyfileobj(file.file, f)

        try:
            text = parse_file(filepath)
        except ValueError as e:
            os.remove(filepath)
            raise HTTPException(400, str(e))

        if not text.strip():
            os.remove(filepath)
            raise HTTPException(400, "Could not extract any text from this file. Is it a scanned image PDF?")

        candidate_name = guess_candidate_name(text, file.filename) if doc_type == "resume" else None

        doc = Document(
            session_id=session_id,
            doc_type=doc_type,
            filename=file.filename,
            filepath=filepath,
            raw_text=text,
            candidate_name=candidate_name,
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)

        return {
            "document_id": doc.id,
            "filename": doc.filename,
            "doc_type": doc.doc_type,
            "candidate_name": doc.candidate_name,
            "chars_extracted": len(text),
        }
    finally:
        db.close()


@app.get("/session/{session_id}/documents")
def list_documents(session_id: int):
    db = SessionLocal()
    try:
        docs = db.query(Document).filter_by(session_id=session_id).all()
        return [
            {
                "id": d.id,
                "doc_type": d.doc_type,
                "filename": d.filename,
                "candidate_name": d.candidate_name,
            }
            for d in docs
        ]
    finally:
        db.close()


@app.post("/session/{session_id}/score")
def score_session(session_id: int):
    """Score every resume in the session against the (most recently uploaded) JD."""
    db = SessionLocal()
    try:
        session = db.get(SessionModel, session_id)
        if session is None:
            raise HTTPException(404, "Session not found")

        jd_doc = (
            db.query(Document)
            .filter_by(session_id=session_id, doc_type="jd")
            .order_by(Document.id.desc())
            .first()
        )
        if jd_doc is None:
            raise HTTPException(400, "No job description uploaded yet. Upload a JD first.")

        resume_docs = db.query(Document).filter_by(session_id=session_id, doc_type="resume").all()
        if not resume_docs:
            raise HTTPException(400, "No resumes uploaded yet.")

        results = []
        failures = []
        for resume_doc in resume_docs:
            # Each resume is scored independently and committed on its own, so one
            # bad resume (LLM hiccup, rate limit, malformed response) can't wipe out
            # results already obtained for the others in this batch.
            try:
                result = score_resume(jd_doc.raw_text, resume_doc.raw_text)
            except Exception as e:
                failures.append({"resume_filename": resume_doc.filename, "error": str(e)})
                continue

            score_row = Score(
                session_id=session_id,
                resume_document_id=resume_doc.id,
                jd_document_id=jd_doc.id,
                final_score=result["final_score"],
                keyword_score=result["keyword_score"],
                semantic_score=result["semantic_score"],
                experience_score=result["experience_score"],
                format_score=result["format_score"],
                matched_skills=result["matched_skills"],
                missing_skills=result["missing_skills"],
                suggestions=result["suggestions"],
                summary=result["summary"],
            )
            db.add(score_row)
            db.commit()

            results.append({
                "resume_filename": resume_doc.filename,
                "candidate_name": resume_doc.candidate_name,
                **{k: v for k, v in result.items() if k not in ("jd_requirements", "resume_profile")},
            })

        if not results:
            raise HTTPException(500, f"All resumes failed to score. First error: {failures[0]['error']}")

        results.sort(key=lambda r: r["final_score"], reverse=True)
        return {"jd_filename": jd_doc.filename, "results": results, "failures": failures}
    finally:
        db.close()


@app.post("/session/{session_id}/ask")
def ask_question(session_id: int, req: AskRequest):
    db = SessionLocal()
    try:
        docs = db.query(Document).filter_by(session_id=session_id).all()
        if not docs:
            raise HTTPException(400, "No documents uploaded in this session yet.")

        doc_dicts = [
            {"filename": d.filename, "doc_type": d.doc_type, "text": d.raw_text} for d in docs
        ]
        answer = answer_question_over_documents(req.question, doc_dicts)
        return {"answer": answer}
    finally:
        db.close()


@app.get("/health")
def health():
    return {"status": "ok"}