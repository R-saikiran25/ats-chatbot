"""
SQLAlchemy models for the ATS system.

Tables:
- Session: one JD + a batch of resumes tied to a chat/user session (so Slack/Discord/
  Telegram can all reuse the same "session" concept, keyed by platform + chat id)
- Document: any uploaded file (JD or resume), with parsed text stored for retrieval
- Score: computed ATS score + breakdown for a (session, resume) pair
"""
from datetime import datetime
from sqlalchemy import (
    create_engine, Column, Integer, String, Text, Float, DateTime, ForeignKey, JSON
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

Base = declarative_base()


class Session(Base):
    __tablename__ = "sessions"

    id = Column(Integer, primary_key=True)
    platform = Column(String, nullable=False)       # "telegram", "slack", "discord", "api"
    chat_id = Column(String, nullable=False)        # platform-specific chat/user id
    created_at = Column(DateTime, default=datetime.utcnow)

    documents = relationship("Document", back_populates="session", cascade="all, delete-orphan")
    scores = relationship("Score", back_populates="session", cascade="all, delete-orphan")


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey("sessions.id"), nullable=False)
    doc_type = Column(String, nullable=False)   # "jd" or "resume"
    filename = Column(String, nullable=False)
    filepath = Column(String, nullable=False)
    raw_text = Column(Text, nullable=False)
    candidate_name = Column(String, nullable=True)  # best-effort, filled in for resumes
    uploaded_at = Column(DateTime, default=datetime.utcnow)

    session = relationship("Session", back_populates="documents")


class Score(Base):
    __tablename__ = "scores"

    id = Column(Integer, primary_key=True)
    session_id = Column(Integer, ForeignKey("sessions.id"), nullable=False)
    resume_document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)
    jd_document_id = Column(Integer, ForeignKey("documents.id"), nullable=False)

    final_score = Column(Float, nullable=False)          # 0-100
    keyword_score = Column(Float, nullable=False)
    semantic_score = Column(Float, nullable=False)
    experience_score = Column(Float, nullable=False)
    format_score = Column(Float, nullable=False)

    matched_skills = Column(JSON, nullable=True)      # list[str]
    missing_skills = Column(JSON, nullable=True)      # list[str]
    suggestions = Column(JSON, nullable=True)         # list[str]
    summary = Column(Text, nullable=True)              # short LLM verdict

    created_at = Column(DateTime, default=datetime.utcnow)

    session = relationship("Session", back_populates="scores")


def get_engine(db_path="sqlite:///./ats.db"):
    engine = create_engine(db_path, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return engine


def get_session_factory(engine):
    return sessionmaker(bind=engine)
