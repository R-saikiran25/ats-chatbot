"""
Thin wrapper around the Google Gemini API used for:
  - structured JSON extraction (JD requirements, resume profiles, suggestions)
  - free-form Q&A over uploaded documents ("what's John's experience with Python?")

Requires GEMINI_API_KEY to be set in the environment (see .env.example).
Get a free key (no credit card needed) at https://aistudio.google.com/apikey

Function names (call_llm_json, call_llm_text, answer_question_over_documents)
are kept the same on purpose so scoring.py / main.py don't need to change at all.
"""
import os
import json
import re
import time
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted, ServiceUnavailable, DeadlineExceeded

_configured = False

MODEL = "gemini-flash-latest"


def _ensure_configured():
    global _configured
    if not _configured:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to your .env file or environment. "
                "Get a free key at https://aistudio.google.com/apikey"
            )
        genai.configure(api_key=api_key)
        _configured = True


RETRYABLE_ERRORS = (ResourceExhausted, ServiceUnavailable, DeadlineExceeded)
MAX_RETRIES = 3


def _generate(prompt: str, max_tokens: int) -> str:
    _ensure_configured()
    model = genai.GenerativeModel(MODEL)

    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            response = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(max_output_tokens=max_tokens),
            )
            return response.text or ""
        except RETRYABLE_ERRORS as e:
            last_error = e
            # rate limit / transient server issue — back off and retry rather than
            # failing the whole batch scoring run over one hiccup
            time.sleep(2 ** attempt)  # 1s, 2s, 4s

    raise RuntimeError(f"Gemini API failed after {MAX_RETRIES} retries: {last_error}")


def call_llm_json(prompt: str) -> dict:
    """Call Gemini and parse the response as JSON. Strips markdown fences if present."""
    text = _generate(prompt, max_tokens=1500)
    cleaned = re.sub(r"^```json\s*|\s*```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # try to salvage the first {...} block
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise ValueError(f"Could not parse JSON from LLM response: {text[:300]}")


def call_llm_text(prompt: str, max_tokens: int = 800) -> str:
    """Call Gemini and return plain text — used for the Q&A / chat feature."""
    return _generate(prompt, max_tokens=max_tokens)


def answer_question_over_documents(question: str, documents: list[dict]) -> str:
    """
    documents: list of {"filename": str, "doc_type": str, "text": str}
    Builds a context blob from all uploaded docs and asks Gemini to answer using only that context.
    """
    context_parts = []
    for doc in documents:
        context_parts.append(
            f"--- FILE: {doc['filename']} ({doc['doc_type']}) ---\n{doc['text'][:6000]}"
        )
    context = "\n\n".join(context_parts)

    prompt = f"""You are an assistant answering questions about a batch of uploaded hiring documents
(a job description and one or more resumes). Answer the question using ONLY the information in
the documents below. If the answer isn't in the documents, say so clearly. Be specific and cite
which file/candidate the information came from.

DOCUMENTS:
{context}

QUESTION: {question}

ANSWER:"""
    return call_llm_text(prompt, max_tokens=1000)