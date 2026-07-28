# ATS System — Chat-based Resume Screener

Upload a job description + multiple resumes through a chat bot (Telegram to start),
get back an ATS match score per resume, a skills gap analysis, and concrete
suggestions on how each candidate could improve their match.

## How it's structured

```
ats-system/
├── backend/            # FastAPI app — all the real logic lives here, once
│   ├── main.py          # HTTP API (upload, score, ask)
│   ├── parser.py        # PDF/DOCX/TXT -> clean text
│   ├── scoring.py        # ATS scoring engine (keyword + semantic + experience + format)
│   ├── llm_client.py      # Claude API wrapper (structured extraction + Q&A)
│   ├── models.py          # SQLAlchemy models (SQLite by default)
│   └── requirements.txt
├── bots/
│   ├── telegram_bot.py    # Thin adapter: Telegram <-> backend HTTP API
│   └── requirements.txt
├── data/uploads/          # uploaded files land here
└── .env.example           # copy to .env and fill in your keys
```

The bot adapters are intentionally "dumb" — they just forward files/messages to the
backend and relay the response. This means adding Slack or Discord later is just
another adapter file, no duplicated logic.

## 1. Setup

```bash
cd ats-system
cp .env.example .env
# edit .env: add your GEMINI_API_KEY and TELEGRAM_BOT_TOKEN

python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate

pip install -r backend/requirements.txt
pip install -r bots/requirements.txt
```

Get your keys:
- **GEMINI_API_KEY** → https://aistudio.google.com/apikey (free, no credit card needed)
- **TELEGRAM_BOT_TOKEN** → message `@BotFather` on Telegram, send `/newbot`, follow the prompts

## 2. Run the backend

```bash
cd backend
uvicorn main:app --reload --port 8000
```

Check it's alive: open http://localhost:8000/health — should return `{"status":"ok"}`.
Interactive API docs (useful for testing without the bot): http://localhost:8000/docs

## 3. Run the Telegram bot (in a second terminal)

```bash
cd bots
python telegram_bot.py
```

Open Telegram, find your bot, send `/start`.

## 4. Try it end to end

1. Send the bot a job description file (PDF/DOCX/TXT)
2. Tap "It's the Job Description"
3. Send one or more resume files, tap "It's a Resume" for each
4. Send `/score` — get ranked results with score breakdowns + suggestions
5. Ask a plain question like "does anyone have 5+ years of React experience?" —
   it searches across everything uploaded in the session

Use `/reset` to start a clean batch for a new role.

## How the scoring works

For each resume vs. the JD, four sub-scores are computed and blended:

| Component | Weight | What it measures |
|---|---|---|
| Keyword match | 40% | Required skills from JD found in resume |
| Semantic similarity | 25% | TF-IDF cosine similarity between full texts |
| Experience match | 25% | Years of experience + education level vs. JD requirements |
| Format score | 10% | ATS-friendliness heuristics (contact info, sections, length) |

Tune the weights in `backend/scoring.py` → `WEIGHTS` dict.

## Next steps / roadmap

- [ ] **Slack adapter**: use `slack-bolt`, mirror `telegram_bot.py`'s structure —
      listen for `file_shared` + `message` events, call the same backend endpoints.
- [ ] **Discord adapter**: use `discord.py`, listen for `on_message` with attachments.
- [ ] **True session reset**: add a `DELETE /session/{id}` endpoint instead of the
      suffix-based workaround currently in `telegram_bot.py`.
- [ ] **Better name detection**: current candidate name guessing is heuristic (first
      short line of the resume) — swap in an LLM call if it's not reliable enough.
- [ ] **Swap SQLite for Postgres** once you need multi-user concurrent access at scale.
- [ ] **Auth**: right now anyone with your bot's link can upload files into a session —
      fine for internal/team use, add access control before exposing publicly.
- [ ] **Vector DB**: for large resume batches (50+), swap the TF-IDF similarity for
      real embeddings + a vector store (Qdrant/pgvector) so retrieval scales better.

## Troubleshooting

- **"GEMINI_API_KEY is not set"** → make sure `.env` exists in `backend/` (or run
  uvicorn from a directory where `.env` is discoverable) and contains a valid key.
- **"Could not extract any text from this file"** → likely a scanned/image-only PDF;
  you'd need OCR (e.g. `pytesseract`) added to `parser.py` to handle those.
- **Bot doesn't respond** → check the backend terminal is still running and
  `BACKEND_URL` in `.env` matches where uvicorn is listening.
