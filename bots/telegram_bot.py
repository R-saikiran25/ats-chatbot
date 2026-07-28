"""
Telegram bot adapter for the ATS system.
Supports:
- Upload Job Description (PDF/DOCX/TXT)
- Upload Resume(s)
- Ask questions over uploaded documents
- Score resumes against the JD
"""

import os
import tempfile
import logging
import requests

from dotenv import load_dotenv

from telegram import (
    Update,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
)

from telegram.constants import ChatAction

from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    CallbackQueryHandler,
    ContextTypes,
    filters,
)

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)

# Stores files until the user chooses JD or Resume
PENDING_FILES = {}


def get_session_id(chat_key: str):
    response = requests.post(
        f"{BACKEND_URL}/session",
        json={
            "platform": "telegram",
            "chat_id": chat_key,
        },
    )

    response.raise_for_status()

    return response.json()["session_id"]


def get_chat_key(update: Update, context: ContextTypes.DEFAULT_TYPE):
    suffix = context.chat_data.get("session_suffix", 0)
    return f"{update.effective_chat.id}_{suffix}"


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):

    await update.message.reply_text(
        "👋 *Welcome to ResuMindBot!*\n\n"

        "I'm an ATS Resume Analyzer.\n\n"

        "Workflow:\n"
        "1️⃣ Upload a Job Description file\n"
        "2️⃣ Select *Job Description*\n"
        "3️⃣ Upload one or more Resume files\n"
        "4️⃣ Select *Resume*\n"
        "5️⃣ Run /score\n\n"

        "Commands:\n"
        "/score - Analyze resumes\n"
        "/reset - Start a new session\n\n"

        "You can also ask questions like:\n"
        "\"Who knows AWS?\"\n"
        "\"Which resume matches Java best?\"",

        parse_mode="Markdown",
    )


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE):

    context.chat_data["session_suffix"] = (
        context.chat_data.get("session_suffix", 0) + 1
    )

    await update.message.reply_text(
        "✅ Session cleared.\n\n"
        "Upload a new Job Description."
    )


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):

    document = update.message.document

    logger.info(f"Document received: {document.file_name}")

    telegram_file = await document.get_file()

    temp_path = os.path.join(
        tempfile.gettempdir(),
        f"{document.file_unique_id}_{document.file_name}",
    )

    logger.info(f"Saving file to: {temp_path}")

    await telegram_file.download_to_drive(temp_path)

    key = f"{update.effective_chat.id}:{document.file_unique_id}"

    PENDING_FILES[key] = {
        "path": temp_path,
        "filename": document.file_name,
    }

    keyboard = InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(
                    "📋 Job Description",
                    callback_data=f"jd:{key}",
                ),
                InlineKeyboardButton(
                    "📄 Resume",
                    callback_data=f"resume:{key}",
                ),
            ]
        ]
    )

    # NOTE: this line was un-indented before (sitting at column 0),
    # which caused an IndentationError. It must be inside handle_document().
    await update.message.reply_text(
        f"Received:\n\n{document.file_name}\n\nWhat type of file is this?",
        reply_markup=keyboard,
    )


async def handle_file_type_choice(update: Update, context: ContextTypes.DEFAULT_TYPE):

    query = update.callback_query
    await query.answer()

    logger.info(f"Button clicked: {query.data}")

    doc_type, key = query.data.split(":", 1)

    pending = PENDING_FILES.pop(key, None)

    if pending is None:
        await query.edit_message_text(
            "❌ Upload expired.\nPlease upload the file again."
        )
        return

    chat_key = get_chat_key(update, context)
    session_id = get_session_id(chat_key)

    try:

        with open(pending["path"], "rb") as file_obj:

            logger.info("Uploading file to backend...")

            response = requests.post(
                f"{BACKEND_URL}/session/{session_id}/upload",
                data={
                    "doc_type": doc_type
                },
                files={
                    "file": (
                        pending["filename"],
                        file_obj
                    )
                },
                timeout=120,
            )

        if os.path.exists(pending["path"]):
            os.remove(pending["path"])

    except Exception as e:

        logger.exception(e)

        await query.edit_message_text(
            f"❌ Upload failed.\n\n{e}"
        )
        return

    logger.info(response.status_code)
    logger.info(response.text)

    if response.status_code != 200:

        try:
            detail = response.json().get("detail")
        except Exception:
            detail = response.text

        await query.edit_message_text(
            f"❌ Backend Error\n\n{detail}"
        )
        return

    data = response.json()

    label = (
        "📋 Job Description"
        if doc_type == "jd"
        else "📄 Resume"
    )

    message = (
        f"✅ File uploaded successfully.\n\n"
        f"Type : {label}\n"
        f"File : {data['filename']}"
    )

    if data.get("candidate_name"):
        message += (
            f"\nCandidate : {data['candidate_name']}"
        )

    await query.edit_message_text(message)


async def score(update: Update, context: ContextTypes.DEFAULT_TYPE):

    chat_key = get_chat_key(update, context)

    session_id = get_session_id(chat_key)

    await update.message.reply_text(
        "⏳ Scoring resumes...\nPlease wait..."
    )

    try:

        response = requests.post(
            f"{BACKEND_URL}/session/{session_id}/score",
            timeout=300,
        )

    except Exception as e:

        await update.message.reply_text(
            f"❌ Backend not reachable.\n\n{e}"
        )
        return

    if response.status_code != 200:

        try:
            detail = response.json()["detail"]
        except Exception:
            detail = response.text

        await update.message.reply_text(
            f"❌ {detail}"
        )
        return

    data = response.json()

    await update.message.reply_text(
        f"✅ JD Used:\n{data['jd_filename']}"
    )

    for index, result in enumerate(data["results"], start=1):

        candidate = (
            result.get("candidate_name")
            or result["resume_filename"]
        )

        matched = (
            ", ".join(result["matched_skills"])
            if result["matched_skills"]
            else "None"
        )

        missing = (
            ", ".join(result["missing_skills"])
            if result["missing_skills"]
            else "None"
        )

        message = (
            f"🏆 Candidate #{index}\n\n"
            f"👤 {candidate}\n\n"
            f"⭐ Final Score : {result['final_score']}/100\n\n"
            f"Keyword : {result['keyword_score']}\n"
            f"Semantic : {result['semantic_score']}\n"
            f"Experience : {result['experience_score']}\n"
            f"Format : {result['format_score']}\n\n"
            f"✅ Matched Skills\n"
            f"{matched}\n\n"
            f"❌ Missing Skills\n"
            f"{missing}\n\n"
            f"💡 Summary\n"
            f"{result['summary']}"
        )

        await update.message.reply_text(message)

    failures = data.get("failures") or []
    if failures:
        lines = ["⚠️ Some resumes could not be scored:"]
        for f in failures:
            lines.append(f"• {f['resume_filename']}: {f['error']}")
        await update.message.reply_text("\n".join(lines))


# NOTE: this was previously indented so it sat *inside* score()'s for-loop,
# which nested it as a local function instead of a top-level handler.
# It's now un-indented back to module level, where run_polling can register it.
async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):

    chat_key = get_chat_key(update, context)
    session_id = get_session_id(chat_key)

    question = update.message.text

    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id,
        action=ChatAction.TYPING,
    )

    try:

        response = requests.post(
            f"{BACKEND_URL}/session/{session_id}/ask",
            json={
                "question": question
            },
            timeout=300,
        )

    except Exception as e:

        await update.message.reply_text(
            f"❌ Backend not reachable.\n\n{e}"
        )
        return

    if response.status_code != 200:

        try:
            detail = response.json()["detail"]
        except Exception:
            detail = response.text

        await update.message.reply_text(
            f"❌ {detail}"
        )
        return

    answer = response.json()["answer"]

    await update.message.reply_text(answer)


def main():

    if not TELEGRAM_TOKEN:
        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN is missing in your .env file."
        )

    logger.info("Starting ResuMindBot...")

    application = (
        ApplicationBuilder()
        .token(TELEGRAM_TOKEN)
        .build()
    )

    application.add_handler(
        CommandHandler("start", start)
    )

    application.add_handler(
        CommandHandler("reset", reset)
    )

    application.add_handler(
        CommandHandler("score", score)
    )

    application.add_handler(
        MessageHandler(
            filters.Document.ALL,
            handle_document,
        )
    )

    application.add_handler(
        CallbackQueryHandler(
            handle_file_type_choice
        )
    )

    application.add_handler(
        MessageHandler(
            filters.TEXT & ~filters.COMMAND,
            handle_text,
        )
    )

    logger.info("Bot is running...")

    application.run_polling(
        drop_pending_updates=True
    )


if __name__ == "__main__":
    main()