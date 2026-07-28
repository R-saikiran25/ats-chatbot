"""
File parsing utilities. Converts uploaded PDF/DOCX/TXT files into clean plain text.
"""
import os
import re
import fitz  # pymupdf
import docx


def parse_file(filepath: str) -> str:
    """Dispatch to the right parser based on file extension."""
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".pdf":
        return _parse_pdf(filepath)
    elif ext == ".docx":
        return _parse_docx(filepath)
    elif ext in (".txt", ".md"):
        return _parse_txt(filepath)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Please upload PDF, DOCX, or TXT.")


def _parse_pdf(filepath: str) -> str:
    text_parts = []
    with fitz.open(filepath) as doc:
        for page in doc:
            text_parts.append(page.get_text())
    return _clean_text("\n".join(text_parts))


def _parse_docx(filepath: str) -> str:
    doc = docx.Document(filepath)
    parts = [p.text for p in doc.paragraphs]
    # also grab text inside tables (common in resume templates)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                parts.append(cell.text)
    return _clean_text("\n".join(parts))


def _parse_txt(filepath: str) -> str:
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return _clean_text(f.read())


def _clean_text(text: str) -> str:
    # collapse excessive whitespace/blank lines, keep it readable
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def guess_candidate_name(text: str, filename: str) -> str:
    """
    Best-effort guess of candidate name: first non-empty line if it looks like a name
    (short, no digits, no @), otherwise fall back to the filename.
    """
    for line in text.splitlines()[:5]:
        line = line.strip()
        if not line:
            continue
        if len(line.split()) <= 4 and not any(c.isdigit() for c in line) and "@" not in line:
            return line
    return os.path.splitext(filename)[0]
