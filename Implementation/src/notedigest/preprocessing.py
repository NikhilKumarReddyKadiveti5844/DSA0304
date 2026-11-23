"""Text and PDF ingestion plus lightweight NLP preprocessing."""
from __future__ import annotations
import re
from pathlib import Path
from typing import Iterable


def extract_pdf_text(file_or_path) -> str:
    """Extract text from a PDF file-like object or filesystem path using PyMuPDF."""
    if hasattr(file_or_path, "read"):
        payload = file_or_path.read()
        if hasattr(file_or_path, "seek"):
            file_or_path.seek(0)
    else:
        payload = Path(file_or_path).read_bytes()
    try:
        import fitz
    except ImportError:
        fitz = None
    if fitz is not None:
        document = fitz.open(stream=payload, filetype="pdf")
        try:
            pages = [page.get_text("text") for page in document]
        finally:
            document.close()
    else:  # fallback when PyMuPDF is not installed
        try:
            import io
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise RuntimeError("PyMuPDF (or pypdf) is required for PDF files. Install requirements.txt") from exc
        pages = [page.extract_text() or "" for page in PdfReader(io.BytesIO(payload)).pages]
    text = "\n".join(pages).strip()
    if not text:
        raise ValueError("No selectable text was found. This may be a scanned PDF; run OCR first.")
    return clean_text(text)


def clean_text(text: str) -> str:
    """Normalise whitespace and remove common extraction artefacts without deleting meaning."""
    if not isinstance(text, str):
        raise TypeError("Input must be text.")
    text = text.replace("\x00", " ").replace("\ufeff", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\t\f\v]+", " ", text)
    text = re.sub(r"[ ]{2,}", " ", text)
    text = re.sub(r" *\n+ *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """Sentence segmentation that works without downloading an NLTK model.

    A line break that follows sentence-ending punctuation is a hard boundary (bullets, table rows,
    paragraphs); any other line break is treated as a space (hard-wrapped PDF lines).
    """
    text = clean_text(text)
    if not text:
        return []
    sentences: list[str] = []
    for block in re.split(r"(?<=[.!?])\n+", text):
        block = block.replace("\n", " ")
        # Avoid splitting common abbreviations and decimal numbers where possible.
        protected = re.sub(r"\b(e\.g|i\.e|Dr|Mr|Mrs|Prof|Fig|No)\.", r"\1<prd>", block, flags=re.I)
        protected = re.sub(r"(?<=\d)\.(?=\d)", "<prd>", protected)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", protected)
        sentences += [p.replace("<prd>", ".").strip() for p in parts]
    return [s for s in sentences if len(re.findall(r"\w+", s)) >= 3]


def chunk_text_by_words(text: str, max_words: int = 650, overlap: int = 60) -> list[str]:
    """Create overlapping word chunks for long-document transformer inference."""
    words = text.split()
    if len(words) <= max_words:
        return [text]
    chunks: list[str] = []
    step = max(1, max_words - overlap)
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + max_words])
        if chunk:
            chunks.append(chunk)
        if start + max_words >= len(words):
            break
    return chunks
