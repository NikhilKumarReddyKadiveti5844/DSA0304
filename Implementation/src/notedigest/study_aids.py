"""Create revision sheets and simple source-grounded flashcards."""
from __future__ import annotations
from .preprocessing import split_sentences
from .keywords import extract_keywords


def build_revision_sheet(title: str, summary: str, keywords: list[str], source_text: str) -> str:
    sentences = split_sentences(source_text)
    key_points = []
    for sentence in sentences:
        low = sentence.lower()
        if any(term.lower() in low for term in keywords):
            key_points.append(sentence)
        if len(key_points) == 5:
            break
    lines = [f"# {title or 'NoteDigest Revision Sheet'}", "", "## Quick summary", summary or "No summary generated.", "",
             "## Key terms", ", ".join(keywords) if keywords else "No key terms found.", "", "## Important points"]
    lines.extend([f"- {point}" for point in key_points] or ["- Review the source text for additional details."])
    return "\n".join(lines)


def generate_flashcards(text: str, keywords: list[str], limit: int = 8) -> list[dict[str, str]]:
    sentences = split_sentences(text)
    cards = []
    used = set()
    for term in keywords:
        for sentence in sentences:
            if term.lower() in sentence.lower() and term.lower() not in used:
                cards.append({"question": f"What does the source say about '{term}'?",
                              "answer": sentence})
                used.add(term.lower())
                break
        if len(cards) >= limit:
            break
    return cards
