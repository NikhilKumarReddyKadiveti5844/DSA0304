"""Extractive summarisation algorithms: Lead-3, TF-IDF scoring and TextRank."""
from __future__ import annotations
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .preprocessing import split_sentences


def _select_in_source_order(sentences: list[str], scores: np.ndarray, sentence_count: int) -> str:
    if not sentences:
        return ""
    count = max(1, min(int(sentence_count), len(sentences)))
    chosen = sorted(np.argsort(scores)[-count:].tolist())
    return " ".join(sentences[i] for i in chosen)


def lead3_summary(text: str, sentence_count: int = 3) -> str:
    """Baseline: return the first N sentences (Lead-3 by default)."""
    sentences = split_sentences(text)
    return " ".join(sentences[:max(1, sentence_count)])


def tfidf_summary(text: str, sentence_count: int = 4) -> str:
    """Rank sentences by mean TF-IDF term weight and restore original order."""
    sentences = split_sentences(text)
    if not sentences:
        return ""
    if len(sentences) <= sentence_count:
        return " ".join(sentences)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=12000)
    matrix = vectorizer.fit_transform(sentences)
    scores = np.asarray(matrix.sum(axis=1)).ravel() / np.maximum(1, np.asarray((matrix != 0).sum(axis=1)).ravel())
    return _select_in_source_order(sentences, scores, sentence_count)


def textrank_summary(text: str, sentence_count: int = 4, damping: float = 0.85,
                     iterations: int = 50) -> str:
    """TextRank sentence ranking using cosine similarity and PageRank-style updates."""
    sentences = split_sentences(text)
    n = len(sentences)
    if n == 0:
        return ""
    if n <= sentence_count:
        return " ".join(sentences)
    matrix = TfidfVectorizer(stop_words="english").fit_transform(sentences)
    similarity = cosine_similarity(matrix)
    np.fill_diagonal(similarity, 0.0)
    row_sums = similarity.sum(axis=1, keepdims=True)
    transition = np.divide(similarity, row_sums, out=np.zeros_like(similarity), where=row_sums != 0)
    scores = np.full(n, 1.0 / n)
    for _ in range(iterations):
        updated = (1 - damping) / n + damping * transition.T.dot(scores)
        if np.linalg.norm(updated - scores, ord=1) < 1e-8:
            scores = updated
            break
        scores = updated
    return _select_in_source_order(sentences, scores, sentence_count)


def compress_text(text: str, max_words: int = 2500) -> str:
    """Extract-then-abstract helper: keep the most central sentences (TextRank) within a word budget.

    Very long inputs (e.g. a 1-hour video transcript) are too slow for a transformer, so they are
    first reduced extractively, keeping the original sentence order.
    """
    sentences = split_sentences(text)
    if len(text.split()) <= max_words or len(sentences) < 5:
        return text
    avg = max(1.0, sum(len(s.split()) for s in sentences) / len(sentences))
    keep = max(3, int(max_words / avg))
    return textrank_summary(text, keep)
