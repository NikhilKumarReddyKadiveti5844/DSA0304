"""Keyword extraction using TF-IDF; optional KeyBERT enhancement."""
from __future__ import annotations
from sklearn.feature_extraction.text import TfidfVectorizer


def extract_keywords(text: str, top_n: int = 8, use_keybert: bool = False) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    if use_keybert:
        try:
            from keybert import KeyBERT
            model = KeyBERT(model="all-MiniLM-L6-v2")
            pairs = model.extract_keywords(text, keyphrase_ngram_range=(1, 2),
                                           stop_words="english", top_n=top_n)
            return [phrase for phrase, _ in pairs]
        except Exception:
            # A missing optional model/dependency should not break the core app.
            pass
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                 max_features=5000, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9-]{2,}\b")
    try:
        matrix = vectorizer.fit_transform([text])
    except ValueError:
        return []
    terms = vectorizer.get_feature_names_out()
    weights = matrix.toarray().ravel()
    ranked = sorted(zip(terms, weights), key=lambda item: item[1], reverse=True)
    return [term for term, score in ranked[:max(1, top_n)] if score > 0]
