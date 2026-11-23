"""Core NLP building blocks implemented from scratch (no model downloads needed).

Concepts covered: tokenisation, stop-word removal, stemming, n-grams, readability statistics
(Flesch scores), lexical diversity, and the RAKE keyphrase algorithm.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Spoken-language filler words are noise for keyword / topic analysis of transcripts.
SPEECH_FILLERS = frozenset("""um uh umm uhh hmm yeah okay ok like just really actually basically literally gonna wanna
kinda sorta so well right know mean thing things stuff lot bit going got get gets say said says let lets one also
us re ve ll don doesn didn isn aren wasn weren won hasn haven hadn shouldn couldn wouldn""".split())
STOPWORDS = frozenset(ENGLISH_STOP_WORDS) | SPEECH_FILLERS
STOPWORDS_LIST = sorted(STOPWORDS)

WORD_RE = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*")


# --------------------------------------------------------------------------- tokenisation
def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens (letters, with internal apostrophes / hyphens kept)."""
    return [t.lower() for t in WORD_RE.findall(text or "")]


def content_tokens(text: str) -> list[str]:
    """Tokens left after stop-word removal (and dropping 1-2 letter tokens)."""
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2]


# --------------------------------------------------------------------------- stemming
_DERIV = (("ization", "ize"), ("isation", "ise"), ("ational", "ate"), ("fulness", "ful"), ("ousness", "ous"),
          ("iveness", "ive"), ("ation", "ate"), ("ment", ""), ("ness", ""), ("ity", ""), ("able", ""),
          ("ible", ""), ("ally", ""), ("ably", ""), ("ly", ""))


def _has_vowel(s: str) -> bool:
    return any(c in "aeiouy" for c in s)


def light_stem(word: str) -> str:
    """A small Porter-style suffix stripper: plurals -> -ed/-ing -> derivational suffixes.

    It is deliberately simple (readable for a course project); it conflates 'summarise',
    'summarising' and 'summarised' but is not a full Porter stemmer.
    """
    w = word.lower()
    if len(w) <= 3:
        return w
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("s") and not w.endswith(("ss", "us", "is", "as")):
        w = w[:-1]
    for suf in ("ing", "ed"):
        if w.endswith(suf) and len(w) - len(suf) >= 3 and _has_vowel(w[:-len(suf)]):
            w = w[:-len(suf)]
            if w.endswith(("at", "bl", "iz")):
                w += "e"
            elif len(w) >= 2 and w[-1] == w[-2] and w[-1] not in "lsz":
                w = w[:-1]
            break
    for suf, rep in _DERIV:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[:-len(suf)] + rep
            break
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


def make_analyzer(stem: bool = False, ngrams: int = 1):
    """Build a scikit-learn ``analyzer`` callable: tokenise -> drop stop words -> (stem) -> n-grams."""
    def analyzer(text: str) -> list[str]:
        toks = content_tokens(text)
        if stem:
            toks = [light_stem(t) for t in toks]
        out = list(toks)
        if ngrams >= 2:
            out += [f"{a} {b}" for a, b in zip(toks, toks[1:])]
        return out
    return analyzer


def top_terms(text: str, n: int = 15) -> list[tuple[str, int]]:
    """Most frequent content words, with inflections merged by stem (shown as the commonest surface form)."""
    surface: dict[str, Counter] = defaultdict(Counter)
    for tok in content_tokens(text):
        surface[light_stem(tok)][tok] += 1
    rows = [(forms.most_common(1)[0][0], sum(forms.values())) for forms in surface.values()]
    return sorted(rows, key=lambda r: (-r[1], r[0]))[:n]


def top_bigrams(sentences: list[str], n: int = 10) -> list[tuple[str, int]]:
    """Frequent adjacent content-word pairs (simple collocations)."""
    counts: Counter = Counter()
    for s in sentences:
        toks = tokenize(s)
        for a, b in zip(toks, toks[1:]):
            if a not in STOPWORDS and b not in STOPWORDS and len(a) > 2 and len(b) > 2:
                counts[f"{a} {b}"] += 1
    return [(k, v) for k, v in counts.most_common(n) if v >= 2]


# --------------------------------------------------------------------------- readability
def count_syllables(word: str) -> int:
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word:
        return 0
    if len(word) <= 3:
        return 1
    word = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", word)
    word = re.sub(r"^y", "", word)
    return max(1, len(re.findall(r"[aeiouy]{1,2}", word)))


def flesch_band(score: float) -> str:
    for limit, label in ((90, "Very easy"), (80, "Easy"), (70, "Fairly easy"), (60, "Standard"),
                         (50, "Fairly difficult"), (30, "Difficult")):
        if score >= limit:
            return label
    return "Very difficult"


def text_statistics(text: str, sentences: list[str]) -> dict:
    words = tokenize(text)
    n_words = len(words)
    n_sent = max(1, len(sentences))
    syllables = sum(count_syllables(w) for w in words)
    wps = n_words / n_sent
    spw = syllables / max(1, n_words)
    flesch = 206.835 - 1.015 * wps - 84.6 * spw
    grade = 0.39 * wps + 11.8 * spw - 15.59
    types = len(set(words))
    return {
        "characters": len(text), "words": n_words, "sentences": len(sentences), "unique_words": types,
        "avg_sentence_length": round(wps, 1),
        "avg_word_length": round(sum(map(len, words)) / max(1, n_words), 2),
        "type_token_ratio": round(types / max(1, n_words), 3),
        "guiraud_index": round(types / math.sqrt(max(1, n_words)), 1),
        "flesch_reading_ease": round(max(0.0, min(100.0, flesch)), 1),
        "reading_level": flesch_band(flesch),
        "fk_grade": round(max(0.0, grade), 1),
        "reading_minutes": round(n_words / 200, 1),
    }


# --------------------------------------------------------------------------- RAKE
_RAKE_TOKEN = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*|[.,;:!?()\[\]\"“”—–]")


def rake_keyphrases(text: str, top_n: int = 10, max_words: int = 3) -> list[tuple[str, float]]:
    """RAKE (Rapid Automatic Keyword Extraction).

    Candidate phrases are runs of words between stop words / punctuation. Each word is scored by
    degree/frequency (how often it co-occurs in long phrases relative to how often it appears);
    a phrase scores the sum of its word scores.
    """
    phrases: list[tuple[str, ...]] = []
    current: list[str] = []
    for tok in _RAKE_TOKEN.findall((text or "").lower()):
        if tok in STOPWORDS or not tok[0].isalpha():
            if current:
                phrases.append(tuple(current))
                current = []
        else:
            current.append(tok)
    if current:
        phrases.append(tuple(current))
    phrases = [p for p in phrases if 1 <= len(p) <= max_words]
    freq, degree = Counter(), Counter()
    for p in phrases:
        for w in p:
            freq[w] += 1
            degree[w] += len(p)
    phrase_count = Counter(phrases)
    long_text = len((text or "").split()) > 300
    scored: dict[str, float] = {}
    for p, c in phrase_count.items():
        if len(p) == 1 and (len(p[0]) < 3 or (long_text and c < 2)):
            continue
        scored[" ".join(p)] = sum(degree[w] / freq[w] for w in p) * (1 + math.log(c))
    # ties are common in short texts: prefer phrases made of words that recur elsewhere
    return sorted(scored.items(), key=lambda kv: (-kv[1], -sum(freq[w] for w in kv[0].split()), kv[0]))[:top_n]
