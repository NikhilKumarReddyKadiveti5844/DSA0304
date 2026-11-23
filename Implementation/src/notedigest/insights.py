"""Higher-level NLP analyses: sentiment, entities, topics, segmentation and question answering.

Everything here runs locally with scikit-learn / numpy only:
* Lexicon-based sentiment analysis with negation and intensifier handling (VADER-style).
* Rule- and gazetteer-based named-entity recognition (regex patterns + capitalisation rules).
* Topic modelling with NMF over TF-IDF.
* Topic segmentation (TextTiling-style) to split long text / videos into sections.
* Information retrieval question answering (TF-IDF + cosine similarity over passages).
"""
from __future__ import annotations

import math
import re
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .nlp_core import (STOPWORDS, light_stem, make_analyzer, rake_keyphrases, text_statistics,
                       tokenize, top_bigrams, top_terms)
from .preprocessing import split_sentences

# =========================================================================== sentiment
_LEX: dict[str, float] = {}
for _w in """good great nice happy glad enjoy enjoyed beautiful brilliant success successful win winning benefit benefits helpful
useful effective efficient improve improved improvement easy simple clear powerful strong safe reliable accurate fast innovative
positive perfect valuable growth gain gains progress advantage opportunity recommend support thank thanks hope exciting fun
interesting popular free smart creative comfortable confident trust quality enhance boost achieve achieved achievement solve solved
solution reward pleasant favorable favourable healthy stable secure remarkable fine ideal lucky proud bright thrive flexible
seamless robust scalable elegant rich better impressive stunning delightful friendly generous calm inspiring productive
accessible convenient affordable engaging important""".split():
    _LEX[_w] = 1.5
for _w in "excellent amazing awesome best love fantastic outstanding wonderful superb incredible breakthrough extraordinary".split():
    _LEX[_w] = 2.7
for _w in """bad poor sad angry fail failure failed problem difficult hard confusing slow weak risk risky danger dangerous harm harmful
loss lose lost crisis threat fear afraid worry worried pain painful wrong error mistake bug broken crash expensive costly waste
useless boring ugly fraud scam corrupt attack war kill death die disease ill sick damage decline drop shortage unfortunately
disappointing disappointed frustrating frustrated annoying stress stressful trouble struggle violence violent poverty hunger cheat
lie lies unsafe insecure unreliable inaccurate limited lack lacking negative nervous anxious hostile bias biased unfair delay
delayed cancel cancelled reject rejected defeat deficit worse complicated issue issues""".split():
    _LEX[_w] = -1.5
for _w in "terrible awful horrible worst hate disaster catastrophe tragic devastating disgusting nightmare".split():
    _LEX[_w] = -2.7

NEGATIONS = frozenset("not no never none neither nor without hardly barely cannot nothing nobody".split())
BOOSTERS = frozenset("very extremely really highly incredibly absolutely totally truly especially remarkably".split())
DAMPENERS = frozenset("slightly somewhat barely fairly rather kinda partly marginally".split())
_SENT_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?")


def sentence_sentiment(sentence: str) -> tuple[float, bool]:
    """Compound score in [-1, 1] and whether the sentence contained any opinion word."""
    toks = _SENT_TOKEN.findall(sentence.lower().replace("’", "'"))
    total, hits = 0.0, 0
    for i, tok in enumerate(toks):
        base = _LEX.get(tok)
        if base is None:
            continue
        window = toks[max(0, i - 3):i]
        mult = 1.0
        if any(w in NEGATIONS or w.endswith("n't") for w in window):
            mult *= -0.74
        for w in window[-2:]:
            if w in BOOSTERS:
                mult *= 1.3
            elif w in DAMPENERS:
                mult *= 0.7
        total += base * mult
        hits += 1
    return total / math.sqrt(total * total + 15), hits > 0


def sentiment_label(score: float) -> str:
    if score >= 0.5:
        return "Very positive"
    if score >= 0.15:
        return "Positive"
    if score > -0.15:
        return "Neutral / balanced"
    if score > -0.5:
        return "Negative"
    return "Very negative"


def analyze_sentiment(sentences: list[str]) -> dict:
    scores, polar = [], []
    for s in sentences:
        score, has = sentence_sentiment(s)
        scores.append(score)
        if has:
            polar.append(score)
    overall = float(np.mean(polar)) if polar else 0.0
    pos = sum(1 for s in scores if s >= 0.1)
    neg = sum(1 for s in scores if s <= -0.1)
    bins = max(1, min(40, len(scores)))
    edges = np.linspace(0, len(scores), bins + 1, dtype=int)
    timeline = [float(np.mean(scores[a:b])) if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])]
    return {"score": round(overall, 3), "label": sentiment_label(overall), "positive": pos, "negative": neg,
            "neutral": len(scores) - pos - neg, "coverage": round(len(polar) / max(1, len(scores)), 2),
            "timeline": timeline}


# =========================================================================== entities
_MONTHS = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_PATTERNS = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("URL", re.compile(r"https?://\S+|www\.\S+")),
    ("MONEY", re.compile(r"(?:[$€£₹]|Rs\.?\s?|INR\s?|USD\s?)\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|trillion|crore|lakh|thousand|bn|k|m)\b)?|\b\d[\d,]*(?:\.\d+)?\s?(?:dollars|euros|rupees|pounds)\b", re.I)),
    ("PERCENT", re.compile(r"\b\d+(?:\.\d+)?\s?(?:%|percent|per cent)")),
    ("DATE", re.compile(rf"\b{_MONTHS}\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS}\b\.?(?:,?\s+\d{{4}})?|\b{_MONTHS}\s+\d{{4}}\b|\b\d{{1,4}}[/-]\d{{1,2}}[/-]\d{{1,4}}\b|\b(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day\b|\b(?:19|20)\d{{2}}\b")),
]
_TITLES = {"mr", "mrs", "ms", "dr", "prof", "professor", "sir", "president", "minister", "mayor", "senator", "captain", "judge"}
_ORG_WORDS = set("""University Institute College School Bank Ministry Department Association Foundation Council Commission Corporation Company
Inc Ltd LLC Labs Technologies Systems Group Society Agency Organization Organisation Party Club Court Hospital Academy Forum Network
Google Microsoft Apple Amazon Meta OpenAI Anthropic Facebook Twitter Netflix Tesla IBM Intel Nvidia Samsung Oracle Wikipedia YouTube
UNESCO UN WHO NASA ISRO IIT NIT IISc MIT""".split())
_DEMONYMS = set("""Indian American British Chinese Japanese English European African Asian French German Spanish Italian Russian Korean
Canadian Australian Tamil Hindi Hindu Muslim Christian""".split())
_FIRST_NAMES = set("""james john robert michael william david richard joseph thomas charles mary patricia jennifer linda elizabeth barbara susan
jessica sarah karen daniel matthew anthony mark paul steven andrew kenneth joshua kevin brian george edward ronald timothy jason
jeff jeffrey ryan jacob gary nicholas eric jonathan stephen larry justin scott brandon benjamin samuel frank gregory alexander
raj rahul amit ankit priya anjali arjun ravi vijay suresh ramesh sanjay sachin virat rohit ananya divya kavya neha pooja sneha
narendra manmohan indira mahatma abdul albert isaac alan stephen elon bill steve tim sundar satya jensen marie ada""".split())
_PLACES = set("""india china usa america canada mexico brazil argentina russia france germany italy spain portugal england britain scotland
ireland japan korea singapore malaysia indonesia thailand vietnam pakistan bangladesh nepal sri lanka australia zealand africa
egypt nigeria kenya europe asia antarctica london paris berlin rome madrid tokyo beijing shanghai delhi mumbai chennai bangalore
bengaluru kolkata hyderabad pune ahmedabad jaipur lucknow kochi madurai coimbatore tamil nadu kerala karnataka maharashtra gujarat
punjab bengal california texas florida york washington boston chicago seattle dubai singapore sydney melbourne toronto""".split())
_CAP = re.compile(r"^[A-Z][A-Za-z0-9&'’.-]*$")
_LINK = {"of", "for", "the", "and", "de", "van", "von", "al", "bin"}
_STARTERS = {"the", "a", "an", "in", "on", "at", "it", "this", "that", "these", "those", "we", "he", "she", "they", "you", "i",
             "if", "but", "and", "or", "so", "as", "for", "from", "with", "when", "while", "after", "before", "however", "also",
             "there", "here", "what", "why", "how", "who", "which", "where", "then", "now", "yes", "no", "to", "by", "of"}


def _classify(tokens: list[str]) -> str:
    joined = " ".join(tokens)
    low = [t.lower().strip(".") for t in tokens]
    if len(tokens) == 1 and tokens[0].isupper() and 2 <= len(tokens[0]) <= 7:
        return "ORG" if tokens[0] in _ORG_WORDS else "ACRONYM"
    if low[0] in _TITLES:
        return "PERSON"
    if any(t in _ORG_WORDS for t in tokens):
        return "ORG"
    if joined.lower() in _PLACES or all(t in _PLACES for t in low) or any(t in _PLACES for t in low):
        return "LOCATION"
    if 1 < len(tokens) <= 3 and low[0] in _FIRST_NAMES:
        return "PERSON"
    return "ENTITY"


def extract_entities(text: str, per_type: int = 10) -> dict[str, list[tuple[str, int]]]:
    found: dict[str, Counter] = {}
    scrubbed = text
    for label, pat in _PATTERNS:
        for m in pat.finditer(text):
            found.setdefault(label, Counter())[m.group(0).strip(" .,")] += 1
        scrubbed = pat.sub(" ", scrubbed)
    lowercase_seen = set(re.findall(r"\b[a-z]{3,}\b", text))
    capital_mid = Counter()
    sentences = split_sentences(scrubbed)
    runs: list[tuple[list[str], bool]] = []
    for sent in sentences:
        words = re.findall(r"[A-Za-z0-9&'’.-]+", sent)
        i = 0
        while i < len(words):
            w = words[i]
            if _CAP.match(w) and (w.lower().strip(".") not in _STARTERS or i > 0 and w.isupper()):
                run = [w.strip(".")]
                j = i + 1
                while j < len(words):
                    nxt = words[j]
                    if _CAP.match(nxt):
                        run.append(nxt.strip("."))
                        j += 1
                    elif nxt.lower() in _LINK and j + 1 < len(words) and _CAP.match(words[j + 1]) and run[0] in _ORG_WORDS:
                        run.append(nxt)
                        j += 1
                    else:
                        break
                at_start = i == 0
                runs.append((run, at_start))
                if not at_start:
                    capital_mid[" ".join(run).lower()] += 1
                i = j
            else:
                i += 1
    for run, at_start in runs:
        while run and run[-1].lower() in _LINK:
            run = run[:-1]
        if not run:
            continue
        key = " ".join(run)
        low = key.lower()
        known = run[0].lower() in _FIRST_NAMES or any(t.lower() in _PLACES or t in _ORG_WORDS for t in run)
        if len(run) == 1 and not run[0].isupper() and not known:
            if at_start and (low in lowercase_seen or capital_mid[low] == 0):
                continue
            if low in STOPWORDS or low in lowercase_seen and capital_mid[low] == 0:
                continue
        if len(key) < 2 or low in STOPWORDS or (len(run) == 1 and run[0] in _DEMONYMS):
            continue
        label = _classify(run)
        if label == "PERSON" and len(run) > 1 and run[0].lower() in _TITLES:
            key = " ".join(run[1:])
        found.setdefault(label, Counter())[key] += 1
    return {k: v.most_common(per_type) for k, v in found.items() if v}


# =========================================================================== topics
def topic_model(sentences: list[str], n_topics: int | None = None, terms_per_topic: int = 7) -> list[dict]:
    """NMF topic model over blocks of sentences (needs a reasonably long text)."""
    if len(sentences) < 12:
        return []
    block = max(3, len(sentences) // 20)
    blocks = [" ".join(sentences[i:i + block]) for i in range(0, len(sentences), block)]
    if len(blocks) < 4:
        return []
    k = n_topics or max(2, min(5, len(blocks) // 3))
    try:
        vec = TfidfVectorizer(analyzer=make_analyzer(stem=False), max_df=0.85, sublinear_tf=True)
        matrix = vec.fit_transform(blocks)
        if matrix.shape[1] < k * 2:
            return []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nmf = NMF(n_components=k, init="nndsvda", random_state=0, max_iter=500)
            doc_topic = nmf.fit_transform(matrix)
    except ValueError:
        return []
    terms = np.array(vec.get_feature_names_out())
    share = doc_topic.sum(axis=0)
    share = share / share.sum() if share.sum() else share
    out = []
    for idx in np.argsort(-share):
        top = terms[np.argsort(-nmf.components_[idx])[:terms_per_topic]]
        out.append({"terms": top.tolist(), "share": round(float(share[idx]), 3)})
    return out


# =========================================================================== segmentation
def _section_title(vectorizer_terms, row: np.ndarray, k: int = 3) -> str:
    order = np.argsort(-row)[:k]
    words = [vectorizer_terms[i] for i in order if row[i] > 0]
    return " · ".join(w.title() for w in words) or "Section"


def segment_sections(sentences: list[str], times: list[float] | None = None, max_sections: int = 10,
                     sentences_per_section: int = 9) -> list[dict]:
    """TextTiling-style topic segmentation.

    Adjacent windows of sentences are compared with cosine similarity of TF-IDF vectors. Gaps
    where similarity dips lowest relative to the neighbouring peaks (the 'depth score') are the
    topic boundaries. Each section gets a keyword title and its most central sentence.
    """
    n = len(sentences)
    if n < 6:
        return []
    try:
        vec = TfidfVectorizer(analyzer=make_analyzer(stem=True), sublinear_tf=True)
        matrix = vec.fit_transform(sentences).toarray()
    except ValueError:
        return []
    want = int(min(max_sections, max(1, round(n / sentences_per_section))))
    cuts: list[int] = []
    if want > 1:
        w = int(min(8, max(3, n // (want * 2))))
        sims = np.full(n, 1.0)
        for gap in range(w, n - w + 1):
            left = matrix[gap - w:gap].sum(axis=0)
            right = matrix[gap:gap + w].sum(axis=0)
            denom = np.linalg.norm(left) * np.linalg.norm(right)
            sims[gap] = float(left @ right / denom) if denom else 1.0
        depth = np.zeros(n)
        for gap in range(w, n - w + 1):
            lp = max(sims[max(w, gap - w):gap + 1])
            rp = max(sims[gap:min(n - w + 1, gap + w + 1)])
            depth[gap] = (lp - sims[gap]) + (rp - sims[gap])
        for gap in np.argsort(-depth):
            if len(cuts) >= want - 1 or depth[gap] <= 0:
                break
            if all(abs(int(gap) - c) >= max(w, 4) for c in cuts) and w <= gap <= n - w:
                cuts.append(int(gap))
        cuts.sort()
    bounds = [0] + cuts + [n]
    seg_terms = np.array(vec.get_feature_names_out())
    seg_docs = [" ".join(sentences[a:b]) for a, b in zip(bounds[:-1], bounds[1:])]
    seg_vec = TfidfVectorizer(analyzer=make_analyzer(stem=False), sublinear_tf=True)
    try:
        seg_matrix = seg_vec.fit_transform(seg_docs).toarray()
        seg_vocab = seg_vec.get_feature_names_out()
    except ValueError:
        seg_matrix, seg_vocab = None, None
    sections = []
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        block = matrix[a:b]
        centroid = block.mean(axis=0)
        central = a + int(np.argmax(block @ centroid)) if centroid.any() else a
        title = _section_title(seg_vocab, seg_matrix[i]) if seg_matrix is not None else f"Section {i + 1}"
        sections.append({"index": i + 1, "title": title, "start": a, "end": b, "sentences": b - a,
                         "time": times[a] if times else None, "key_sentence": sentences[central]})
    return sections


# =========================================================================== question answering
class Retriever:
    """Answer questions by retrieving the most similar passages (TF-IDF + cosine similarity)."""

    def __init__(self, sentences: list[str], times: list[float] | None = None, window: int = 2):
        self.sentences, self.times, self.window = sentences, times, window
        self.passages = [" ".join(sentences[i:i + window]) for i in range(len(sentences))]
        self.vectorizer = TfidfVectorizer(analyzer=make_analyzer(stem=True, ngrams=2), sublinear_tf=True)
        try:
            self.matrix = self.vectorizer.fit_transform(self.passages) if self.passages else None
        except ValueError:
            self.matrix = None

    def ask(self, question: str, top_k: int = 3, min_score: float = 0.05) -> list[dict]:
        if self.matrix is None or not question.strip():
            return []
        sims = cosine_similarity(self.vectorizer.transform([question]), self.matrix).ravel()
        chosen: list[dict] = []
        for idx in np.argsort(-sims):
            if sims[idx] < min_score or len(chosen) >= top_k:
                break
            if all(abs(int(idx) - c["index"]) > self.window for c in chosen):
                chosen.append({"index": int(idx), "score": round(float(sims[idx]), 3), "text": self.passages[idx],
                               "time": self.times[idx] if self.times else None})
        return chosen


# =========================================================================== orchestration
@dataclass
class Analysis:
    sentences: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    sentiment: dict = field(default_factory=dict)
    entities: dict = field(default_factory=dict)
    keyphrases: list = field(default_factory=list)
    top_terms: list = field(default_factory=list)
    bigrams: list = field(default_factory=list)
    topics: list = field(default_factory=list)
    sections: list = field(default_factory=list)
    pipeline_counts: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        data = asdict(self)
        data.pop("sentences", None)
        return data


def analyze(text: str, sentences: list[str] | None = None, times: list[float] | None = None) -> Analysis:
    sentences = sentences or split_sentences(text)
    tokens = tokenize(text)
    content = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    stems = {light_stem(t) for t in content}
    try:
        shape = TfidfVectorizer(analyzer=make_analyzer(stem=True)).fit_transform(sentences or [text]).shape
    except ValueError:
        shape = (len(sentences), 0)
    return Analysis(
        sentences=sentences,
        stats=text_statistics(text, sentences),
        sentiment=analyze_sentiment(sentences),
        entities=extract_entities(text),
        keyphrases=rake_keyphrases(text, 12),
        top_terms=top_terms(text, 15),
        bigrams=top_bigrams(sentences, 8),
        topics=topic_model(sentences),
        sections=segment_sections(sentences, times),
        pipeline_counts={"tokens": len(tokens), "content_tokens": len(content), "types": len(set(tokens)),
                         "stems": len(stems), "tfidf_rows": shape[0], "tfidf_cols": shape[1]},
    )


def build_pipeline(doc, analysis: Analysis, model_used: str, raw_chars: int) -> list[dict]:
    """Human-readable trace of the NLP steps that were applied (shown in the 'NLP Pipeline' tab)."""
    c, s = analysis.pipeline_counts, analysis.stats
    removed = c["tokens"] - c["content_tokens"]
    where = {"youtube": "Fetched the video's caption track and re-segmented captions into sentence-like units",
             "web": "Downloaded the page and removed boilerplate with paragraph scoring",
             "social": "Read the post through the platform's public data / link-preview metadata (with video subtitles or speech-to-text where available)",
             "file": f"Parsed the {doc.kind.lower()} into plain text",
             "text": "Used the pasted text directly"}.get(doc.source_type, "Loaded the text")
    return [
        {"name": "Ingestion", "concept": "Information extraction", "detail": f"{where} ({raw_chars:,} characters)."},
        {"name": "Cleaning & normalisation", "concept": "Text pre-processing", "detail": f"Normalised whitespace and artefacts → {s['characters']:,} characters."},
        {"name": "Sentence segmentation", "concept": "Rule-based tokenisation", "detail": f"{s['sentences']:,} sentences, {s['avg_sentence_length']} words on average (abbreviations protected)."},
        {"name": "Tokenisation", "concept": "Word tokens", "detail": f"{c['tokens']:,} word tokens, {c['types']:,} distinct."},
        {"name": "Stop-word removal", "concept": "Noise filtering", "detail": f"Removed {removed:,} stop/filler words ({removed / max(1, c['tokens']):.0%}); {c['content_tokens']:,} content tokens remain."},
        {"name": "Stemming", "concept": "Morphological normalisation", "detail": f"Merged inflections: {c['types']:,} word types → {c['stems']:,} stems."},
        {"name": "TF-IDF vectorisation", "concept": "Vector space model", "detail": f"Sentence × term matrix of shape {c['tfidf_rows']} × {c['tfidf_cols']}."},
        {"name": "Summarisation", "concept": "Extractive / abstractive generation", "detail": f"Model used: {model_used}."},
        {"name": "Keyphrase extraction", "concept": "RAKE + TF-IDF", "detail": f"{len(analysis.keyphrases)} keyphrases scored by word degree/frequency."},
        {"name": "Topic modelling", "concept": "NMF (matrix factorisation)", "detail": f"{len(analysis.topics)} latent topics found." if analysis.topics else "Text too short for topic modelling."},
        {"name": "Topic segmentation", "concept": "TextTiling (cosine-similarity valleys)", "detail": f"Split into {len(analysis.sections)} sections." if analysis.sections else "Text too short to segment."},
        {"name": "Sentiment analysis", "concept": "Lexicon + negation rules", "detail": f"Overall tone: {analysis.sentiment['label']} ({analysis.sentiment['score']:+.2f})."},
        {"name": "Named-entity recognition", "concept": "Regex patterns + gazetteers", "detail": f"{sum(len(v) for v in analysis.entities.values())} entities in {len(analysis.entities)} categories."},
        {"name": "Question answering", "concept": "Passage retrieval (TF-IDF + cosine)", "detail": "Questions are matched against stemmed uni/bi-gram passage vectors."},
    ]
