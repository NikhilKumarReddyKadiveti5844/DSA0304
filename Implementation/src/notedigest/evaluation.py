"""ROUGE evaluation and human-rating log utilities."""
from __future__ import annotations
import csv
from pathlib import Path


def calculate_rouge(prediction: str, reference: str) -> dict[str, float]:
    """Return ROUGE-1, ROUGE-2 and ROUGE-L F1 scores (0..1)."""
    if not prediction.strip() or not reference.strip():
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = scorer.score(reference, prediction)
        return {key: float(scores[key].fmeasure) for key in ("rouge1", "rouge2", "rougeL")}
    except ImportError:
        # Lightweight fallback: token n-gram overlap F1 and LCS F1.
        import re
        def tokens(s): return re.findall(r"\b\w+\b", s.lower())
        def f1(a, b):
            from collections import Counter
            ca, cb = Counter(a), Counter(b)
            overlap = sum((ca & cb).values())
            if not a or not b or not overlap: return 0.0
            p, r = overlap / len(b), overlap / len(a)
            return 2*p*r/(p+r)
        def ngrams(ts, n): return [tuple(ts[i:i+n]) for i in range(len(ts)-n+1)]
        p, r = tokens(prediction), tokens(reference)
        # LCS dynamic programming
        row = [0] * (len(r) + 1)
        for x in p:
            prev = 0
            for j, y in enumerate(r, 1):
                old = row[j]
                row[j] = prev + 1 if x == y else max(row[j], row[j-1])
                prev = old
        lcs = row[-1]
        lcs_f = 0.0 if not p or not r or not lcs else 2*(lcs/len(p))*(lcs/len(r))/((lcs/len(p))+(lcs/len(r)))
        return {"rouge1": f1(ngrams(p, 1), ngrams(r, 1)),
                "rouge2": f1(ngrams(p, 2), ngrams(r, 2)), "rougeL": lcs_f}


def append_human_rating(path: str | Path, document: str, model: str,
                        correctness: int, readability: int, notes: str = "") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["document", "model", "correctness_1_to_5",
                                                    "readability_1_to_5", "notes"])
        if not exists:
            writer.writeheader()
        writer.writerow({"document": document, "model": model, "correctness_1_to_5": correctness,
                         "readability_1_to_5": readability, "notes": notes})
