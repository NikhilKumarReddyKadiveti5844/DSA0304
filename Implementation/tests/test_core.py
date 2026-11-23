import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from notedigest.preprocessing import clean_text, split_sentences, chunk_text_by_words
from notedigest.extractive import lead3_summary, tfidf_summary, textrank_summary
from notedigest.keywords import extract_keywords
from notedigest.study_aids import generate_flashcards
from notedigest.evaluation import calculate_rouge

SAMPLE = ("Natural language processing helps computers understand human language. "
          "Text summarisation reduces long documents into shorter versions. "
          "TF-IDF measures the importance of words in a document. "
          "TextRank ranks sentences using similarity relationships. "
          "BART is a transformer model used for abstractive summarisation.")

def test_clean_and_split():
    assert clean_text("Hello   world.\n\nNext line.") == "Hello world.\nNext line."
    assert len(split_sentences(SAMPLE)) == 5

def test_extractive_models_return_source_sentences():
    assert lead3_summary(SAMPLE).startswith("Natural language processing")
    assert tfidf_summary(SAMPLE, 3)
    assert textrank_summary(SAMPLE, 3)

def test_keywords_and_flashcards():
    keys = extract_keywords(SAMPLE, 5)
    assert 1 <= len(keys) <= 5
    assert generate_flashcards(SAMPLE, keys)

def test_rouge_identical_text():
    scores = calculate_rouge("the cat sat on the mat", "the cat sat on the mat")
    assert all(abs(value - 1.0) < 1e-8 for value in scores.values())

def test_chunking():
    chunks = chunk_text_by_words(" ".join(["word"] * 1500), 600, 50)
    assert len(chunks) == 3
