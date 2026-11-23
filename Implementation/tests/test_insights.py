import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from notedigest.extractive import compress_text
from notedigest.insights import Retriever, analyze, build_pipeline, extract_entities, sentence_sentiment, segment_sections, topic_model
from notedigest.nlp_core import count_syllables, flesch_band, light_stem, rake_keyphrases, text_statistics, tokenize, top_terms
from notedigest.preprocessing import split_sentences

NLP = ("Machine translation systems often struggle with low-resource languages. Neural networks learn patterns from large corpora of text. "
       "Transformers use attention to model long-range dependencies in sentences. Pretrained language models improve summarisation quality. "
       "Training language models requires large datasets and powerful hardware. Evaluation metrics compare generated summaries with human references. "
       "Tokenisation splits sentences into words before language models read them. Embeddings represent words as dense vectors for neural networks. ")
CLIMATE = ("Global temperatures have increased since the industrial era. Scientists warn that coastal cities face serious flooding risks. "
           "Carbon emissions from factories threaten fragile ecosystems. Governments promised to reduce emissions and invest in solar energy. "
           "Solar panels and wind turbines produce clean electricity without pollution. Forests absorb carbon dioxide and protect biodiversity. "
           "Rising sea levels erode beaches and displace coastal communities. Renewable energy costs have dropped in many developing countries. ")
FOOTBALL = ("The football season began on Saturday with a thrilling match in London. The home team won after a brilliant second half. "
            "Fans celebrated outside the stadium until midnight. The coach praised the defenders and the goalkeeper. "
            "Injuries remain a concern for the squad before the cup final. Midfielders ran many kilometres during the match. "
            "The league table shows the champions ahead by three points. Young players are getting more opportunities in the first team. ")
TEXT = NLP + CLIMATE + FOOTBALL


def test_stemmer_and_syllables():
    assert light_stem("studies") == "study" and light_stem("running") == "run"
    assert light_stem("summarising") == light_stem("summarised") == light_stem("summarise")
    assert count_syllables("computer") == 3 and count_syllables("the") == 1
    assert flesch_band(95) == "Very easy" and flesch_band(10) == "Very difficult"


def test_top_terms_merge_inflections():
    terms = dict(top_terms("The model trains. Models train models. Training a model is easy.", 5))
    assert terms.get("models", 0) + terms.get("model", 0) >= 4


def test_text_statistics():
    sents = split_sentences(NLP)
    stats = text_statistics(NLP, sents)
    assert stats["sentences"] == 8 and stats["words"] == len(tokenize(NLP))
    assert 0 <= stats["flesch_reading_ease"] <= 100


def test_rake_prefers_multiword_phrases():
    phrases = dict(rake_keyphrases("Neural networks learn from data. Deep neural networks need data. Pretrained language models help.", 5))
    assert any("neural networks" in p for p in phrases) and "data" in phrases


def test_sentiment_negation_and_boosters():
    pos, _ = sentence_sentiment("This is really great!")
    neg, _ = sentence_sentiment("This is not good.")
    neutral, has = sentence_sentiment("The table has four legs.")
    assert pos > 0.3 and neg < 0 and neutral == 0 and not has


def test_entities():
    ents = extract_entities("Dr. Anita Sharma of IIT Madras met officials in Paris on March 5, 2024. The budget is Rs. 50 crore, up 12%.")
    assert ents["PERSON"][0][0] == "Anita Sharma"
    assert ("Paris", 1) in ents["LOCATION"]
    assert any("March 5, 2024" in d for d, _ in ents["DATE"])
    assert ents["PERCENT"][0][0] == "12%" and ents["MONEY"]


def test_topics_and_sections_find_three_themes():
    sents = split_sentences(TEXT)
    assert len(topic_model(sents)) >= 2
    sections = segment_sections(sents, [float(i * 10) for i in range(len(sents))])
    assert 2 <= len(sections) <= 4
    assert sections[0]["time"] == 0.0 and sections[0]["start"] == 0 and sections[-1]["end"] == len(sents)
    # one boundary should land near the NLP -> climate switch (sentence 8) and one near climate -> football (16)
    starts = [s["start"] for s in sections[1:]]
    assert any(abs(s - 8) <= 2 for s in starts) and any(abs(s - 16) <= 2 for s in starts)


def test_retriever_answers_questions():
    sents = split_sentences(TEXT)
    retriever = Retriever(sents, [float(i) for i in range(len(sents))])
    hit = retriever.ask("why are sea levels rising?")[0]
    assert "sea levels" in hit["text"]
    assert retriever.ask("quantum chromodynamics lattice gauge")  == []


def test_analyze_and_pipeline_trace():
    result = analyze(TEXT)
    assert result.stats["sentences"] == 24 and result.sentiment["label"]
    steps = build_pipeline(type("D", (), {"source_type": "text", "kind": "Pasted text"})(), result, "TextRank", len(TEXT))
    assert len(steps) >= 10 and all({"name", "concept", "detail"} <= set(s) for s in steps)
    assert "sentences" not in result.to_dict()


def test_compress_text_keeps_budget():
    long_text = (TEXT + " ") * 20
    short = compress_text(long_text, max_words=300)
    assert len(short.split()) <= 450 and len(short.split()) < len(long_text.split())
    assert compress_text(NLP, 5000) == NLP
