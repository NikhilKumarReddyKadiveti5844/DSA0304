# NLP Project Mapping — Topic 9

| Brief requirement | Implementation |
|---|---|
| Project title: NoteDigest | Streamlit app title and README |
| Long text / PDF input | `app.py`, `preprocessing.py` |
| PDF extraction with PyMuPDF | `extract_pdf_text()` |
| Cleaning and sentence splitting | `clean_text()`, `split_sentences()` |
| Lead-3 baseline | `lead3_summary()` |
| TF-IDF / TextRank extractive methods | `tfidf_summary()`, `textrank_summary()` |
| BART abstractive main model | `bart_summary()` using `facebook/bart-large-cnn` |
| 3–5 sentence summary | Sidebar target length slider |
| 5–10 key terms | Keyword count slider |
| KeyBERT advanced keyword extraction | Optional checkbox/dependency |
| Revision sheet and flashcards | `study_aids.py` |
| ROUGE-1 / ROUGE-2 / ROUGE-L | `evaluation.py` and app tab |
| Human rating 1–5 on 20 samples | Human review tab and CSV log |
| Hallucination/factuality check | Source-visible output plus manual correctness rating; user must verify facts |
| CNN/DailyMail | CSV-based evaluation workflow; dataset not redistributed |
| Fine-tune on lecture notes | `fine_tune_bart.py` |
| **v2:** YouTube / web / any-file input | `ingest.py` — `load_url()`, `load_file()`, `load_youtube()` |
| **v2.1:** any link (X/Twitter, Reddit, Instagram, TikTok, JS pages) | `platforms.py` — `load_platform()` strategy chain |
| **v2:** Tokenisation, stop words, stemming, readability | `nlp_core.py` |
| **v2:** RAKE keyphrases | `rake_keyphrases()` |
| **v2:** Sentiment, rule-based NER | `insights.py` — `analyze_sentiment()`, `extract_entities()` |
| **v2:** Topic modelling (NMF) and TextTiling segmentation | `topic_model()`, `segment_sections()` |
| **v2:** Question answering by retrieval | `Retriever` |
| **v2:** Extract-then-abstract for long inputs | `compress_text()` + `bart_summary()` |

## System flow

```text
YouTube link / web page / PDF, Word, PowerPoint, Excel, EPUB, subtitles… / pasted text
       ↓
ingest.py (transcript, article or document extraction) → cleaning → sentence segmentation
       ↓
Lead-3 / TF-IDF / TextRank baseline OR BART abstractive model
       ↓
5–10 key terms (TF-IDF or optional KeyBERT)
       ↓
Summary + revision sheet + source-grounded flashcards
       ↓
Insights: sentiment · entities · RAKE · topics (NMF) · sections (TextTiling) · Ask-the-document (TF-IDF retrieval)
       ↓
ROUGE comparison + human correctness/readability rating
```

The required baseline and main model are implemented. Fine-tuning and KeyBERT are optional advanced extensions. The app does not claim experimental target scores until the student evaluates it on their own reference dataset.
