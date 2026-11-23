# NoteDigest — Lecture Notes and News Summariser

**Course:** DSA0304 — Natural Language Processing  
**Project:** Topic 9 (Advanced Text Summarisation)  
**Application:** Give NoteDigest a **link to almost anything (YouTube, X/Twitter, Reddit, Instagram, TikTok, Facebook, LinkedIn, any web page), a document (PDF, Word, PowerPoint, Excel, EPUB, …) or pasted text** → it generates a summary, key terms, NLP insights (sentiment, entities, topics, sections), an *Ask the document* Q&A search, a revision sheet and flashcards.

## 1. Project requirements implemented

- PDF text extraction with **PyMuPDF** and direct text input.
- Text cleaning, normalisation and sentence segmentation.
- **Baseline:** Lead-3, TF-IDF sentence scoring and TextRank extractive summarisation.
- **Main model:** pretrained **BART (`facebook/bart-large-cnn`)** abstractive summarisation, with overlapping chunks for long documents.
- **Keywords:** TF-IDF keyphrase extraction; optional KeyBERT enhancement.
- **Study aids:** one-page revision sheet and flashcards linked to source sentences.
- **Evaluation:** ROUGE-1, ROUGE-2 and ROUGE-L; manual correctness/readability ratings (1–5) saved to CSV.
- **Advanced extension:** script to fine-tune BART on paired lecture-note/teacher-summary data.
- Downloadable Markdown revision sheet, JSON flashcards and complete JSON result.

The app uses the extractive TextRank method if BART cannot be loaded, and clearly labels that fallback. BART weights are downloaded the first time the BART option is used; the app does not silently claim that the extractive fallback is BART.

## 1b. Version 2 — multi-source input and deeper NLP analysis

**New input sources** (`src/notedigest/ingest.py`)

| Source | How it is read |
|---|---|
| YouTube link (watch, youtu.be, shorts, embed) | Caption transcript via `youtube-transcript-api` (falls back to the caption URL in the page, then to the video description). Captions are re-segmented into timestamped sentences. |
| Any web page | Downloaded with `requests`, boilerplate (menus, ads, comments) removed with a Readability-style paragraph-scoring heuristic (BeautifulSoup). |
| **X/Twitter, Reddit, Instagram, TikTok, Facebook, LinkedIn, Threads, Mastodon, Vimeo, ...** (`platforms.py`) | A fallback chain, cheapest first: (1) public post data - X via fxtwitter, Reddit `.json` (post + top comments), TikTok oEmbed; (2) the page's Open Graph / JSON-LD preview text (captions); (3) optional `yt-dlp` for video titles, descriptions and subtitles; (4) optional speech-to-text of the audio (sidebar: *Transcribe video audio*); (5) optional reader service r.jina.ai for JavaScript-only pages (sidebar: *Use reader service* - the link is sent to that third party, so it is off by default). |
| Blocked or JavaScript-rendered pages | If a normal scrape returns almost no text or HTTP 403, the same fallback chain is tried before an error is shown. |
| Link to a PDF / Word / text file | Downloaded and routed to the matching file reader. |
| PDF, DOCX, PPTX (incl. speaker notes), XLSX, CSV/TSV, EPUB, HTML, RTF, Markdown/TXT, JSON, Jupyter notebooks | Parsed locally (Office formats are read directly from their XML, so no extra library is needed). |
| Subtitles (.srt / .vtt) | Timed cues → timestamped sentences. |
| Images (OCR) and audio/video (speech-to-text) | Optional: `pip install -r requirements-optional.txt` (Tesseract / faster-whisper). |

**New NLP analyses** (`nlp_core.py`, `insights.py`) — all run locally, no model download:

| Feature | NLP concept |
|---|---|
| Transcript clean-up and sentence re-segmentation | Text normalisation, sentence boundary detection |
| Word frequency with merged inflections | Tokenisation, stop-word removal, stemming (light Porter-style stemmer) |
| Readability (Flesch ease, grade level), lexical richness | Linguistic statistics, syllable heuristics |
| Keyphrases | **RAKE** algorithm (word degree / frequency) alongside TF-IDF |
| Sentiment and sentiment timeline | Lexicon-based sentiment with negation, booster and dampener handling (VADER-style) |
| Named entities (person, organisation, place, date, money, percent, acronym) | Rule-based NER: regex patterns, capitalisation rules, gazetteers |
| Latent topics | **NMF** topic model over TF-IDF |
| Sections / chapters (with video timestamps) | **TextTiling**-style topic segmentation using cosine-similarity valleys |
| Ask the document | Information-retrieval QA: stemmed uni/bi-gram TF-IDF + cosine similarity over passages |
| Long inputs + BART | Extract-then-abstract: TextRank compresses very long text before BART |
| NLP Pipeline tab | Shows each pipeline step that ran, with real counts, for explaining the project |

## 2. Folder structure

```text
NoteDigest/
├── app.py                       # Streamlit web application
├── evaluate_dataset.py          # Baseline/BART ROUGE comparison
├── fine_tune_bart.py            # Optional advanced fine-tuning
├── requirements.txt             # Core dependencies
├── requirements-keybert.txt     # Optional KeyBERT dependencies
├── requirements-optional.txt    # Optional OCR and speech-to-text
├── pyproject.toml
├── .env.example
├── README.md
├── src/notedigest/
│   ├── ingest.py                 # NEW: YouTube / web / file ingestion
│   ├── nlp_core.py               # NEW: tokenise, stem, readability, RAKE
│   ├── insights.py               # NEW: sentiment, NER, topics, sections, Q&A
│   ├── preprocessing.py          # PDF extraction, cleaning, sentence splitting
│   ├── extractive.py             # Lead-3, TF-IDF, TextRank
│   ├── abstractive.py            # BART inference and chunking
│   ├── keywords.py               # TF-IDF / KeyBERT keywords
│   ├── study_aids.py             # Revision sheet and flashcards
│   └── evaluation.py             # ROUGE and human-rating log
├── tests/                       # test_core.py, test_ingest.py, test_insights.py
├── data/references/README.md
└── reports/                      # Generated evaluation and human-rating files
```

## 3. Installation (Windows PowerShell)

Use Python 3.10 or 3.11. Open PowerShell in the project folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this once in the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## 4. Run the application

```powershell
streamlit run app.py
```

(`app.py` adds `src/` to the Python path itself, so `PYTHONPATH` is no longer required.)

Streamlit opens the app in your browser (normally `http://localhost:8501`). Choose a model in the sidebar, then pick a source — paste a link (YouTube or website), upload a file, or paste text — set the summary length and click **Generate NoteDigest**.

**Hardware note:** BART-large is a sizeable model. The first download needs internet and disk space. CPU inference works but may be slow; a CUDA-compatible PyTorch installation and NVIDIA GPU can speed it up. The extractive models run locally without downloading a transformer.

### Optional KeyBERT

```powershell
pip install -r requirements-keybert.txt
```

Then select “Use KeyBERT for keywords” in the sidebar. The first use may download a sentence-transformer model.

## 5. NLP algorithms

### A. Preprocessing
1. Extract text from each PDF page using PyMuPDF.
2. Normalise whitespace and remove null/extraction artefacts.
3. Segment text into sentences.
4. Split long input into overlapping chunks for transformer input limits.

### B. Extractive baseline
- **Lead-3:** selects the first three sentences.
- **TF-IDF:** represents sentences using word uni/bi-grams and ranks them by average term weight.
- **TextRank:** builds a sentence-similarity graph using TF-IDF cosine similarity, applies PageRank-style iterative scoring and selects the highest-ranked sentences. Selected sentences are restored to source order.

### C. Abstractive main model
BART encodes the input and generates new summary sentences using sequence-to-sequence transformer decoding. Long documents are chunked, summarised, and then condensed when needed. BART can paraphrase, so the output must be checked against the source for factual consistency.

### D. Keyword and revision generation
TF-IDF extracts 5–10 high-weight words/keyphrases. Optional KeyBERT uses contextual embeddings. The revision sheet selects source sentences containing extracted key terms. Flashcards use the key term as a prompt and a matching source sentence as the answer; they do not invent definitions.

### E. Evaluation
Compare generated summaries with teacher-written references using ROUGE-1, ROUGE-2 and ROUGE-L. Also rate factual correctness and readability from 1–5 for at least 20 samples. ROUGE measures text overlap and does not by itself detect hallucinations; manually verify each summary against its source.

## 6. Dataset and experiments

The project brief specifies CNN/DailyMail for news summarisation and a local DSA03 test set with teacher-written summaries for 20 sections. See `data/references/README.md` for the required CSV formats and commands. Do not report target scores as achieved until your own evaluation produces them.

Example:

```powershell
$env:PYTHONPATH = "src"
python evaluate_dataset.py --csv data/references/cnn_dailymail_sample.csv --limit 20
# Include BART (downloads weights if needed)
python evaluate_dataset.py --csv data/references/cnn_dailymail_sample.csv --limit 20 --bart
```

Optional academic-domain fine-tuning:

```powershell
pip install datasets accelerate
python fine_tune_bart.py --csv data/lecture_pairs.csv --output_dir models/notedigest-bart --epochs 2
```

Fine-tuning expects paired `text` and `summary` columns and is optional. It is best run with a suitable GPU.

## 7. Tests

```powershell
$env:PYTHONPATH = "src"
pip install pytest
pytest -q
```

The tests cover text cleaning, sentence segmentation, chunking, extractive algorithms, keyword/flashcard generation, ROUGE scoring, file readers (DOCX/PPTX/CSV/JSON/RTF/subtitles), web-article extraction, the YouTube loader (with a fake transcript library), stemming, RAKE, sentiment, entities, topics, segmentation and question answering. BART is not downloaded during unit tests.

## 8. Limitations and responsible use

- Social posts: NoteDigest never logs in, so private, deleted or login-only posts (much of Instagram/Facebook/LinkedIn) can only give their public preview caption. X posts are read one at a time (no full threads/replies). Platforms change their pages often; if one stops working, enable the reader service or paste the text.
- YouTube needs a video that has captions (manual or auto-generated). YouTube sometimes blocks transcript requests from VPNs / cloud servers; run the app on your own network or paste the transcript.
- Web pages that need JavaScript, a login or a paywall may return little text; save them as PDF/HTML and upload instead.
- The sentiment lexicon, entity rules and stemmer are deliberately small and rule-based (they are meant to demonstrate NLP concepts). They work best on English, well-punctuated text; auto-generated captions have no capitals so entity recognition is weak there.

- Scanned/image-only PDFs need OCR before upload; the current PDF extractor reads selectable text.
- BART may omit details or generate unsupported statements. Verify against the original document.
- The flashcards are source-grounded sentence prompts, not a full pedagogical question-generation model.
- ROUGE is an overlap metric; combine it with human review.
- The project does not include a pretrained model binary or CNN/DailyMail dataset. They are downloaded/prepared separately as described above.

## 9. Expected output

For a lecture-note section, NoteDigest displays a short generated summary, 5–10 key terms, a revision sheet and flashcards. The expected project output is a 3–5 sentence summary; actual summary text, confidence and evaluation scores depend on the input and model run.
