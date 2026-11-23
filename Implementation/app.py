from __future__ import annotations

import html
import json
import sys
from pathlib import Path

# Make the `notedigest` package importable no matter how the app is started
# (e.g. `streamlit run app.py` without installing the package or setting PYTHONPATH).
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import streamlit as st  # noqa: E402

from notedigest.abstractive import bart_summary  # noqa: E402
from notedigest.evaluation import append_human_rating, calculate_rouge  # noqa: E402
from notedigest.extractive import compress_text, lead3_summary, textrank_summary, tfidf_summary  # noqa: E402
from notedigest.ingest import (UPLOAD_TYPES, IngestError, fmt_time, load_file, load_text,  # noqa: E402
                               load_url, youtube_video_id)
from notedigest.insights import Retriever, analyze, build_pipeline  # noqa: E402
from notedigest.keywords import extract_keywords  # noqa: E402
from notedigest.preprocessing import split_sentences  # noqa: E402
from notedigest.study_aids import build_revision_sheet, generate_flashcards  # noqa: E402

st.set_page_config(page_title="NoteDigest | NLP Summariser", page_icon="📚", layout="wide",
                   initial_sidebar_state="expanded")

# --------------------------------------------------------------------------------------- styling
st.markdown(r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@600;700&display=swap');
:root{--bg:#0a0e1f;--card:rgba(255,255,255,.055);--card2:rgba(255,255,255,.09);--line:rgba(255,255,255,.13);
--ink:#eef1ff;--muted:#a9b4d6;--a:#7c6cff;--b:#22d3ee;--c:#f472b6;--good:#34d399;--bad:#fb7185;--warn:#fbbf24}
html{font-size:18px}
html,body,.stApp,[data-testid="stAppViewContainer"]{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;color:var(--ink)!important}
.stApp{background:radial-gradient(1100px 620px at 8% -8%,rgba(124,108,255,.30),transparent 60%),
radial-gradient(900px 520px at 98% 2%,rgba(34,211,238,.20),transparent 55%),
radial-gradient(800px 500px at 50% 110%,rgba(244,114,182,.14),transparent 60%),linear-gradient(180deg,#0a0e1f,#0c1130)!important;background-attachment:fixed!important}
[data-testid="stHeader"]{background:transparent!important}
[data-testid="stSidebar"]{background:rgba(11,16,40,.94)!important;border-right:1px solid var(--line)}
[data-testid="stSidebar"] *{color:var(--ink)}
.block-container{max-width:1380px;padding-top:2rem;padding-bottom:4rem}
h1,h2,h3,h4{font-family:'Space Grotesk','Inter',sans-serif!important;color:#fff!important;letter-spacing:-.02em}
h3{font-size:1.45rem!important;margin-top:.4rem!important}
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li{font-size:1.05rem;line-height:1.75;color:var(--ink)}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:var(--muted)!important;font-size:.95rem!important}
label,[data-testid="stWidgetLabel"] p{font-size:1rem!important;font-weight:600!important;color:#dfe5ff!important}
hr{border-color:var(--line)!important}

/* hero */
.hero{position:relative;overflow:hidden;border:1px solid var(--line);border-radius:28px;padding:42px 46px;margin-bottom:22px;
background:linear-gradient(120deg,rgba(124,108,255,.22),rgba(34,211,238,.10) 55%,rgba(244,114,182,.12));backdrop-filter:blur(8px)}
.hero:after{content:"";position:absolute;right:-90px;top:-90px;width:340px;height:340px;border-radius:50%;
background:conic-gradient(from 90deg,#7c6cff,#22d3ee,#f472b6,#7c6cff);filter:blur(70px);opacity:.38}
.brand{font-family:'Space Grotesk',sans-serif;font-size:3.4rem;font-weight:700;line-height:1.05;letter-spacing:-.035em;position:relative;z-index:1}
.brand span{background:linear-gradient(90deg,#8b7dff,#22d3ee);-webkit-background-clip:text;background-clip:text;color:transparent}
.tagline{font-size:1.3rem;color:#d7defa;margin-top:12px;max-width:820px;line-height:1.5;position:relative;z-index:1}
.course{font-size:.85rem;letter-spacing:.16em;color:var(--muted);margin-top:16px;font-weight:600;position:relative;z-index:1}
.chips{margin-top:20px;position:relative;z-index:1}
.chip{display:inline-block;border:1px solid var(--line);background:rgba(255,255,255,.07);border-radius:999px;padding:7px 15px;margin:4px 8px 4px 0;font-size:.92rem;font-weight:600;color:#e6eaff}
.ent{display:inline-block;background:rgba(255,255,255,.05);border:1px solid var(--c,#7c6cff);color:var(--c,#7c6cff);border-radius:12px;padding:6px 13px;margin:4px 8px 4px 0;font-size:1rem;font-weight:600}
.ent small{opacity:.7;font-weight:500;margin-left:6px}
.kw{display:inline-block;background:linear-gradient(135deg,rgba(124,108,255,.25),rgba(34,211,238,.18));border:1px solid rgba(139,125,255,.45);color:#fff;border-radius:999px;padding:8px 16px;margin:5px 8px 5px 0;font-size:1.02rem;font-weight:600}

/* cards */
.panel{background:var(--card);border:1px solid var(--line);border-radius:22px;padding:22px 24px;backdrop-filter:blur(6px)}
.panel-title{font-family:'Space Grotesk',sans-serif;font-size:1.35rem;font-weight:700;color:#fff;margin:0 0 12px}
.srcline{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:8px 0 18px}
.pill{display:inline-block;border-radius:999px;background:rgba(52,211,153,.16);color:#6ee7b7;border:1px solid rgba(52,211,153,.4);padding:6px 14px;font-size:.9rem;font-weight:700}
.pill.k{background:rgba(124,108,255,.18);color:#c4bcff;border-color:rgba(124,108,255,.5)}
.srctitle{font-family:'Space Grotesk',sans-serif;font-size:1.5rem;font-weight:700;color:#fff}
.muted{color:var(--muted);font-size:.95rem}
.summary{background:linear-gradient(135deg,rgba(124,108,255,.16),rgba(34,211,238,.08));border:1px solid var(--line);border-left:5px solid var(--a);
border-radius:20px;padding:26px 30px;font-size:1.22rem;line-height:1.85;color:#f4f6ff}
.answer{background:var(--card);border:1px solid var(--line);border-left:5px solid var(--b);border-radius:16px;padding:18px 22px;margin:12px 0;font-size:1.08rem;line-height:1.75}
.answer .sc{color:var(--b);font-weight:700;font-size:.9rem}
.sec{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:18px 22px;margin:12px 0}
.sec h4{margin:0 0 6px;font-size:1.2rem}
.sec p{margin:6px 0 0;color:#d5dcf7;font-size:1.02rem;line-height:1.7}
.badge{display:inline-block;background:rgba(34,211,238,.15);color:#67e8f9;border:1px solid rgba(34,211,238,.4);border-radius:8px;padding:3px 10px;font-size:.85rem;font-weight:700;margin-right:10px;text-decoration:none}
a.badge:hover{background:rgba(34,211,238,.3)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin:6px 0 20px}
.tile{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:16px 18px}
.tv{font-family:'Space Grotesk',sans-serif;font-size:1.85rem;font-weight:700;color:#fff;line-height:1.15}
.tl{font-size:.88rem;color:var(--muted);margin-top:4px;font-weight:600;letter-spacing:.03em}
.bar{display:grid;grid-template-columns:minmax(120px,42%) 1fr 48px;gap:12px;align-items:center;margin:9px 0;font-size:1rem}
.bl{color:#e3e8ff;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bt{height:12px;background:rgba(255,255,255,.08);border-radius:99px;overflow:hidden}
.bf{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--a),var(--b))}
.bv{color:var(--muted);font-size:.95rem;text-align:right}
.gauge{position:relative;height:14px;border-radius:99px;background:linear-gradient(90deg,#fb7185,#fbbf24 50%,#34d399);margin:22px 0 8px}
.gmark{position:absolute;top:-6px;width:6px;height:26px;border-radius:4px;background:#fff;box-shadow:0 0 0 3px rgba(0,0,0,.35)}
.glabels{display:flex;justify-content:space-between;color:var(--muted);font-size:.85rem;font-weight:600}
.topic{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:14px 18px;margin:10px 0}
.topic b{color:#fff}
.step{display:flex;gap:16px;align-items:flex-start;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:14px 18px;margin:10px 0}
.sn{flex:none;width:38px;height:38px;border-radius:12px;background:linear-gradient(135deg,var(--a),var(--b));display:flex;align-items:center;justify-content:center;font-weight:800;color:#fff}
.stt{font-weight:700;font-size:1.08rem;color:#fff}
.concept{margin-left:10px;font-size:.8rem;font-weight:700;color:#67e8f9;border:1px solid rgba(34,211,238,.4);border-radius:8px;padding:2px 9px}
.sd{color:#cfd7f5;font-size:1rem;margin-top:4px;line-height:1.6}
.src-chip{display:inline-flex;align-items:center;gap:8px;border:1px solid var(--line);background:rgba(255,255,255,.06);border-radius:14px;padding:9px 14px;margin:5px 7px 5px 0;font-size:1rem;font-weight:600}
.src-chip i{font-style:normal;font-size:1.2rem}
.hint{color:var(--muted);font-size:.98rem;line-height:1.6;margin-top:8px}

/* widgets */
.stTextInput input,.stTextArea textarea,div[data-baseweb="select"]>div,[data-testid="stFileUploaderDropzone"]{font-size:1.05rem!important;border-radius:14px!important;
background:rgba(255,255,255,.06)!important;border:1px solid var(--line)!important;color:var(--ink)!important}
.stTextInput input:focus,.stTextArea textarea:focus{border-color:var(--a)!important;box-shadow:0 0 0 3px rgba(124,108,255,.28)!important}
.stTextInput input,.stTextArea textarea{padding:.8rem 1rem!important}
[data-testid="stFileUploaderDropzone"]{padding:1.5rem!important;border-style:dashed!important}
.stButton>button,.stDownloadButton>button{width:100%;border-radius:14px;font-size:1.02rem;font-weight:700;padding:.7rem 1.2rem;border:1px solid var(--line);background:rgba(255,255,255,.07);color:#fff}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--a);background:rgba(124,108,255,.18);color:#fff}
.stButton>button[kind="primary"]{background:linear-gradient(90deg,#6d5dfc,#22b8e0)!important;border:0!important;min-height:3.4rem;font-size:1.15rem;
box-shadow:0 10px 30px rgba(109,93,252,.38);color:#fff!important}
.stButton>button[kind="primary"]:hover{filter:brightness(1.1);transform:translateY(-1px)}
div[role="radiogroup"]{gap:10px;flex-wrap:wrap}
div[role="radiogroup"]>label{background:rgba(255,255,255,.06);border:1px solid var(--line);border-radius:14px;padding:.6rem 1.15rem!important;cursor:pointer}
div[role="radiogroup"]>label>div:first-child{display:none}
div[role="radiogroup"]>label p{font-size:1.02rem!important;font-weight:700!important}
div[role="radiogroup"]>label:has(input:checked){background:linear-gradient(90deg,rgba(124,108,255,.45),rgba(34,211,238,.3));border-color:rgba(139,125,255,.8)}
[data-testid="stSidebar"] div[role="radiogroup"]{flex-direction:column;align-items:stretch}
.stTabs [data-baseweb="tab-list"]{gap:6px;border-bottom:1px solid var(--line);flex-wrap:wrap}
.stTabs [data-baseweb="tab"]{height:auto;padding:.75rem 1.1rem;border-radius:12px 12px 0 0;background:transparent}
.stTabs [data-baseweb="tab"] p{font-size:1.05rem!important;font-weight:700!important;color:var(--muted)}
.stTabs [aria-selected="true"] p{color:#fff!important}
.stTabs [data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--a),var(--b))!important;height:3px!important}
[data-testid="stExpander"]{background:var(--card);border:1px solid var(--line)!important;border-radius:16px;margin:8px 0}
[data-testid="stExpander"] summary p{font-size:1.05rem!important;font-weight:600}
[data-testid="stMetric"]{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:14px 16px}
[data-testid="stMetricValue"]{font-size:1.8rem!important;color:#fff}
[data-testid="stStatusWidget"],[data-testid="stStatus"]{border-radius:16px!important}
@media(max-width:800px){.hero{padding:26px 22px}.brand{font-size:2.5rem}.bar{grid-template-columns:minmax(90px,40%) 1fr 40px}}
</style>
""", unsafe_allow_html=True)


def esc(value) -> str:
    """HTML-escape dynamic text (and neutralise '$' so Streamlit does not render it as LaTeX)."""
    return html.escape(str(value), quote=True).replace("$", "&#36;")


def bars(rows, fmt="{}") -> str:
    rows = list(rows)
    top = max((v for _, v in rows), default=1) or 1
    return "".join(f"<div class='bar'><span class='bl' title='{esc(k)}'>{esc(k)}</span>"
                   f"<div class='bt'><div class='bf' style='width:{max(4, v / top * 100):.0f}%'></div></div>"
                   f"<span class='bv'>{fmt.format(v)}</span></div>" for k, v in rows)


ENTITY_STYLE = {"PERSON": ("👤", "#f472b6"), "ORG": ("🏢", "#22d3ee"), "LOCATION": ("📍", "#34d399"),
                "DATE": ("📅", "#fbbf24"), "MONEY": ("💰", "#86efac"), "PERCENT": ("％", "#fb923c"),
                "ACRONYM": ("🔠", "#a78bfa"), "ENTITY": ("◆", "#94a3b8"), "EMAIL": ("✉", "#38bdf8"), "URL": ("🔗", "#38bdf8")}
SOURCE_ICON = {"youtube": "▶", "web": "🌐", "social": "💬", "file": "📄", "text": "✍"}

# --------------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    method = st.selectbox("Summarisation model", ["BART (abstractive)", "TextRank (extractive)", "TF-IDF (extractive)", "Lead-3 baseline"])
    sentence_count = st.slider("Summary length", 3, 10, 5, format="%d sentences")
    keyword_count = st.slider("Number of key terms", 5, 15, 8)
    use_keybert = st.checkbox("Use KeyBERT for keywords (optional)", value=False)
    st.divider()
    st.markdown("### 🔗 Link options")
    transcript_lang = st.text_input("Preferred transcript language", "en", help="Language code for video captions, e.g. en, hi, ta. If missing, the video's own captions are translated when possible.")
    transcribe_audio = st.checkbox("Transcribe video audio (slow)", value=False,
                                   help="For Instagram / TikTok / X / Vimeo videos without subtitles: download the audio and convert speech to text. Needs yt-dlp, faster-whisper and ffmpeg (see requirements-optional.txt).")
    use_reader = st.checkbox("Use reader service for hard pages", value=False,
                             help="Last-resort fallback for JavaScript-only or blocked pages. The link is sent to the third-party service r.jina.ai, so leave it off for private links.")
    st.divider()
    st.markdown("### ⓘ About")
    st.caption("BART (facebook/bart-large-cnn) writes abstractive summaries; its weights are downloaded on first use. "
               "Very long inputs are first reduced with TextRank so BART stays fast. Everything else runs locally.")

# --------------------------------------------------------------------------------------- hero
st.markdown(
    "<div class='hero'><div class='brand'>📚 Note<span>Digest</span></div>"
    "<div class='tagline'>Paste any link — YouTube, X/Twitter, Instagram, Reddit, TikTok, a web article or any document — and get a summary, key insights, "
    "sections, an answerable Q&amp;A index and revision notes, powered by classical and transformer NLP.</div>"
    "<div class='chips'><span class='chip'>TextRank · TF-IDF · BART</span><span class='chip'>RAKE keyphrases</span>"
    "<span class='chip'>Sentiment &amp; entities</span><span class='chip'>Topic modelling</span><span class='chip'>Ask the document</span></div>"
    "<div class='course'>DSA0304 · NATURAL LANGUAGE PROCESSING · TOPIC 9</div></div>", unsafe_allow_html=True)

# --------------------------------------------------------------------------------------- input
left, right = st.columns([1.55, 1], gap="large")
with left:
    st.markdown("<div class='panel-title'>1 · Choose your source</div>", unsafe_allow_html=True)
    source_mode = st.radio("Source type", ["🔗  Link (any website / social post)", "📁  Upload a file", "✍️  Paste text"],
                           horizontal=True, label_visibility="collapsed")
    url = uploaded = pasted = None
    title_in = ""
    if source_mode.startswith("🔗"):
        url = st.text_input("Paste a link", placeholder="https://x.com/…/status/…  ·  https://www.instagram.com/p/…  ·  https://www.youtube.com/watch?v=…  ·  any web page")
        st.markdown("<div class='hint'>YouTube is read from captions. X/Twitter, Reddit and TikTok are read through their public post data; Instagram, Facebook, LinkedIn "
                    "and other sites through their public preview text. Web pages are cleaned of menus and ads. Links to PDF/Word/PowerPoint files also work. "
                    "Private or login-only posts can't be read.</div>", unsafe_allow_html=True)
    elif source_mode.startswith("📁"):
        uploaded = st.file_uploader("Drop a file here", type=UPLOAD_TYPES,
                                    help="PDF, Word, PowerPoint, Excel, CSV, EPUB, HTML, Markdown, subtitles (.srt/.vtt), images (OCR) and more")
    else:
        title_in = st.text_input("Title", "My Lecture Notes")
        pasted = st.text_area("Text", height=230, placeholder="Paste your lecture notes, article or video transcript here…", label_visibility="visible")
with right:
    st.markdown("<div class='panel'><div class='panel-title'>What can I read?</div>"
                "<span class='src-chip'><i>▶</i>YouTube</span><span class='src-chip'><i>💬</i>X · Reddit · Instagram · TikTok</span><span class='src-chip'><i>🌐</i>Any web page</span>"
                "<span class='src-chip'><i>📄</i>PDF</span><span class='src-chip'><i>📝</i>Word</span>"
                "<span class='src-chip'><i>📊</i>PowerPoint</span><span class='src-chip'><i>📈</i>Excel · CSV</span>"
                "<span class='src-chip'><i>📚</i>EPUB</span><span class='src-chip'><i>🎬</i>Subtitles</span>"
                "<span class='src-chip'><i>🖼</i>Images (OCR)</span><span class='src-chip'><i>🎙</i>Audio · video*</span>"
                "<div class='hint'>*Images and audio need the optional packages listed in the README.</div></div>", unsafe_allow_html=True)

st.write("")
process = st.button("✦  Generate NoteDigest", type="primary")


# --------------------------------------------------------------------------------------- pipeline
def run_pipeline(doc) -> dict:
    source = doc.text
    sentences = doc.units if doc.units else split_sentences(source)
    with st.status("Running the NLP pipeline…", expanded=True) as status:
        st.write("🔎 Analysing text: tokens, readability, sentiment, entities, topics, sections…")
        analysis = analyze(source, sentences, doc.times)
        st.write(f"✍️ Summarising with {method}…")
        if method == "BART (abstractive)":
            try:
                bart_input = compress_text(source, 2500)
                summary = bart_summary(bart_input, sentence_count)
                model_used = "BART (facebook/bart-large-cnn)" + (" after TextRank compression" if bart_input is not source else "")
            except Exception as exc:  # BART missing / offline
                st.warning(f"BART could not be loaded ({exc}). Using TextRank as a fallback.")
                summary = textrank_summary(source, sentence_count)
                model_used = "TextRank fallback (BART unavailable)"
        elif method == "TextRank (extractive)":
            summary, model_used = textrank_summary(source, sentence_count), "TextRank"
        elif method == "TF-IDF (extractive)":
            summary, model_used = tfidf_summary(source, sentence_count), "TF-IDF sentence scoring"
        else:
            summary, model_used = lead3_summary(source, sentence_count), "Lead-3 baseline"
        st.write("🏷️ Extracting key terms, study aids and the Q&A index…")
        keywords = extract_keywords(source, keyword_count, use_keybert)
        revision = build_revision_sheet(doc.title, summary, keywords, source)
        cards = generate_flashcards(source, keywords)
        retriever = Retriever(sentences, doc.times)
        status.update(label="Done — your NoteDigest is ready", state="complete", expanded=False)
    return {"doc": doc, "title": doc.title, "source": source, "summary": summary, "keywords": keywords, "revision": revision,
            "cards": cards, "model": model_used, "analysis": analysis, "retriever": retriever,
            "pipeline": build_pipeline(doc, analysis, model_used, len(source))}


if process:
    try:
        if source_mode.startswith("🔗"):
            if not (url or "").strip():
                raise IngestError("Please paste a link first.")
            with st.spinner("Fetching the link…"):
                doc = load_url(url, transcript_lang.replace(",", " ").split(), use_reader=use_reader, transcribe=transcribe_audio)
        elif source_mode.startswith("📁"):
            if uploaded is None:
                raise IngestError("Please upload a file first.")
            with st.spinner("Reading the file…"):
                doc = load_file(uploaded.name, uploaded.getvalue())
        else:
            doc = load_text(pasted or "", title_in)
        if doc.word_count < 25:
            raise IngestError("Please provide at least 25 words so the summariser has enough context.")
        st.session_state["result"] = run_pipeline(doc)
        st.session_state.pop("qa_question", None)
    except IngestError as exc:
        st.error(str(exc))
    except Exception as exc:  # keep the app alive on unexpected errors
        st.error(f"Could not process the source: {exc}")

# --------------------------------------------------------------------------------------- results
result = st.session_state.get("result")
if not result:
    st.markdown("<div class='hint' style='text-align:center;padding:26px 0'>Your summary, insights and study materials will appear here after processing.</div>", unsafe_allow_html=True)
else:
    doc, an = result["doc"], result["analysis"]
    stt = an.stats
    st.divider()
    meta_bits = [f"{k.replace('_', ' ').title()}: {v}" for k, v in doc.meta.items() if k not in {"headings", "video_id"} and isinstance(v, (str, int)) and v]
    origin = f"<a class='badge' href='{esc(doc.origin)}' target='_blank'>open source ↗</a>" if doc.origin.startswith("http") else ""
    st.markdown(f"<div class='srcline'><span class='pill'>✓ Generated</span><span class='pill k'>{SOURCE_ICON.get(doc.source_type, '📄')} {esc(doc.kind)}</span>"
                f"<span class='srctitle'>{esc(doc.title)}</span>{origin}</div>"
                f"<div class='muted'>{esc(' · '.join(meta_bits))}{' · ' if meta_bits else ''}Model: {esc(result['model'])}</div>", unsafe_allow_html=True)
    for warning in doc.warnings:
        st.warning(warning)

    ratio = len(result["summary"].split()) / max(1, stt["words"])
    tiles = [(f"{stt['words']:,}", "WORDS"), (f"{stt['sentences']:,}", "SENTENCES"), (f"{stt['reading_minutes']:g} min", "READING TIME"),
             (f"{stt['flesch_reading_ease']:g}", f"READABILITY · {stt['reading_level'].upper()}"),
             (an.sentiment["label"].split(" /")[0], "TONE"), (f"{ratio:.0%}", "SUMMARY SIZE")]
    st.markdown("<div class='tiles'>" + "".join(f"<div class='tile'><div class='tv'>{esc(v)}</div><div class='tl'>{esc(l)}</div></div>" for v, l in tiles) + "</div>", unsafe_allow_html=True)

    tabs = st.tabs(["📝  Summary", "🧠  Insights", "🏷️  Keywords & Topics", "🧭  Sections", "💬  Ask", "📚  Study aids", "📊  Evaluation", "🔬  NLP Pipeline"])

    with tabs[0]:
        st.markdown("### Generated summary")
        st.markdown(f"<div class='summary'>{esc(result['summary']).replace(chr(10), '<br>')}</div>", unsafe_allow_html=True)
        st.write("")
        st.download_button("⬇ Download summary (.txt)", result["summary"], file_name="notedigest_summary.txt", mime="text/plain")
        if doc.meta.get("headings"):
            with st.expander("Page outline (headings found)"):
                st.markdown("\n".join(f"- {h}" for h in doc.meta["headings"]))
        with st.expander("Show the extracted source text"):
            st.text(result["source"][:20000] + ("\n… (truncated)" if len(result["source"]) > 20000 else ""))

    with tabs[1]:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            sm = an.sentiment
            st.markdown("### Tone & sentiment")
            st.markdown(f"<div class='panel'><div class='tv'>{esc(sm['label'])}</div><div class='muted'>score {sm['score']:+.2f} on a −1 … +1 scale · "
                        f"opinion words found in {sm['coverage']:.0%} of sentences</div>"
                        f"<div class='gauge'><div class='gmark' style='left:calc({(sm['score'] + 1) / 2 * 100:.1f}% - 3px)'></div></div>"
                        f"<div class='glabels'><span>Negative</span><span>Neutral</span><span>Positive</span></div>"
                        f"<div class='hint'>👍 {sm['positive']} positive · 😐 {sm['neutral']} neutral · 👎 {sm['negative']} negative sentences</div></div>", unsafe_allow_html=True)
            if len(sm["timeline"]) > 2:
                st.markdown("##### Sentiment across the document")
                st.line_chart(sm["timeline"], height=200)
            st.markdown("### Readability")
            st.markdown(f"<div class='tiles'><div class='tile'><div class='tv'>{stt['flesch_reading_ease']:g}</div><div class='tl'>FLESCH EASE · {esc(stt['reading_level'].upper())}</div></div>"
                        f"<div class='tile'><div class='tv'>{stt['fk_grade']:g}</div><div class='tl'>GRADE LEVEL</div></div>"
                        f"<div class='tile'><div class='tv'>{stt['avg_sentence_length']:g}</div><div class='tl'>WORDS / SENTENCE</div></div>"
                        f"<div class='tile'><div class='tv'>{stt['guiraud_index']:g}</div><div class='tl'>VOCABULARY RICHNESS</div></div></div>", unsafe_allow_html=True)
        with c2:
            st.markdown("### Named entities")
            if an.entities:
                for label, items in an.entities.items():
                    icon, color = ENTITY_STYLE.get(label, ("◆", "#94a3b8"))
                    chips = "".join(f"<span class='ent' style='--c:{color}'>{esc(t)}{f'<small>×{n}</small>' if n > 1 else ''}</span>" for t, n in items)
                    st.markdown(f"<div style='margin-bottom:10px'><div class='muted' style='font-weight:700;letter-spacing:.06em'>{icon} {label}</div>{chips}</div>", unsafe_allow_html=True)
                st.caption("Rule-based recognition (patterns + capitalisation + small gazetteers). It works best on well-capitalised text; auto-generated captions are mostly lowercase.")
            else:
                st.info("No named entities were detected in this text.")

    with tabs[2]:
        k1, k2 = st.columns(2, gap="large")
        with k1:
            st.markdown("### Key terms (TF-IDF)")
            st.markdown("".join(f"<span class='kw'>{esc(k)}</span>" for k in result["keywords"]) or "No key terms found.", unsafe_allow_html=True)
            st.download_button("⬇ Download keywords (.txt)", "\n".join(result["keywords"]), file_name="notedigest_keywords.txt", mime="text/plain")
            st.markdown("### Keyphrases (RAKE)")
            st.markdown(bars(an.keyphrases[:8], "{:.1f}") or "No keyphrases found.", unsafe_allow_html=True)
        with k2:
            st.markdown("### Most frequent words")
            st.markdown(bars(an.top_terms[:10]), unsafe_allow_html=True)
            st.caption("Inflections are merged with a light stemmer (e.g. model / models), stop words removed.")
            if an.bigrams:
                st.markdown("### Common word pairs")
                st.markdown("".join(f"<span class='chip'>{esc(b)} ×{n}</span>" for b, n in an.bigrams), unsafe_allow_html=True)
        st.markdown("### Latent topics (NMF topic model)")
        if an.topics:
            for i, topic in enumerate(an.topics, 1):
                st.markdown(f"<div class='topic'><b>Topic {i}</b> <span class='muted'>· {topic['share']:.0%} of the text</span><br>" +
                            "".join(f"<span class='chip'>{esc(t)}</span>" for t in topic["terms"]) + "</div>", unsafe_allow_html=True)
        else:
            st.info("Topic modelling needs a longer text (roughly 12+ sentences).")

    with tabs[3]:
        st.markdown("### Sections & chapters")
        if an.sections:
            st.caption("Detected automatically by comparing neighbouring passages (TextTiling): a section starts where the vocabulary shifts the most.")
            vid = youtube_video_id(doc.origin) if doc.source_type == "youtube" else None
            for s in an.sections:
                badge = ""
                if s["time"] is not None:
                    label = fmt_time(s["time"])
                    badge = (f"<a class='badge' target='_blank' href='https://www.youtube.com/watch?v={vid}&t={int(s['time'])}s'>▶ {label}</a>" if vid
                             else f"<span class='badge'>{label}</span>")
                st.markdown(f"<div class='sec'><h4>{badge}{s['index']}. {esc(s['title'])}</h4><p><span class='muted'>{s['sentences']} sentences · key sentence:</span><br>{esc(s['key_sentence'])}</p></div>", unsafe_allow_html=True)
        else:
            st.info("The text is too short to split into sections (needs roughly 6+ sentences).")

    with tabs[4]:
        st.markdown("### Ask the document")
        st.caption("Type a question. NoteDigest finds the passages that best match it using stemmed TF-IDF vectors and cosine similarity (an information-retrieval approach to question answering).")
        question = st.text_input("Your question", key="qa_question", placeholder="e.g. What is " + (result["keywords"][0] if result["keywords"] else "the main idea") + "?")
        if question.strip():
            hits = result["retriever"].ask(question)
            vid = youtube_video_id(doc.origin) if doc.source_type == "youtube" else None
            if not hits:
                st.warning("No passage matched strongly. Try different words from the document.")
            for h in hits:
                when = ""
                if h["time"] is not None:
                    when = (f"<a class='badge' target='_blank' href='https://www.youtube.com/watch?v={vid}&t={int(h['time'])}s'>▶ {fmt_time(h['time'])}</a>" if vid
                            else f"<span class='badge'>{fmt_time(h['time'])}</span>")
                st.markdown(f"<div class='answer'><div class='sc'>{when}match {h['score']:.2f}</div>{esc(h['text'])}</div>", unsafe_allow_html=True)

    with tabs[5]:
        s1, s2 = st.columns(2, gap="large")
        with s1:
            st.markdown("### Revision sheet")
            st.markdown(result["revision"])
            st.download_button("⬇ Download revision sheet (.md)", result["revision"], file_name="notedigest_revision_sheet.md", mime="text/markdown")
        with s2:
            st.markdown("### Quick revision flashcards")
            if result["cards"]:
                for index, card in enumerate(result["cards"], 1):
                    with st.expander(f"Card {index} · {card['question']}"):
                        st.write(card["answer"])
                st.download_button("⬇ Download flashcards (.json)", json.dumps(result["cards"], indent=2), file_name="notedigest_flashcards.json", mime="application/json")
            else:
                st.info("Not enough source sentences matched the extracted key terms to create flashcards.")

    with tabs[6]:
        st.markdown("### ROUGE evaluation")
        st.caption("Compare the generated summary with a teacher-written reference summary.")
        reference = st.text_area("Reference summary", key="reference_summary", height=130)
        if st.button("Calculate ROUGE"):
            if not reference.strip():
                st.warning("Enter a reference summary first.")
            else:
                scores = calculate_rouge(result["summary"], reference)
                cols = st.columns(3)
                for col, (name, score) in zip(cols, scores.items()):
                    col.metric(name.upper(), f"{score:.3f}")
                st.caption("ROUGE measures text overlap; it does not prove factual correctness.")
        st.divider()
        st.markdown("### Human review")
        c1, c2 = st.columns(2)
        correctness = c1.slider("Factual correctness", 1, 5, 4)
        readability = c2.slider("Readability", 1, 5, 4)
        notes = st.text_input("Reviewer comments (optional)")
        if st.button("Save human rating"):
            append_human_rating("reports/human_ratings.csv", result["title"], result["model"], correctness, readability, notes)
            st.success("Rating saved to reports/human_ratings.csv")

    with tabs[7]:
        st.markdown("### How this result was produced")
        st.caption("Each step below was actually run on your input; the numbers are from this document.")
        st.markdown("".join(f"<div class='step'><div class='sn'>{i}</div><div><div class='stt'>{esc(p['name'])}<span class='concept'>{esc(p['concept'])}</span></div>"
                            f"<div class='sd'>{esc(p['detail'])}</div></div></div>" for i, p in enumerate(result["pipeline"], 1)), unsafe_allow_html=True)

    export = {"title": result["title"], "source": {"kind": doc.kind, "origin": doc.origin, "meta": doc.meta}, "model": result["model"],
              "summary": result["summary"], "keywords": result["keywords"], "revision_sheet": result["revision"],
              "flashcards": result["cards"], "analysis": an.to_dict(), "pipeline": result["pipeline"]}
    st.write("")
    st.download_button("⬇ Download complete NoteDigest result (.json)", json.dumps(export, indent=2, default=str),
                       file_name="notedigest_result.json", mime="application/json")
