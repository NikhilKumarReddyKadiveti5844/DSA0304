"""Multi-source ingestion: YouTube links, web pages and many file types -> clean text.

Every loader returns a ``SourceDocument`` so the rest of the NLP pipeline does not care where
the text came from. Heavy / optional libraries (youtube-transcript-api, pytesseract,
faster-whisper) are imported lazily, and every failure is turned into an ``IngestError`` with a
message that can be shown directly to the user.

NLP ideas used here
-------------------
* Boilerplate removal for web pages (a Readability-style paragraph-scoring heuristic).
* Transcript normalisation: auto-generated captions have no punctuation or sentence boundaries,
  so cues are re-segmented into pseudo-sentences (with timestamps) before any NLP is applied.
"""
from __future__ import annotations

import csv
import html as html_lib
import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from urllib.parse import parse_qs, urlparse
from xml.etree import ElementTree as ET

from .preprocessing import clean_text, extract_pdf_text

MAX_DOWNLOAD_BYTES = 25 * 1024 * 1024
USER_AGENT = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/124.0 Safari/537.36 NoteDigest/2.0")

UPLOAD_TYPES = ["pdf", "docx", "pptx", "xlsx", "csv", "tsv", "txt", "md", "rtf", "html", "htm",
                "epub", "json", "ipynb", "srt", "vtt", "png", "jpg", "jpeg",
                "mp3", "wav", "m4a", "mp4"]


class IngestError(Exception):
    """A user-presentable problem while reading a source."""


@dataclass
class SourceDocument:
    text: str
    title: str = "Untitled"
    source_type: str = "text"          # text | file | web | youtube | social
    kind: str = "Plain text"           # human-readable label, e.g. "PDF document"
    origin: str = ""                   # URL or file name
    meta: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    units: list | None = None          # pre-segmented sentences (transcripts)
    times: list | None = None          # start time (seconds) of every unit

    @property
    def word_count(self) -> int:
        return len(self.text.split())


# --------------------------------------------------------------------------- helpers
def fmt_time(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _decode(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")


def _lines_to_text(lines) -> str:
    """Join structural lines (slides, paragraphs, cells) and make sure each ends with punctuation,
    so the sentence splitter treats bullets and headings as separate units."""
    out = []
    for line in lines:
        line = re.sub(r"\s+", " ", str(line)).strip()
        if not line:
            continue
        if line[-1] not in ".!?:;\"')]":
            line += "."
        out.append(line)
    return "\n".join(out)


def _pretty_title(name: str) -> str:
    stem = PurePosixPath(name.replace("\\", "/")).stem
    return re.sub(r"[_\-]+", " ", stem).strip().title() or "Untitled"


_WEB_NOISE = re.compile(r"\[(?:\d+|edit|citation needed|note \d+|[a-z])\]", re.I)


# --------------------------------------------------------------------------- transcripts
_FILLER = re.compile(r"\b(?:um+|uh+|erm|hmm+)\b[,.]?", re.I)


def clean_caption(text: str) -> str:
    text = html_lib.unescape(html_lib.unescape(text or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[[^\]]*\]|\([^)]*(?:music|applause|laughter)[^)]*\)", " ", text, flags=re.I)
    text = text.replace("♪", " ").replace("\u200b", "")
    text = re.sub(r"^\s*[->]+\s*|\s>>\s", " ", text)
    text = _FILLER.sub(" ", text)
    text = re.sub(r"\bi\b", "I", text)
    return re.sub(r"\s+", " ", text).strip()


def cues_to_units(cues, target_words: int = 22) -> tuple[list, list]:
    """Re-segment timed caption cues into sentence-like units.

    Captions are short fragments (often without punctuation). We merge consecutive cues until a
    natural sentence end or ``target_words`` is reached, capitalise, and add terminal punctuation.
    Returns (units, start_times).
    """
    units, times = [], []
    buf: list[str] = []
    start = None
    prev = None
    last_t = None

    def flush():
        nonlocal buf, start
        if buf:
            sentence = " ".join(buf).strip()
            sentence = sentence[0].upper() + sentence[1:]
            if sentence[-1] not in ".!?":
                sentence += "."
            units.append(sentence)
            times.append(float(start or 0.0))
        buf, start = [], None

    for t, raw in cues:
        txt = clean_caption(raw)
        if not txt or txt == prev:
            continue
        prev = txt
        if buf and last_t is not None and t - last_t > 8:      # long pause -> new unit
            flush()
        last_t = t
        if start is None:
            start = t
        buf.extend(txt.split())
        if (txt[-1] in ".?!" and len(buf) >= 8) or len(buf) >= target_words:
            flush()
    flush()
    return units, times


def _document_from_cues(cues, title, origin, source_type, kind, meta=None, warnings=None):
    units, times = cues_to_units(cues)
    if not units:
        raise IngestError("The transcript was empty after cleaning.")
    doc = SourceDocument(text=" ".join(units), title=title, source_type=source_type, kind=kind,
                         origin=origin, meta=meta or {}, warnings=warnings or [],
                         units=units, times=times)
    if times:
        doc.meta["duration"] = fmt_time(times[-1])
    return doc


# --------------------------------------------------------------------------- YouTube
_YT_ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


def youtube_video_id(url: str) -> str | None:
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return None
    host = (parsed.hostname or "").lower().removeprefix("www.").removeprefix("m.")
    if host == "youtu.be":
        cand = parsed.path.strip("/").split("/")[0]
    elif host in {"youtube.com", "music.youtube.com", "youtube-nocookie.com"}:
        if parsed.path == "/watch":
            cand = parse_qs(parsed.query).get("v", [""])[0]
        else:
            m = re.match(r"^/(?:shorts|embed|live|v)/([^/?#]+)", parsed.path)
            cand = m.group(1) if m else ""
    else:
        return None
    return cand if _YT_ID.match(cand or "") else None


def _requests():
    try:
        import requests
        return requests
    except ImportError as exc:  # pragma: no cover
        raise IngestError("The 'requests' package is needed for links. Run: pip install requests") from exc


def _youtube_page(video_id: str) -> str:
    try:
        r = _requests().get(f"https://www.youtube.com/watch?v={video_id}&hl=en",
                            headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
                            cookies={"CONSENT": "YES+1"}, timeout=15)
        return r.text if r.ok else ""
    except Exception:
        return ""


def _page_info(page: str) -> dict:
    info: dict = {}
    if not page:
        return info
    def meta(prop):
        m = re.search(r'<meta[^>]+(?:property|name)="%s"[^>]+content="([^"]*)"' % re.escape(prop), page)
        return html_lib.unescape(m.group(1)).strip() if m else ""
    info["title"] = meta("og:title") or meta("title")
    info["description"] = meta("og:description") or meta("description")
    m = re.search(r'"author":"([^"]+)"', page)
    if m:
        info["channel"] = html_lib.unescape(m.group(1))
    m = re.search(r'"lengthSeconds":"(\d+)"', page)
    if m:
        info["length"] = int(m.group(1))
    return info


def _youtube_cues_via_library(video_id: str, languages):
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        return None
    api = YouTubeTranscriptApi()
    try:
        listing = api.list(video_id)
        note = ""
        try:
            transcript = listing.find_transcript(list(languages))
        except Exception:
            transcript = next(iter(listing))
            if getattr(transcript, "is_translatable", False) and languages:
                try:
                    transcript = transcript.translate(languages[0])
                    note = f"Transcript was machine-translated to '{languages[0]}'."
                except Exception:
                    note = f"Transcript is in '{transcript.language_code}', not '{languages[0]}'."
        fetched = transcript.fetch()
        cues = [(s.start, s.text) for s in fetched]
        kind = "auto-generated" if getattr(transcript, "is_generated", False) else "manual"
        return cues, f"{kind} captions ({transcript.language_code})", note
    except Exception as exc:
        name = type(exc).__name__
        if name in {"TranscriptsDisabled"}:
            raise IngestError("This video has captions turned off, so there is no transcript to analyse.") from exc
        if name in {"VideoUnavailable", "VideoUnplayable", "InvalidVideoId"}:
            raise IngestError("This video is unavailable, private or the link is invalid.") from exc
        if name in {"IpBlocked", "RequestBlocked"}:
            raise IngestError("YouTube is blocking transcript requests from this network "
                              "(common on VPNs / cloud servers). Try from your home network, "
                              "or paste the transcript text instead.") from exc
        if name in {"NoTranscriptFound"}:
            raise IngestError("No transcript is available for this video.") from exc
        return None  # unknown problem -> let the caller try the page-scrape fallback


def _youtube_cues_via_page(page: str, languages):
    """Fallback: read the caption-track URL embedded in the watch page."""
    m = re.search(r'"captionTracks":(\[.*?\])', page)
    if not m:
        return None
    try:
        tracks = json.loads(m.group(1))
        def rank(t):
            code = t.get("languageCode", "")
            return (0 if any(code.startswith(l) for l in languages) else 1, t.get("kind") == "asr")
        track = sorted(tracks, key=rank)[0]
        url = track["baseUrl"].replace("\\u0026", "&") + "&fmt=json3"
        data = _requests().get(url, headers={"User-Agent": USER_AGENT}, timeout=15).json()
        cues = []
        for ev in data.get("events", []):
            text = "".join(seg.get("utf8", "") for seg in ev.get("segs", []) or [])
            if text.strip():
                cues.append((ev.get("tStartMs", 0) / 1000.0, text))
        return (cues, f"captions ({track.get('languageCode', '?')})", "") if cues else None
    except Exception:
        return None


def load_youtube(url: str, languages=("en",)) -> SourceDocument:
    video_id = youtube_video_id(url)
    if not video_id:
        raise IngestError("That does not look like a valid YouTube video link.")
    languages = [l.strip() for l in languages if l and l.strip()] or ["en"]
    page = _youtube_page(video_id)
    info = _page_info(page)
    title = info.get("title") or f"YouTube video {video_id}"
    meta = {k: v for k, v in {"channel": info.get("channel"), "video_id": video_id}.items() if v}
    if info.get("length"):
        meta["duration"] = fmt_time(info["length"])

    found = _youtube_cues_via_library(video_id, languages) or _youtube_cues_via_page(page, languages)
    warnings: list = []
    if found:
        cues, how, note = found
        meta["transcript"] = how
        if note:
            warnings.append(note)
        doc = _document_from_cues(cues, title, url, "youtube", "YouTube video", meta, warnings)
        doc.meta.setdefault("duration", meta.get("duration", ""))
        return doc

    description = clean_text(info.get("description", ""))
    if len(description.split()) >= 25:
        warnings.append("No transcript could be fetched, so only the video description was analysed. "
                        "Install 'youtube-transcript-api' (pip install youtube-transcript-api) for full transcripts.")
        return SourceDocument(text=description, title=title, source_type="youtube", kind="YouTube video (description only)",
                              origin=url, meta=meta, warnings=warnings)
    raise IngestError("Could not get a transcript for this video. Install the helper with "
                      "'pip install youtube-transcript-api', check your internet connection, "
                      "or paste the transcript text instead.")


# --------------------------------------------------------------------------- web pages
def fetch_url(url: str) -> tuple[bytes, str, str]:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise IngestError("Please enter a full link starting with http:// or https://")
    requests = _requests()
    try:
        r = requests.get(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
                         timeout=(8, 25), stream=True, allow_redirects=True)
    except requests.exceptions.SSLError as exc:
        raise IngestError("Secure connection to that site failed (SSL error).") from exc
    except requests.exceptions.RequestException as exc:
        raise IngestError(f"Could not reach that link: {exc.__class__.__name__}. Check the URL and your connection.") from exc
    if r.status_code in (401, 403, 429):
        raise IngestError(f"The site refused automated access (HTTP {r.status_code}). Try saving the page as PDF/HTML and uploading it.")
    if r.status_code >= 400:
        raise IngestError(f"The site returned HTTP {r.status_code}.")
    chunks, size = [], 0
    for chunk in r.iter_content(65536):
        size += len(chunk)
        if size > MAX_DOWNLOAD_BYTES:
            raise IngestError("That file is larger than 25 MB.")
        chunks.append(chunk)
    data = b"".join(chunks)
    return data, r.headers.get("content-type", "").lower(), r.url


def _soup(markup: str):
    try:
        from bs4 import BeautifulSoup
    except ImportError as exc:  # pragma: no cover
        raise IngestError("Reading web pages needs BeautifulSoup. Run: pip install beautifulsoup4") from exc
    return BeautifulSoup(markup, "html.parser")


_BOILER = re.compile(r"comment|cookie|newsletter|advert|promo|popup|modal|sidebar|related|share|social|breadcrumb|footer|menu|subscribe", re.I)


def _link_density(el) -> float:
    total = len(el.get_text(" ", strip=True)) or 1
    return sum(len(a.get_text(" ", strip=True)) for a in el.find_all("a")) / total


def extract_article(markup: str, url: str = "") -> tuple[str, str, dict]:
    """Return (title, main_text, meta) from HTML using paragraph-score boilerplate removal."""
    soup = _soup(markup)

    def meta_tag(*names):
        for n in names:
            tag = soup.find("meta", attrs={"property": n}) or soup.find("meta", attrs={"name": n})
            if tag and tag.get("content"):
                return tag["content"].strip()
        return ""

    title = meta_tag("og:title", "twitter:title") or (soup.title.get_text(strip=True) if soup.title else "")
    if not title and soup.h1:
        title = soup.h1.get_text(" ", strip=True)
    meta = {"site": meta_tag("og:site_name") or (urlparse(url).hostname or ""),
            "author": meta_tag("author", "article:author"),
            "published": meta_tag("article:published_time", "date", "pubdate")[:10]}
    if soup.html and soup.html.get("lang"):
        meta["language"] = soup.html["lang"]
    meta = {k: v for k, v in meta.items() if v}

    for tag in soup(["script", "style", "noscript", "svg", "iframe", "form", "nav", "footer",
                     "header", "aside", "button", "template", "figure"]):
        tag.decompose()
    for tag in soup.find_all(True):
        if tag.attrs is None or tag.name in {"html", "body", "article", "main"}:
            continue
        label = " ".join(tag.get("class", []) + [tag.get("id", "")])
        if label.strip() and _BOILER.search(label) and len(tag.get_text(" ", strip=True)) < 1500:
            tag.decompose()

    container = None
    for cand in soup.find_all(["article", "main"]):
        if sum(len(p.get_text(" ", strip=True)) for p in cand.find_all("p")) > 400:
            container = cand
            break
    if container is None:                                   # Readability-style paragraph scoring
        scores: dict = {}
        for p in soup.find_all("p"):
            text = p.get_text(" ", strip=True)
            if len(text) < 40:
                continue
            value = 1 + text.count(",") + min(len(text) / 100, 3)
            for level, parent in enumerate((p.parent, p.parent.parent if p.parent else None)):
                if parent is not None and parent.name:
                    scores[id(parent)] = (parent, scores.get(id(parent), (parent, 0))[1] + value / (level + 1))
        if scores:
            container = max(scores.values(), key=lambda pair: pair[1] * (1 - _link_density(pair[0])))[0]
    container = container or soup.body or soup

    headings, lines, seen = [], [], set()
    for el in container.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        text = _WEB_NOISE.sub("", el.get_text(" ", strip=True))
        text = re.sub(r"\s+", " ", text).strip()
        if not text or text in seen:
            continue
        if el.name in {"h1", "h2", "h3", "h4"}:
            headings.append(text)
            continue
        if el.name == "li" and el.find("p"):
            continue
        if len(text.split()) < 5 or _link_density(el) > 0.6:
            continue
        seen.add(text)
        lines.append(text)
    if headings:
        meta["headings"] = headings[:25]
    return title, _lines_to_text(lines), meta


def load_url(url: str, languages=("en",), use_reader: bool = False, transcribe: bool = False) -> SourceDocument:
    """Turn ANY link into a SourceDocument.

    Routing: YouTube -> social platforms (X/Twitter, Reddit, Instagram, TikTok, ...) -> files
    (PDF, DOCX, ...) -> ordinary web pages. If a page is blocked or has almost no text (JavaScript
    rendered / login wall) the fallbacks in ``platforms.py`` are tried before giving up.

    ``use_reader``: allow the third-party r.jina.ai renderer as a last resort (the URL is sent to it).
    ``transcribe``: for video links without subtitles, download the audio and run speech-to-text.
    """
    from . import platforms          # imported here: platforms imports this module

    url = url.strip()
    if url and "://" not in url and " " not in url and "." in url:
        url = "https://" + url                       # tolerate 'x.com/user/status/123'
    if youtube_video_id(url):
        return load_youtube(url, languages)
    platform = platforms.detect_platform(url)
    if platform:
        return platforms.load_platform(url, platform, transcribe, languages, use_reader)

    try:
        data, ctype, final_url = fetch_url(url)
    except IngestError as exc:
        if url.startswith(("http://", "https://")):
            empty = SourceDocument(text="", title=urlparse(url).hostname or "Web page", source_type="web",
                                   kind="Web article", origin=url)
            alt = platforms.thin_page_fallback(url, empty, "", use_reader, transcribe, languages)
            if alt.word_count >= 8:
                return alt
        raise exc
    name = PurePosixPath(urlparse(final_url).path).name
    ext = PurePosixPath(name).suffix.lower().lstrip(".")
    looks_html = "html" in ctype or ext in {"", "html", "htm", "php", "asp", "aspx", "jsp"} or data[:200].lstrip().lower().startswith((b"<!doctype html", b"<html"))
    if not looks_html or data[:5] == b"%PDF-":
        doc = load_file(name or "download", data)
        doc.source_type, doc.origin = "web", final_url
        return doc
    markup = _decode(data)
    title, text, meta = extract_article(markup, final_url)
    doc = SourceDocument(text=text, title=title or (urlparse(final_url).hostname or "Web page"),
                         source_type="web", kind="Web article", origin=final_url, meta=meta)
    if len(text.split()) < 40:
        doc = platforms.thin_page_fallback(final_url, doc, markup, use_reader, transcribe, languages)
        if doc.source_type == "web" and len(doc.text.split()) < 40:
            doc.warnings.append("Very little article text was found. The page may be JavaScript-rendered, "
                                "behind a paywall/login, or a non-article page. Try 'Use reader service' "
                                "in the sidebar.")
    return doc


# --------------------------------------------------------------------------- file formats
def _html_to_text(markup: str) -> str:
    return extract_article(markup)[1]


def _pdf(data: bytes) -> str:
    return extract_pdf_text(io.BytesIO(data))


def _xml_paragraphs(xml_bytes: bytes, p_tag: str, t_tag: str) -> list[str]:
    root = ET.fromstring(xml_bytes)
    return ["".join(t.text or "" for t in p.iter(t_tag)) for p in root.iter(p_tag)]


def _docx(data: bytes) -> str:
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        lines = _xml_paragraphs(z.read("word/document.xml"), ns + "p", ns + "t")
    return _lines_to_text(lines)


def _natural_key(name: str):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name)]


def _pptx(data: bytes) -> tuple[str, dict]:
    ns = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    lines, slides, notes = [], 0, 0
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = sorted(z.namelist(), key=_natural_key)
        for n in names:
            if re.match(r"ppt/slides/slide\d+\.xml$", n):
                slides += 1
                lines += _xml_paragraphs(z.read(n), ns + "p", ns + "t")
        for n in names:
            if re.match(r"ppt/notesSlides/notesSlide\d+\.xml$", n):
                chunk = [l for l in _xml_paragraphs(z.read(n), ns + "p", ns + "t") if not l.strip().isdigit()]
                notes += bool(chunk)
                lines += chunk
    return _lines_to_text(lines), {"slides": slides, "slides with speaker notes": notes}


def _xlsx(data: bytes) -> str:
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    lines = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(ns + "si"):
                shared.append("".join(t.text or "" for t in si.iter(ns + "t")))
        for n in sorted((n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n)), key=_natural_key):
            for row in ET.fromstring(z.read(n)).iter(ns + "row"):
                cells = []
                for c in row.iter(ns + "c"):
                    v = c.find(ns + "v")
                    if c.get("t") == "s" and v is not None and v.text and v.text.isdigit():
                        cells.append(shared[int(v.text)] if int(v.text) < len(shared) else "")
                    elif c.get("t") == "inlineStr":
                        cells.append("".join(t.text or "" for t in c.iter(ns + "t")))
                    elif v is not None and v.text:
                        cells.append(v.text)
                if any(cells):
                    lines.append(", ".join(x for x in cells if x))
    return _lines_to_text(lines[:5000])


def _delimited(text: str, delimiter: str) -> str:
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    if not rows:
        return ""
    header, body = rows[0], rows[1:3001]
    lines = []
    for row in body:
        pairs = [f"{h.strip()}: {v.strip()}" for h, v in zip(header, row) if v.strip()]
        if pairs:
            lines.append("; ".join(pairs))
    return _lines_to_text(lines or [", ".join(header)])


def _rtf(text: str) -> str:
    """Very small RTF reader: drops font/colour/style tables and control words, keeps the text."""
    out, depth, skip_depth, i = [], 0, None, 0
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
            if skip_depth is None and re.match(r"\\\*|\\(?:fonttbl|colortbl|stylesheet|info|pict|header|footer)", text[i + 1:i + 14]):
                skip_depth = depth
        elif ch == "}":
            if skip_depth is not None and depth == skip_depth:
                skip_depth = None
            depth -= 1
        elif ch == "\\":
            m = re.match(r"\\([a-zA-Z]+)-?\d* ?|\\'([0-9a-fA-F]{2})|\\(.)", text[i:])
            if m:
                i += m.end() - 1
                if skip_depth is None:
                    if m.group(1) in {"par", "pard", "line"}:
                        out.append("\n")
                    elif m.group(2):
                        out.append(bytes.fromhex(m.group(2)).decode("cp1252", "replace"))
                    elif m.group(3) and m.group(3) in "\\{}":
                        out.append(m.group(3))
        elif skip_depth is None and ch not in "\r\n":
            out.append(ch)
        i += 1
    return "".join(out)


def _epub(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        order = []
        try:
            container = ET.fromstring(z.read("META-INF/container.xml"))
            opf_path = next(e.get("full-path") for e in container.iter() if e.tag.endswith("rootfile"))
            opf = ET.fromstring(z.read(opf_path))
            base = PurePosixPath(opf_path).parent
            manifest = {e.get("id"): e.get("href") for e in opf.iter() if e.tag.endswith("}item")}
            order = [str(base / manifest[e.get("idref")]) for e in opf.iter() if e.tag.endswith("itemref") and e.get("idref") in manifest]
        except Exception:
            pass
        order = [n for n in order if n in names] or sorted(n for n in names if n.lower().endswith((".xhtml", ".html", ".htm")))
        parts = [_html_to_text(_decode(z.read(n))) for n in order]
    return "\n".join(p for p in parts if p)


def _json_text(text: str) -> str:
    strings: list[str] = []
    def walk(node):
        if isinstance(node, str):
            if len(node.split()) >= 3:
                strings.append(node)
        elif isinstance(node, dict):
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(json.loads(text))
    return _lines_to_text(strings)


def _ipynb(text: str) -> str:
    nb = json.loads(text)
    parts = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "markdown":
            src = cell.get("source", "")
            parts.append("".join(src) if isinstance(src, list) else src)
    return re.sub(r"[#*`>]+", "", "\n".join(parts))


_TS = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{3})\s*-->")


def _subtitle_cues(text: str):
    cues, current_time, buf = [], None, []
    def push():
        if current_time is not None and buf:
            cues.append((current_time, " ".join(buf)))
    for line in text.splitlines():
        m = _TS.search(line)
        if m:
            push()
            h, mi, s, ms = (int(x or 0) for x in m.groups())
            current_time, buf = h * 3600 + mi * 60 + s + ms / 1000, []
        elif line.strip() and not line.strip().isdigit() and not line.startswith(("WEBVTT", "NOTE", "Kind:", "Language:")):
            buf.append(line.strip())
    push()
    return cues


def _ocr(data: bytes) -> str:
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise IngestError("Reading text from images needs OCR: pip install pytesseract pillow, "
                          "and install the Tesseract program on your computer.") from exc
    try:
        return pytesseract.image_to_string(Image.open(io.BytesIO(data)))
    except Exception as exc:
        raise IngestError(f"OCR failed: {exc}") from exc


def _transcribe_media(name: str, data: bytes):
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise IngestError("Audio/video files need speech recognition: pip install faster-whisper "
                          "(also needs ffmpeg). Or upload the subtitle (.srt/.vtt) or paste the transcript.") from exc
    import os
    import tempfile
    suffix = "." + name.rsplit(".", 1)[-1] if "." in name else ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
        fh.write(data)
        path = fh.name
    try:
        segments, _info = WhisperModel("base", compute_type="int8").transcribe(path)
        return [(s.start, s.text) for s in segments]
    finally:
        os.unlink(path)


_KINDS = {"pdf": "PDF document", "docx": "Word document", "pptx": "PowerPoint slides", "xlsx": "Excel spreadsheet",
          "csv": "CSV table", "tsv": "TSV table", "txt": "Text file", "md": "Markdown file", "rtf": "Rich-text file",
          "html": "HTML page", "htm": "HTML page", "epub": "E-book", "json": "JSON file", "ipynb": "Jupyter notebook",
          "srt": "Subtitle file", "vtt": "Subtitle file", "png": "Image (OCR)", "jpg": "Image (OCR)", "jpeg": "Image (OCR)",
          "mp3": "Audio (speech-to-text)", "wav": "Audio (speech-to-text)", "m4a": "Audio (speech-to-text)", "mp4": "Video (speech-to-text)"}


def load_file(name: str, data: bytes) -> SourceDocument:
    """Read an uploaded/downloaded file and return a SourceDocument."""
    ext = PurePosixPath(name.replace("\\", "/")).suffix.lower().lstrip(".")
    if data[:5] == b"%PDF-":
        ext = "pdf"
    if ext in {"doc", "ppt", "xls"}:
        raise IngestError(f"Old binary .{ext} files are not supported. Please save it as .{ext}x (or PDF) and upload again.")
    if ext not in _KINDS and ext not in {"text", "markdown", "log", "rst", "xml"}:
        raise IngestError(f"'.{ext or '?'}' files are not supported. Supported: " + ", ".join(UPLOAD_TYPES))
    meta: dict = {}
    units = times = None
    try:
        if ext == "pdf":
            text = _pdf(data)
        elif ext == "docx":
            text = _docx(data)
        elif ext == "pptx":
            text, meta = _pptx(data)
        elif ext == "xlsx":
            text = _xlsx(data)
        elif ext in {"csv", "tsv"}:
            text = _delimited(_decode(data), "\t" if ext == "tsv" else ",")
        elif ext in {"html", "htm", "xml"}:
            title_, text, meta = extract_article(_decode(data))
            meta = {k: v for k, v in meta.items() if k == "headings"}
        elif ext == "epub":
            text = _epub(data)
        elif ext == "rtf":
            text = _rtf(_decode(data))
        elif ext == "json":
            text = _json_text(_decode(data))
        elif ext == "ipynb":
            text = _ipynb(_decode(data))
        elif ext in {"srt", "vtt"}:
            doc = _document_from_cues(_subtitle_cues(_decode(data)), _pretty_title(name), name, "file", _KINDS[ext])
            return doc
        elif ext in {"png", "jpg", "jpeg"}:
            text = _ocr(data)
        elif ext in {"mp3", "wav", "m4a", "mp4"}:
            return _document_from_cues(_transcribe_media(name, data), _pretty_title(name), name, "file", _KINDS[ext])
        else:
            text = _decode(data)
    except IngestError:
        raise
    except (zipfile.BadZipFile, ET.ParseError, KeyError, json.JSONDecodeError, ValueError) as exc:
        raise IngestError(f"Could not read this {ext.upper()} file ({exc.__class__.__name__}). Is it corrupted?") from exc
    text = clean_text(text)
    if not text:
        raise IngestError("No readable text was found in this file.")
    return SourceDocument(text=text, title=_pretty_title(name), source_type="file", kind=_KINDS.get(ext, "Text file"),
                          origin=name, meta=meta, units=units, times=times)


def load_text(text: str, title: str = "Pasted text") -> SourceDocument:
    return SourceDocument(text=clean_text(text), title=title or "Pasted text", source_type="text", kind="Pasted text")
