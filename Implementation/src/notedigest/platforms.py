"""Loaders for social platforms and "hard" web pages (X/Twitter, Reddit, Instagram, TikTok, ...).

Social sites rarely serve readable article HTML: posts are JavaScript-rendered, short, or behind a
login wall. Instead of one generic scraper we use a *chain of strategies*, cheapest first:

1. Platform API       - public, key-less endpoints (X/Twitter via fxtwitter, Reddit ``.json``,
                        TikTok oEmbed) that return the post text directly.
2. Page metadata      - Open Graph / Twitter-card tags and JSON-LD that sites embed for link
                        previews. This is where Instagram, Facebook, LinkedIn, Threads captions live.
3. yt-dlp (optional)  - for video posts: title/description, subtitles and (opt-in) speech-to-text.
4. Reader service     - (opt-in) r.jina.ai renders JavaScript pages and returns clean text.

Every strategy returns a ``SourceDocument`` or ``None``; the first that yields enough text wins.
Nothing here logs in or bypasses authentication - private or login-only posts raise a clear message.
"""
from __future__ import annotations

import html as html_lib
import json
import re
from urllib.parse import quote, urlparse

from .ingest import (IngestError, SourceDocument, USER_AGENT, _document_from_cues, _lines_to_text,
                     _requests, _soup, cues_to_units, fmt_time)
from .preprocessing import clean_text

MIN_WORDS = 25            # below this a result is treated as "too thin" and the next strategy runs
READER_URL = "https://r.jina.ai/"

PLATFORMS = {
    "twitter": ("x.com", "twitter.com", "mobile.twitter.com", "fxtwitter.com", "vxtwitter.com", "nitter.net"),
    "reddit": ("reddit.com", "old.reddit.com", "np.reddit.com", "redd.it"),
    "instagram": ("instagram.com", "instagr.am"),
    "tiktok": ("tiktok.com", "vm.tiktok.com", "vt.tiktok.com"),
    "facebook": ("facebook.com", "fb.com", "fb.watch", "m.facebook.com"),
    "linkedin": ("linkedin.com", "lnkd.in"),
    "threads": ("threads.net", "threads.com"),
    "pinterest": ("pinterest.com", "pin.it"),
    "telegram": ("t.me",),
    "mastodon": (),   # decentralised - detected by URL shape (/@user/123456)
    "vimeo": ("vimeo.com",),
    "twitch": ("twitch.tv",),
    "dailymotion": ("dailymotion.com", "dai.ly"),
    "bilibili": ("bilibili.com", "b23.tv"),
    "soundcloud": ("soundcloud.com",),
    "spotify": ("open.spotify.com",),
}
VIDEO_PLATFORMS = {"instagram", "tiktok", "facebook", "vimeo", "twitch", "dailymotion", "bilibili",
                   "soundcloud", "twitter", "reddit", "threads", "pinterest"}
LABELS = {"twitter": "X / Twitter post", "reddit": "Reddit post", "instagram": "Instagram post",
          "tiktok": "TikTok video", "facebook": "Facebook post", "linkedin": "LinkedIn post",
          "threads": "Threads post", "pinterest": "Pinterest pin", "telegram": "Telegram post",
          "mastodon": "Mastodon post"}


def detect_platform(url: str) -> str | None:
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return None
    host = (parsed.hostname or "").lower().removeprefix("www.")
    for name, hosts in PLATFORMS.items():
        if any(host == h or host.endswith("." + h) for h in hosts):
            return name
    if re.match(r"^/@[\w.-]+/\d{6,}", parsed.path or ""):
        return "mastodon"
    return None


def _get(url: str, **kw):
    kw.setdefault("headers", {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"})
    kw.setdefault("timeout", (8, 20))
    return _requests().get(url, **kw)


def _doc(text, title, platform, origin, meta=None, warnings=None) -> SourceDocument:
    return SourceDocument(text=clean_text(_lines_to_text(text.splitlines())) if "\n" in text else clean_text(text),
                          title=title, source_type="social", kind=LABELS.get(platform, "Web page"),
                          origin=origin, meta={k: v for k, v in (meta or {}).items() if v},
                          warnings=warnings or [])


def _strip_urls(text: str) -> str:
    return re.sub(r"https?://t\.co/\w+|pic\.twitter\.com/\w+", "", text or "").strip()


# --------------------------------------------------------------------------- 1. platform APIs
def load_twitter(url: str) -> SourceDocument | None:
    m = re.search(r"^/(?:(?P<user>[\w]+)/)?status(?:es)?/(?P<id>\d+)", urlparse(url).path)
    if not m:
        return None
    try:
        data = _get(f"https://api.fxtwitter.com/{m.group('user') or 'i'}/status/{m.group('id')}").json()
    except Exception:
        return None
    tweet = data.get("tweet") if isinstance(data, dict) else None
    if not tweet:
        return None
    author = tweet.get("author") or {}
    parts = [_strip_urls(tweet.get("text", ""))]
    quote_ = tweet.get("quote")
    if quote_:
        parts.append(f"Quoted post by {(quote_.get('author') or {}).get('name', 'someone')}: "
                     f"{_strip_urls(quote_.get('text', ''))}")
    media = (tweet.get("media") or {}).get("all") or []
    for item in media:
        if item.get("altText"):
            parts.append(f"Image description: {item['altText']}")
    text = "\n".join(p for p in parts if p)
    if not text.strip():
        return None
    name = author.get("name") or author.get("screen_name") or "Unknown"
    meta = {"author": f"{name} (@{author.get('screen_name', '')})", "published": (tweet.get("created_at") or "")[:16],
            "likes": tweet.get("likes"), "reposts": tweet.get("retweets"), "views": tweet.get("views")}
    warnings = ["Only this single post was read (replies and the rest of a thread are not included)."]
    if any(i.get("type") in {"video", "gif"} for i in media):
        warnings.append("This post contains a video; only its text was analysed.")
    doc = _doc(text, f"{name} on X: {text[:60].strip()}…", "twitter", url, meta, warnings)
    return doc


def load_reddit(url: str) -> SourceDocument | None:
    path = urlparse(url).path
    if "/comments/" not in path:
        return None                                   # subreddit / user pages -> generic scraper
    api = f"https://www.reddit.com{path.rstrip('/')}/.json?raw_json=1&limit=25"
    try:
        r = _get(api)
        if not r.ok:
            return None
        listing = r.json()
        post = listing[0]["data"]["children"][0]["data"]
        comments = [c["data"] for c in listing[1]["data"]["children"] if c.get("kind") == "t1"]
    except Exception:
        return None
    lines = [post.get("title", ""), post.get("selftext", "")]
    top = sorted((c for c in comments if len(c.get("body", "").split()) >= 8 and not c.get("stickied")),
                 key=lambda c: c.get("score", 0), reverse=True)[:8]
    if top:
        lines.append("Top comments:")
        lines += [re.sub(r"\s+", " ", c["body"]).strip() for c in top]
    text = "\n".join(l for l in lines if l and l.strip())
    meta = {"subreddit": post.get("subreddit_name_prefixed"), "author": f"u/{post.get('author', '')}",
            "score": post.get("score"), "comments": post.get("num_comments")}
    return _doc(text, post.get("title") or "Reddit post", "reddit", url, meta)


def load_tiktok_oembed(url: str) -> SourceDocument | None:
    try:
        data = _get(f"https://www.tiktok.com/oembed?url={quote(url, safe='')}").json()
    except Exception:
        return None
    caption = (data.get("title") or "").strip()
    if not caption:
        return None
    return _doc(caption, caption[:70], "tiktok", url, {"author": data.get("author_name")},
                ["Only the video caption was available; enable 'Transcribe video audio' to hear the speech."])


# --------------------------------------------------------------------------- 2. page metadata
_LOGIN_WALL = re.compile(r"\b(log ?in|sign ?in|sign up|create an account|join now)\b", re.I)


def _json_ld_text(soup) -> list[str]:
    out = []
    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            data = json.loads(tag.string or tag.get_text() or "")
        except ValueError:
            continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                for key in ("articleBody", "description", "caption", "text", "headline", "name", "transcript"):
                    val = node.get(key)
                    if isinstance(val, str) and len(val.split()) >= 4:
                        out.append(val)
                stack.extend(v for v in node.values() if isinstance(v, (dict, list)))
            elif isinstance(node, list):
                stack.extend(node)
    return out


def _clean_caption_meta(text: str, platform: str | None) -> str:
    text = html_lib.unescape(text or "").strip()
    if platform == "instagram":          # '1,234 likes, 56 comments - user on May 1, 2025: "caption".'
        m = re.search(r':\s*["“](.*)["”]\.?\s*$', text, re.S)
        if m:
            text = m.group(1)
    return re.sub(r"\s+", " ", text).strip()


def load_meta(url: str, platform: str | None = None, markup: str | None = None) -> SourceDocument | None:
    """Read the link-preview metadata (Open Graph, Twitter cards, JSON-LD) of a page."""
    if markup is None:
        try:
            r = _get(url, allow_redirects=True)
            if r.status_code >= 400:
                return None
            markup = r.text
        except Exception:
            return None
    soup = _soup(markup)

    def tag(*names):
        for n in names:
            t = soup.find("meta", attrs={"property": n}) or soup.find("meta", attrs={"name": n})
            if t and t.get("content"):
                return t["content"].strip()
        return ""

    title = tag("og:title", "twitter:title") or (soup.title.get_text(strip=True) if soup.title else "")
    pieces = [tag("og:description", "twitter:description", "description")] + _json_ld_text(soup)
    seen, kept = set(), []
    for p in pieces:
        p = _clean_caption_meta(p, platform)
        if p and p.lower() not in seen and not (_LOGIN_WALL.search(p) and len(p.split()) < 12):
            seen.add(p.lower())
            kept.append(p)
    text = "\n".join(kept)
    if not text.strip():
        return None
    meta = {"site": tag("og:site_name") or (urlparse(url).hostname or ""), "author": tag("author", "article:author")}
    warnings = []
    if len(text.split()) < MIN_WORDS:
        warnings.append("Only the post caption / preview text was available - the site hides the rest from "
                        "automated readers.")
    return _doc(text, _clean_caption_meta(title, platform)[:120] or "Web page", platform or "web", url, meta, warnings)


# --------------------------------------------------------------------------- 3. yt-dlp (optional)
def load_ytdlp(url: str, transcribe: bool = False, languages=("en",)) -> SourceDocument | None:
    """Video/audio posts: description + subtitles, or (opt-in) speech-to-text of the audio."""
    try:
        import yt_dlp
    except ImportError:
        return None
    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True,
            "socket_timeout": 20, "writesubtitles": True, "writeautomaticsub": True}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception:
        return None
    if not info:
        return None
    title = info.get("title") or "Video"
    desc = clean_text(info.get("description") or "")
    meta = {"author": info.get("uploader") or info.get("channel"), "published": str(info.get("upload_date") or ""),
            "site": info.get("extractor_key")}
    if info.get("duration"):
        meta["duration"] = fmt_time(info["duration"])
    platform = detect_platform(url)

    cues = _ytdlp_subtitle_cues(info, languages)
    if cues:
        meta["transcript"] = "subtitles"
        return _document_from_cues(cues, title, url, "social", LABELS.get(platform, "Video"), meta)
    if transcribe:
        cues = _ytdlp_transcribe(url)
        if cues:
            meta["transcript"] = "speech-to-text (Whisper)"
            return _document_from_cues(cues, title, url, "social", LABELS.get(platform, "Video"), meta)
    text = "\n".join(p for p in (title, desc) if p)
    if len(text.split()) < 8:
        return None
    note = ("No subtitles were found, so only the title and description were analysed."
            + ("" if transcribe else " Turn on 'Transcribe video audio' in the sidebar to analyse the speech."))
    return _doc(text, title, platform or "web", url, meta, [note])


def _ytdlp_subtitle_cues(info: dict, languages):
    pools = (info.get("subtitles") or {}, info.get("automatic_captions") or {})
    for pool in pools:
        for lang in list(languages) + ["en"]:
            for code, formats in pool.items():
                if code == lang or code.startswith(lang + "-"):
                    for fmt in formats:
                        if fmt.get("ext") in {"json3", "vtt", "srv3"} and fmt.get("url"):
                            try:
                                body = _get(fmt["url"]).text
                                cues = _parse_subtitle_body(body, fmt["ext"])
                                if cues:
                                    return cues
                            except Exception:
                                continue
    return None


def _parse_subtitle_body(body: str, ext: str):
    if ext in {"json3"}:
        cues = []
        for ev in json.loads(body).get("events", []):
            text = "".join(s.get("utf8", "") for s in ev.get("segs", []) or [])
            if text.strip():
                cues.append((ev.get("tStartMs", 0) / 1000.0, text))
        return cues
    from .ingest import _subtitle_cues
    return _subtitle_cues(body)


def _ytdlp_transcribe(url: str):
    try:
        import yt_dlp
        from faster_whisper import WhisperModel
    except ImportError:
        return None
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        opts = {"quiet": True, "no_warnings": True, "noplaylist": True, "format": "bestaudio/best",
                "outtmpl": os.path.join(tmp, "audio.%(ext)s"), "socket_timeout": 20,
                "max_filesize": 120 * 1024 * 1024}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([url])
            path = next(os.path.join(tmp, f) for f in os.listdir(tmp))
            segments, _ = WhisperModel("base", compute_type="int8").transcribe(path)
            return [(s.start, s.text) for s in segments]
        except Exception:
            return None


# --------------------------------------------------------------------------- 4. reader service
def load_reader(url: str, platform: str | None = None) -> SourceDocument | None:
    """Third-party renderer for JavaScript-only pages. Only used when the user opts in."""
    try:
        r = _get(READER_URL + url, headers={"User-Agent": USER_AGENT, "Accept": "text/plain"}, timeout=(8, 40))
        if not r.ok:
            return None
        body = r.text
    except Exception:
        return None
    m = re.match(r"\s*Title:\s*(.*)\n", body)
    title = m.group(1).strip() if m else (urlparse(url).hostname or "Web page")
    body = re.sub(r"^(?:Title|URL Source|Published Time|Markdown Content):.*\n?", "", body, flags=re.M)
    body = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", body)                 # images
    body = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", body)             # links -> anchor text
    lines = [re.sub(r"[#*_`>]+", "", l).strip() for l in body.splitlines()]
    lines = [l for l in lines if len(l.split()) >= 5]
    if not lines:
        return None
    return _doc("\n".join(lines), title, platform or "web", url, {"site": urlparse(url).hostname or ""},
                ["Page text was rendered by the r.jina.ai reader service."])


# --------------------------------------------------------------------------- orchestration
def _enough(doc: SourceDocument | None, minimum: int = MIN_WORDS) -> bool:
    return bool(doc) and doc.word_count >= minimum


def load_platform(url: str, platform: str, transcribe: bool = False, languages=("en",),
                  use_reader: bool = False) -> SourceDocument:
    """Run the strategy chain for a recognised social platform."""
    attempts: list = []
    if platform == "twitter":
        attempts.append(lambda: load_twitter(url))
    elif platform == "reddit":
        attempts.append(lambda: load_reddit(url))
    elif platform == "tiktok":
        attempts.append(lambda: load_tiktok_oembed(url))
    if platform in VIDEO_PLATFORMS and (transcribe or platform in {"instagram", "tiktok", "facebook", "vimeo",
                                                                      "twitch", "dailymotion", "bilibili"}):
        attempts.append(lambda: load_ytdlp(url, transcribe, languages))
    attempts.append(lambda: load_meta(url, platform))
    if use_reader:
        attempts.append(lambda: load_reader(url, platform))

    best = None
    for attempt in attempts:
        try:
            doc = attempt()
        except IngestError:
            raise
        except Exception:
            doc = None
        if _enough(doc):
            return doc
        if doc and (best is None or doc.word_count > best.word_count):
            best = doc
    if best and best.word_count >= 8:
        best.warnings.append("This was all the readable text available for the link.")
        return best
    name = LABELS.get(platform, "page").split()[0]
    raise IngestError(
        f"Could not read this {name} link. It may be private, deleted, or only visible after logging in "
        "(NoteDigest never logs in). Try enabling 'Use reader service' in the sidebar, or copy the text and "
        "use the 'Paste text' option.")


def thin_page_fallback(url: str, doc: SourceDocument, markup: str, use_reader: bool = False,
                       transcribe: bool = False, languages=("en",)) -> SourceDocument:
    """Called by ``load_url`` when a normal article scrape found almost no text
    (JavaScript-rendered or login-walled pages)."""
    platform = detect_platform(url)
    for attempt in (lambda: load_meta(url, platform, markup or None),
                    lambda: load_ytdlp(url, transcribe, languages),
                    (lambda: load_reader(url, platform)) if use_reader else (lambda: None)):
        try:
            alt = attempt()
        except Exception:
            alt = None
        if _enough(alt) and alt.word_count > doc.word_count:
            alt.warnings.insert(0, "The page itself had little text, so its preview / alternative source was used.")
            return alt
    return doc
