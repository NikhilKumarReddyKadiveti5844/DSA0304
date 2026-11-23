import io
import json
import sys
import types
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from notedigest import ingest
from notedigest.ingest import IngestError, cues_to_units, extract_article, load_file, load_text, youtube_video_id


def make_zip(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, content in files.items():
            z.writestr(name, content)
    return buf.getvalue()


W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
A = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="urn:p"'


def test_youtube_id_parsing():
    vid = "dQw4w9WgXcQ"
    assert youtube_video_id(f"https://youtu.be/{vid}?t=5") == vid
    assert youtube_video_id(f"https://www.youtube.com/watch?v={vid}&list=abc") == vid
    assert youtube_video_id(f"https://m.youtube.com/shorts/{vid}") == vid
    assert youtube_video_id(f"https://example.com/watch?v={vid}") is None
    assert youtube_video_id("https://www.youtube.com/watch?v=short") is None


def test_docx_and_pptx():
    docx = make_zip({"word/document.xml": f"<w:document {W}><w:body><w:p><w:r><w:t>Intro</w:t></w:r></w:p>"
                     f"<w:p><w:r><w:t>NLP lets computers read text.</w:t></w:r></w:p></w:body></w:document>"})
    doc = load_file("My_Notes.docx", docx)
    assert doc.title == "My Notes" and "NLP lets computers read text." in doc.text
    pptx = make_zip({"ppt/slides/slide1.xml": f"<p:s {A}><a:p><a:r><a:t>TextRank builds a graph</a:t></a:r></a:p></p:s>",
                     "ppt/notesSlides/notesSlide1.xml": f"<p:n {A}><a:p><a:r><a:t>Explain slowly</a:t></a:r></a:p></p:n>"})
    doc = load_file("deck.pptx", pptx)
    assert doc.meta["slides"] == 1 and "Explain slowly." in doc.text


def test_csv_json_ipynb_rtf_text():
    assert "review: Loved it" in load_file("r.csv", b"name,review\nAnn,Loved it\n").text
    assert "long enough string" in load_file("a.json", json.dumps({"k": ["This is a long enough string"]}).encode()).text
    nb = json.dumps({"cells": [{"cell_type": "markdown", "source": ["# Title\n", "Some explanation."]}]}).encode()
    assert "Some explanation." in load_file("n.ipynb", nb).text
    rtf = rb"{\rtf1\ansi{\fonttbl x}\f0 Hello world from rich text.\par Second paragraph.}"
    assert load_file("a.rtf", rtf).text.startswith("Hello world")
    assert load_file("n.txt", "café notes".encode("cp1252")).text == "café notes"


def test_subtitles_become_timed_units():
    srt = b"1\n00:00:01,000 --> 00:00:03,000\n[Music]\nso today we talk about\n\n2\n00:01:10,500 --> 00:01:14,000\nthey learn from data.\n"
    doc = load_file("talk.srt", srt)
    assert doc.units == ["So today we talk about.", "They learn from data."]
    assert doc.times == [1.0, 70.5]


def test_cues_to_units_cleans_and_capitalises():
    cues = [(0, "hello everyone welcome"), (2, "um to the channel [Music] i will"), (4, "explain gradient descent.")]
    units, times = cues_to_units(cues)
    assert units == ["Hello everyone welcome to the channel I will explain gradient descent."]
    assert times == [0.0]


def test_article_extraction_drops_boilerplate():
    paragraphs = "".join(f"<p>Paragraph {i} has enough words to count as real article content, honestly.</p>" for i in range(8))
    page = (f"<html><head><title>Test</title></head><body><nav><a href='/'>Home</a></nav><article><h1>Big News</h1>{paragraphs}</article>"
            "<div class='sidebar'><p>Subscribe to our newsletter for more offers and spam each day.</p></div></body></html>")
    title, text, meta = extract_article(page, "https://example.com/a")
    assert title == "Test" and "Paragraph 3" in text
    assert "newsletter" not in text and "Home" not in text
    assert meta["headings"] == ["Big News"]


def test_unsupported_and_corrupt_files():
    with pytest.raises(IngestError):
        load_file("x.exe", b"abc")
    with pytest.raises(IngestError):
        load_file("x.doc", b"abc")
    with pytest.raises(IngestError):
        load_file("bad.docx", b"not a zip")
    with pytest.raises(IngestError):
        ingest.fetch_url("ftp://example.com/file")


def test_load_text():
    assert load_text("  hello   world ", "T").text == "hello world"


def test_youtube_uses_transcript_library(monkeypatch):
    """Exercise the youtube-transcript-api v1 code path with a fake library (no network)."""
    class Snip:
        def __init__(self, start, text):
            self.start, self.text = start, text

    class Transcript:
        language_code, is_generated, is_translatable = "en", True, False
        def fetch(self):
            return [Snip(0.0, "welcome to the lecture on"), Snip(3.0, "natural language processing today."),
                    Snip(75.0, "next we study tokenisation and stemming in detail")]

    class Listing:
        def find_transcript(self, languages):
            return Transcript()
        def __iter__(self):
            return iter([Transcript()])

    class Api:
        def list(self, video_id):
            return Listing()

    fake = types.ModuleType("youtube_transcript_api")
    fake.YouTubeTranscriptApi = Api
    monkeypatch.setitem(sys.modules, "youtube_transcript_api", fake)
    monkeypatch.setattr(ingest, "_youtube_page", lambda vid: '<meta property="og:title" content="NLP Lecture"><script>"lengthSeconds":"90"</script>')
    doc = ingest.load_youtube("https://youtu.be/dQw4w9WgXcQ")
    assert doc.title == "NLP Lecture" and doc.source_type == "youtube"
    assert doc.times == [0.0, 75.0] and doc.meta["transcript"].startswith("auto-generated")
    assert "natural language processing today." in doc.units[0]


def test_youtube_fallback_to_description(monkeypatch):
    monkeypatch.setitem(sys.modules, "youtube_transcript_api", None)   # force ImportError
    description = " ".join(["This video explains summarisation techniques in depth."] * 6)
    monkeypatch.setattr(ingest, "_youtube_page", lambda vid: f'<meta property="og:title" content="Vid"><meta property="og:description" content="{description}">')
    doc = ingest.load_youtube("https://youtu.be/dQw4w9WgXcQ")
    assert doc.kind.endswith("(description only)") and doc.warnings


# --------------------------------------------------------------------------------------- social / any link
from notedigest import platforms  # noqa: E402


class FakeResp:
    def __init__(self, payload=None, text="", status=200):
        self._payload, self.text, self.status_code = payload, text, status
        self.ok = status < 400

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


def test_detect_platform():
    d = platforms.detect_platform
    assert d("https://x.com/user/status/1") == "twitter"
    assert d("https://mobile.twitter.com/user/status/1") == "twitter"
    assert d("https://www.instagram.com/reel/abc/") == "instagram"
    assert d("https://old.reddit.com/r/a/comments/1/t/") == "reddit"
    assert d("https://vm.tiktok.com/xyz") == "tiktok"
    assert d("https://mastodon.social/@alice/1122334455") == "mastodon"
    assert d("https://notx.com/a") is None and d("https://example.com/") is None


def test_twitter_loader_uses_api(monkeypatch):
    payload = {"tweet": {"text": "Transformers changed NLP because attention lets every token see every other token https://t.co/abc",
                         "author": {"name": "Ada", "screen_name": "ada"}, "created_at": "Mon Nov 23 2026",
                         "media": {"all": [{"type": "photo", "altText": "A diagram of attention"}]}}}
    monkeypatch.setattr(platforms, "_get", lambda url, **kw: FakeResp(payload))
    doc = platforms.load_twitter("https://x.com/ada/status/123456")
    assert doc.source_type == "social" and "attention lets every token" in doc.text
    assert "t.co" not in doc.text and "Image description" in doc.text and "Ada" in doc.title


def test_reddit_loader_includes_top_comments(monkeypatch):
    listing = [{"data": {"children": [{"data": {"title": "Why is BART good?", "selftext": "I read that BART is a denoising autoencoder.",
                                                "subreddit_name_prefixed": "r/ml", "author": "bob", "score": 5}}]}},
               {"data": {"children": [{"kind": "t1", "data": {"body": "It pairs a bidirectional encoder with an autoregressive decoder.", "score": 9}},
                                      {"kind": "t1", "data": {"body": "lol", "score": 99}}]}}]
    monkeypatch.setattr(platforms, "_get", lambda url, **kw: FakeResp(listing))
    doc = platforms.load_reddit("https://www.reddit.com/r/ml/comments/1/why/")
    assert "bidirectional encoder" in doc.text and "lol" not in doc.text and doc.meta["subreddit"] == "r/ml"


def test_meta_loader_reads_instagram_caption():
    page = ('<html><head><meta property="og:title" content="Ann on Instagram">'
            '<meta property="og:description" content="12 likes, 2 comments - ann on May 1, 2025: &quot;Five tips for learning NLP faster this year.&quot;.">'
            '</head></html>')
    doc = platforms.load_meta("https://www.instagram.com/p/x/", "instagram", page)
    assert doc.text.startswith("Five tips for learning NLP") and doc.warnings


def test_meta_loader_rejects_login_wall():
    page = '<meta property="og:description" content="Log in to continue">'
    assert platforms.load_meta("https://www.facebook.com/p/1", "facebook", page) is None


def test_load_url_routes_social_and_gives_clear_error(monkeypatch):
    long_text = " ".join(["Attention mechanisms let models weigh tokens."] * 6)
    monkeypatch.setattr(platforms, "load_twitter", lambda url: platforms._doc(long_text, "T", "twitter", url))
    assert ingest.load_url("x.com/ada/status/99").source_type == "social"      # scheme added automatically
    monkeypatch.setattr(platforms, "_get", lambda *a, **k: FakeResp(status=404))
    monkeypatch.setattr(platforms, "load_ytdlp", lambda *a, **k: None)
    with pytest.raises(IngestError, match="private, deleted"):
        ingest.load_url("https://www.instagram.com/p/private/")


def test_thin_page_uses_metadata_fallback(monkeypatch):
    js_page = ('<html><head><title>App</title><meta property="og:description" content="'
               + " ".join(["This product summarises long documents into short study notes."] * 4)
               + '"></head><body><div id="root"></div></body></html>')
    monkeypatch.setattr(ingest, "fetch_url", lambda url: (js_page.encode(), "text/html", url))
    monkeypatch.setattr(platforms, "load_ytdlp", lambda *a, **k: None)
    doc = ingest.load_url("https://spa.example.com/post")
    assert "study notes" in doc.text and doc.warnings


def test_blocked_site_falls_back_to_metadata(monkeypatch):
    def blocked(url):
        raise IngestError("The site refused automated access (HTTP 403).")
    page = '<meta property="og:description" content="' + " ".join(["A public preview paragraph about language models."] * 4) + '">'
    monkeypatch.setattr(ingest, "fetch_url", blocked)
    monkeypatch.setattr(platforms, "_get", lambda *a, **k: FakeResp(text=page))
    monkeypatch.setattr(platforms, "load_ytdlp", lambda *a, **k: None)
    assert "public preview paragraph" in ingest.load_url("https://news.example.com/a").text
