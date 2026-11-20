"""Tests for the text pipeline. Run with: python -m pytest"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.text import SentenceChunker, ThinkFilter, clean_for_speech  # noqa: E402


def stream(filter_or_chunker, pieces):
    out = []
    for p in pieces:
        r = filter_or_chunker.feed(p)
        out.extend(r if isinstance(r, list) else [r])
    r = filter_or_chunker.flush()
    out.extend(r if isinstance(r, list) else [r])
    return out


# ---------- ThinkFilter ----------

def test_think_block_removed():
    assert "".join(stream(ThinkFilter(), ["<think>secret</think>Hello there."])) == "Hello there."


def test_think_tags_split_across_chunks():
    pieces = ["<th", "ink>reason", "ing stuff</th", "ink>", "Hi", " Angelo."]
    assert "".join(stream(ThinkFilter(), pieces)) == "Hi Angelo."


def test_no_think_passthrough():
    assert "".join(stream(ThinkFilter(), ["Just ", "normal ", "text."])) == "Just normal text."


def test_less_than_sign_not_eaten():
    assert "".join(stream(ThinkFilter(), ["3 < 5 and ", "that's true."])) == "3 < 5 and that's true."


def test_unclosed_think_dropped():
    assert "".join(stream(ThinkFilter(), ["Hey. <think>never closes"])) == "Hey. "


# ---------- SentenceChunker ----------

def test_sentences_come_out_as_they_finish():
    c = SentenceChunker()
    assert c.feed("Hello there") == []
    assert c.feed(". How are") == ["Hello there."]
    assert c.feed(" you? I'm good") == ["How are you?"]
    assert c.flush() == ["I'm good"]


def test_abbreviations_and_decimals_not_split():
    out = stream(SentenceChunker(), ["Dr. Smith said 3.5 GB is fine. Cool."])
    assert out == ["Dr. Smith said 3.5 GB is fine.", "Cool."]


def test_newlines_split():
    assert stream(SentenceChunker(), ["Line one\nLine two"]) == ["Line one", "Line two"]


def test_long_run_on_gets_split():
    text = ", ".join(["this keeps going"] * 30)
    out = stream(SentenceChunker(), [text])
    assert len(out) > 1
    assert all(len(s) <= 230 for s in out)


# ---------- clean_for_speech ----------

def test_markdown_stripped():
    assert clean_for_speech("**Bold** and *italic* with `code`") == "Bold and italic with code"


def test_links_and_bullets():
    assert clean_for_speech("- check [this](https://x.com)") == "check this"


def test_emojis_removed():
    assert clean_for_speech("Done 🚀🔥") == "Done"
