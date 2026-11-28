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


# ---------- fast start ----------

def feed_tokens(chunker, text):
    """Feed word by word like a real LLM stream."""
    out = []
    for word in text.split(" "):
        out.extend(chunker.feed(word + " "))
    out.extend(chunker.flush())
    return out


def test_fast_start_cuts_first_chunk_at_comma():
    text = "It's like a slow, graceful dance, one that has gone on for ages. Pretty wild, honestly."
    out = feed_tokens(SentenceChunker(fast_start=True), text)
    assert out[0] == "It's like a slow,"
    # After the first chunk, it's back to full sentences (commas no longer split).
    assert out[1:] == ["graceful dance, one that has gone on for ages.", "Pretty wild, honestly."]


def test_fast_start_skips_tiny_openers():
    out = feed_tokens(SentenceChunker(fast_start=True), "Well, the Moon drifts away, slowly. Neat.")
    assert out[0] == "Well, the Moon drifts away,"


def test_fast_start_ignores_number_commas():
    out = feed_tokens(SentenceChunker(fast_start=True), "That is about 3,800 kilometers away from here. Yep.")
    assert out == ["That is about 3,800 kilometers away from here.", "Yep."]


def test_fast_start_short_answer_unchanged():
    assert feed_tokens(SentenceChunker(fast_start=True), "It's 5:20 PM.") == ["It's 5:20 PM."]


def test_fast_start_off_by_default():
    text = "It's like a slow, graceful dance. Neat."
    assert feed_tokens(SentenceChunker(), text) == ["It's like a slow, graceful dance.", "Neat."]


def test_fast_start_cuts_before_pause_word_when_no_comma():
    text = ("Black holes are regions in space where gravity is so strong that not even light can escape. "
            "They form when massive stars collapse.")
    out = feed_tokens(SentenceChunker(fast_start=True), text)
    assert out[0] == "Black holes are regions in space"
    assert out[1] == "where gravity is so strong that not even light can escape."
    assert out[2] == "They form when massive stars collapse."


def test_pause_word_needs_enough_words_first():
    # "when" comes after only 2 words, so no early cut; whole sentence comes out together.
    out = feed_tokens(SentenceChunker(fast_start=True), "Call me when you get home. Thanks.")
    assert out == ["Call me when you get home.", "Thanks."]


def test_pause_word_not_matched_inside_other_words():
    out = feed_tokens(SentenceChunker(fast_start=True), "The somewhere butterfly whenever landed softly today. Ok.")
    assert out == ["The somewhere butterfly whenever landed softly today.", "Ok."]


def test_comma_still_wins_over_pause_word():
    out = feed_tokens(SentenceChunker(fast_start=True), "Here's a wild one, the Moon drifts away because of tides. Neat.")
    assert out[0] == "Here's a wild one,"


def test_pronunciations():
    from stella.speak import apply_pronunciations
    p = {"Angelo": "/ˈanʤəlˌQ/", "Zettlab": "Zet lab"}
    assert apply_pronunciations("Night, Angelo. Actually sleep.", p) == "Night, [Angelo](/ˈanʤəlˌQ/). Actually sleep."
    assert apply_pronunciations("angelo's NAS is a Zettlab", p) == "[angelo](/ˈanʤəlˌQ/)'s NAS is a Zet lab"
    assert apply_pronunciations("Angelina and angelic stay", p) == "Angelina and angelic stay"   # whole words only
    assert apply_pronunciations("Hi Angelo", p, kokoro=False) == "Hi Angelo"                      # other voices skip phonemes


def test_bundling_for_slow_voices():
    from stella.text import SentenceChunker
    c = SentenceChunker(fast_start=False, bundle_chars=40)
    out = []
    for tok in "Bold, honestly. Dumb, but bold. At least eat first. Then sleep. Seriously though, go to bed tonight. ".split(" "):
        out += c.feed(tok + " ")
    out += c.flush()
    assert out[0] == "Bold, honestly."                       # first full sentence right away, no comma split
    assert out[1] == "Dumb, but bold. At least eat first. Then sleep."    # short ones bundled
    assert out[2] == "Seriously though, go to bed tonight."
    assert "".join(out).replace(" ", "") == "Bold,honestly.Dumb,butbold.Atleasteatfirst.Thensleep.Seriouslythough,gotobedtonight."


def test_no_bundling_keeps_old_behavior():
    from stella.text import SentenceChunker
    c = SentenceChunker(fast_start=False)
    out = []
    for tok in "One. Two. Three.".split(" "):
        out += c.feed(tok + " ")
    assert out + c.flush() == ["One.", "Two.", "Three."]


def test_slow_voice_starts_short_then_chunks_grow():
    """The space fact took 6.2s to render as one 169-char chunk. Now the first clause goes out alone."""
    c = SentenceChunker(fast_start=True, bundle_chars=110)
    text = ("The Milky Way galaxy is about 100,000 light-years in diameter, but our solar system is just a "
            "small part of it. It's like a speck of dust. In a big cake. Honestly, a glittery one. "
            "The universe is expanding, and every galaxy is drifting away from every other galaxy out there. ")
    out = []
    for w in text.split(" "):
        out += c.feed(w + " ")
    out += c.flush()
    assert out[0] == "The Milky Way galaxy is about 100,000 light-years in diameter,"
    assert len(out[1]) >= 55 and len(out[1]) < 110        # second chunk is half size
    assert " ".join(out).split() == text.split()           # nothing lost or doubled


def test_long_dead_air_inside_a_clip_is_cut():
    import numpy as np
    from stella.player import shorten_gaps
    sr = 24000
    tone = (0.2 * np.sin(np.arange(sr) * 0.1)).astype(np.float32)
    clip = np.concatenate([tone, np.zeros(sr * 3, dtype=np.float32), tone])       # 3s hole mid-sentence
    out = shorten_gaps(clip, sr)
    assert abs(len(out) / sr - 2.55) < 0.05                                       # hole is now 0.55s
    short = np.concatenate([tone, np.zeros(int(sr * 0.3), dtype=np.float32), tone])
    assert len(shorten_gaps(short, sr)) == len(short)                             # natural pauses untouched
