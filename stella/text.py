"""Text helpers that sit between the LLM and the voice.

- ThinkFilter strips <think>...</think> reasoning blocks so Stella never reads them aloud.
- SentenceChunker cuts the streaming reply into sentences so Stella can start talking
  after the FIRST sentence instead of waiting for the whole reply. (The big latency trick.)
- clean_for_speech removes markdown junk the TTS would otherwise pronounce.
"""

from __future__ import annotations

import re

_OPEN = "<think>"
_CLOSE = "</think>"


def _partial_suffix(buf: str, tag: str) -> int:
    """Length of the longest end of `buf` that could be the start of `tag`."""
    for n in range(min(len(tag) - 1, len(buf)), 0, -1):
        if tag.startswith(buf[-n:]):
            return n
    return 0


class ThinkFilter:
    """Removes <think> blocks from a token stream, even when tags are split across chunks."""

    def __init__(self) -> None:
        self.buf = ""
        self.in_think = False

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while True:
            if self.in_think:
                idx = self.buf.find(_CLOSE)
                if idx == -1:
                    keep = _partial_suffix(self.buf, _CLOSE)
                    self.buf = self.buf[-keep:] if keep else ""
                    break
                self.buf = self.buf[idx + len(_CLOSE):]
                self.in_think = False
            else:
                idx = self.buf.find(_OPEN)
                if idx == -1:
                    keep = _partial_suffix(self.buf, _OPEN)
                    if keep:
                        out.append(self.buf[:-keep])
                        self.buf = self.buf[-keep:]
                    else:
                        out.append(self.buf)
                        self.buf = ""
                    break
                out.append(self.buf[:idx])
                self.buf = self.buf[idx + len(_OPEN):]
                self.in_think = True
        return "".join(out)

    def flush(self) -> str:
        rest = "" if self.in_think else self.buf
        self.buf = ""
        return rest


# A sentence ends at . ! ? (optionally followed by quotes/brackets) then whitespace, or at a newline.
_SENTENCE_END = re.compile(r"""(?<=[.!?])["')\]]*\s+|\n+""")
# Common abbreviations we shouldn't split on.
_ABBREVIATIONS = ("mr.", "mrs.", "ms.", "dr.", "vs.", "etc.", "e.g.", "i.e.", "st.", "no.")
_MAX_CHUNK = 220  # force a split on long run-on sentences so audio doesn't stall
# Fast start: the FIRST chunk may end at a comma/semicolon/colon instead of waiting for the
# whole sentence, so Stella starts talking sooner. Needs a few words so it isn't just "Well,".
_CLAUSE_BREAK = re.compile(r"[,;:](?=\s)")
_FIRST_MIN_CHARS = 12
_FIRST_MIN_WORDS = 3
# No comma in the first sentence? Cut right before a word where people naturally pause,
# once there are enough words before it to sound like a complete thought.
_PAUSE_WORD = re.compile(
    r"\s(?=(?:where|which|because|when|while|but|although|though|unless|since|so that|until)\s)",
    re.IGNORECASE,
)
_PAUSE_MIN_WORDS = 5
_SLOW_FIRST_MIN = 28   # slow voices: the first chunk should be about 2 seconds of speech


class SentenceChunker:
    """Feed it tokens, get back complete sentences as soon as they're ready.

    With fast_start=True, the very first chunk is cut at the first comma (if it's long enough),
    so voice playback starts sooner. Everything after that stays full sentences so the speech
    still sounds natural.

    With bundle_chars (for slower voices like Chatterbox), the first full sentence still goes out
    right away, but after that short sentences are bundled into chunks of at least that many
    characters. Every chunk costs a slow voice a fixed startup time and resets its intonation, so
    fewer, bigger chunks mean no gaps mid-thought.
    """

    def __init__(self, fast_start: bool = False, bundle_chars: int = 0) -> None:
        self.buf = ""
        self.fast_start = fast_start
        self.bundle = int(bundle_chars or 0)
        self.pending: list[str] = []
        self.emitted = False
        self.chunks = 0

    def feed(self, text: str) -> list[str]:
        self.buf += text
        sentences: list[str] = []
        start = 0
        for m in _SENTENCE_END.finditer(self.buf):
            candidate = self.buf[start:m.start()].strip()
            if not candidate:
                start = m.end()
                continue
            if candidate.lower().endswith(_ABBREVIATIONS):
                continue
            sentences.append(candidate)
            start = m.end()
        self.buf = self.buf[start:]

        # Run-on protection: split long buffers at the last comma/semicolon.
        while len(self.buf) > _MAX_CHUNK:
            cut = max(self.buf.rfind(", ", 0, _MAX_CHUNK), self.buf.rfind("; ", 0, _MAX_CHUNK))
            if cut <= 0:
                cut = self.buf.rfind(" ", 0, _MAX_CHUNK)
            if cut <= 0:
                break
            sentences.append(self.buf[: cut + 1].strip())
            self.buf = self.buf[cut + 1:].lstrip()

        if self.fast_start and not self.emitted and not sentences:
            first = self._first_clause()
            if first:
                sentences.append(first)

        sentences = [s for s in sentences if s]
        if self.bundle:
            out = []
            for s in sentences:
                if not self.emitted and not out:
                    # The first piece goes out as soon as it's long enough to cover the next chunk's
                    # render time ("Bold." alone is under a second of speech, then silence).
                    self.pending.append(s)
                    if len(" ".join(self.pending)) >= _SLOW_FIRST_MIN:
                        out.append(" ".join(self.pending))
                        self.pending = []
                        self.chunks += 1
                        self.emitted = True
                    continue
                self.pending.append(s)
                # Chunks grow: the second only needs to be ready by the time the (short) first one
                # finishes playing, so it's half size; after that, full bundles.
                want = self.bundle // 2 if self.chunks == 1 else self.bundle
                if len(" ".join(self.pending)) >= want:
                    out.append(" ".join(self.pending))
                    self.pending = []
                    self.chunks += 1
            sentences = out
        if sentences:
            self.emitted = True
        return sentences

    def _first_clause(self) -> str | None:
        for m in _CLAUSE_BREAK.finditer(self.buf):
            clause = self.buf[: m.end()].strip()
            if len(clause) >= _FIRST_MIN_CHARS and len(clause.split()) >= _FIRST_MIN_WORDS:
                self.buf = self.buf[m.end():].lstrip()
                return clause
        for m in _PAUSE_WORD.finditer(self.buf):
            clause = self.buf[: m.start()].strip()
            # The regex only matches once the pause word is complete (a space follows it),
            # so "when" never matches the start of "whenever".
            if len(clause.split()) >= _PAUSE_MIN_WORDS:
                self.buf = self.buf[m.start():].lstrip()
                return clause
        return None

    def flush(self) -> list[str]:
        rest = " ".join(self.pending + ([self.buf.strip()] if self.buf.strip() else [])).strip()
        self.buf, self.pending = "", []
        if rest:
            self.emitted = True
        return [rest] if rest else []


_MD_PATTERNS = [
    (re.compile(r"```.*?```", re.S), " "),          # code blocks
    (re.compile(r"`([^`]*)`"), r"\1"),              # inline code
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),  # [link](url) -> link
    (re.compile(r"https?://\S+"), "a link"),        # bare urls
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.M), ""),   # headings
    (re.compile(r"^\s*[-*+]\s+", re.M), ""),        # bullets
    (re.compile(r"^\s*\d+\.\s+", re.M), ""),        # numbered lists
    (re.compile(r"(\*\*|__|\*|_|~~)"), ""),         # bold/italic/strike markers
    (re.compile(r"[\U0001F300-\U0001FAFF☀-➿]"), ""),  # emojis
]


def clean_for_speech(text: str) -> str:
    for pattern, repl in _MD_PATTERNS:
        text = pattern.sub(repl, text)
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------- numbers, out loud
# Kokoro reads numbers well on its own. Other voices (Chatterbox, ElevenLabs...) get them spelled
# out first so "11:31 PM" comes out as "eleven thirty-one PM", not "eleven colon thirty one".

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
         "sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def num_words(n: int) -> str:
    if n < 0:
        return "minus " + num_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else "-" + _ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return _ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + num_words(rest))
    for size, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= size:
            rest = n % size
            return num_words(n // size) + f" {name}" + ("" if rest == 0 else " " + num_words(rest))
    return str(n)


def _ordinal(words: str) -> str:
    head, _, last = words.rpartition(" ")
    special = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
               "nine": "ninth", "twelve": "twelfth"}
    if "-" in last:
        a, b = last.rsplit("-", 1)
        return (head + " " if head else "") + a + "-" + _ordinal(b)
    last = special.get(last) or (last[:-1] + "ieth" if last.endswith("y") else last + "th")
    return (head + " " if head else "") + last


def _year(n: int) -> str:
    """Years and other bare 4-digit numbers, said in pairs: 2026 "twenty twenty-six", RTX 4080
    "forty eighty", 7900 "seventy-nine hundred". (Amounts with commas, like 1,234, stay full.)"""
    if 2000 <= n <= 2009 or n % 1000 == 0:
        return num_words(n)
    hi, lo = divmod(n, 100)
    return num_words(hi) + " " + ("hundred" if lo == 0 else ("oh " + _ONES[lo] if lo < 10 else num_words(lo)))


def _clock(m: re.Match) -> str:
    h, mm, ampm = int(m.group(1)), int(m.group(2)), (m.group(3) or "")
    ampm = re.sub(r"[.\s]", "", ampm).upper()
    ends = bool(m.group(4)) and re.match(r"\s*($|[A-Z\"'\[(*])", m.string[m.end():]) is not None
    tail = (f" {ampm}" if ampm else "") + ("." if ends else "")   # keep a sentence-ending period only
    if mm == 0:
        return f"{num_words(h)}{tail}" if ampm else f"{num_words(h)} o'clock"
    return f"{num_words(h)} {'oh ' + _ONES[mm] if mm < 10 else num_words(mm)}{tail}"


def _decimal(m: re.Match) -> str:
    whole, frac = m.group(1).replace(",", ""), m.group(2)
    return num_words(int(whole)) + " point " + " ".join(_ONES[int(d)] for d in frac)


def speakable(text: str) -> str:
    text = re.sub(r"\b(\d{1,2}):(\d{2})(\s*[AaPp]\.?\s?[Mm])?(\.)?(?!\d)", _clock, text)
    text = re.sub(r"(\d)\s?°\s?([CF])\b", lambda m: m.group(1) + (" degrees celsius" if m.group(2) == "C" else " degrees"), text)
    text = re.sub(r"(\d)\s?°", r"\1 degrees", text)
    text = re.sub(r"(\d)\s?%", r"\1 percent", text)
    text = re.sub(r"\$(\d[\d,]*)(?:\.(\d{2}))?\b",
                  lambda m: num_words(int(m.group(1).replace(",", ""))) + " dollars"
                  + (f" and {num_words(int(m.group(2)))} cents" if m.group(2) and int(m.group(2)) else ""), text)
    text = re.sub(r"\b\d+(?:\.\d+){2,}\b", lambda m: " dot ".join(num_words(int(x)) for x in m.group(0).split(".")), text)
    text = re.sub(r"\b(\d[\d,]*)\.(\d+)\b", _decimal, text)
    text = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: _ordinal(num_words(int(m.group(1)))), text)
    text = re.sub(r"(?<![\d,.])\b([1-9]\d{3})\b(?![,.]\d)", lambda m: _year(int(m.group(1))), text)
    text = re.sub(r"\b\d{1,3}(?:,\d{3})+\b|\b\d+\b", lambda m: num_words(int(m.group(0).replace(",", ""))), text)
    return text


# ---------------------------------------------------------------------------- laughs and sighs
# Chatterbox Turbo can actually laugh, chuckle, sigh, or gasp from tags like [chuckle]. Other voices
# would read the word out loud, so for them the tags are removed.

VOICE_TAGS = ("laugh", "chuckle", "sigh", "gasp")
_TAG_FORMS = re.compile(r"[\[(*]\s*(laugh|laughs|laughing|chuckle|chuckles|chuckling|sigh|sighs|sighing|gasp|gasps)\s*[\])*]", re.I)


def voice_tags(text: str, supported=()) -> str:
    """Normalize [laughs] / *chuckles* / (sigh) to [laugh] etc. if the voice can do it, else drop them."""
    def fix(m: re.Match) -> str:
        word = m.group(1).lower()
        tag = next(t for t in VOICE_TAGS if word.startswith(t))
        return f"[{tag}]" if tag in supported else ""
    return re.sub(r"\s{2,}", " ", _TAG_FORMS.sub(fix, text)).strip()
