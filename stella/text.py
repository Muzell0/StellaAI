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


class SentenceChunker:
    """Feed it tokens, get back complete sentences as soon as they're ready.

    With fast_start=True, the very first chunk is cut at the first comma (if it's long enough),
    so voice playback starts sooner. Everything after that stays full sentences so the speech
    still sounds natural.
    """

    def __init__(self, fast_start: bool = False) -> None:
        self.buf = ""
        self.fast_start = fast_start
        self.emitted = False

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
        rest = self.buf.strip()
        self.buf = ""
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
