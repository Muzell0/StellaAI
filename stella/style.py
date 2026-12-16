"""Keeping Stella sounding like a person, not an assistant.

Ideas from Huw Prosser's JARVIS build diaries:
- His newest JARVIS answers like a generic assistant ("While I don't have personal opinions, I'm
  optimized to... feel free to share. I'm here to help."). scrub() cuts those sentences out.
- "MK 0.5 is online and saying sir too much!" A rule in the prompt isn't enough, so StyleTracker
  watches her recent replies and tells her, per reply, what she's been overusing (what she calls
  him, how she opens, a topic she keeps dragging back in).
- "Welcome home, sir." Boot greetings that know the time of day.
"""

from __future__ import annotations

import random
import re
from collections import Counter

# Whole sentences containing these get dropped from what she says (and from what she remembers saying).
_ASSISTANT_ISMS = re.compile(
    r"\b(as an ai|i'?m (just )?an ai\b|as a (language model|virtual assistant)|i'?m here to help|"
    r"i'?m (always )?(happy|glad) to help|i hope (this|that) helps|feel free to|"
    r"let me know if (you need|you have any|there'?s anything|anything else)|"
    r"is there anything else|anything else i can|how can i (help|assist)|i don'?t have (personal )?(opinions|feelings|preferences)|"
    r"i'?m optimi[sz]ed to|i'?m designed to|my purpose is)", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def scrub(text: str) -> str:
    """Drop assistant-speak sentences. If that would leave nothing, keep the original."""
    if not text or not _ASSISTANT_ISMS.search(text):
        return text
    kept = [s for s in _SENTENCE.split(text) if not _ASSISTANT_ISMS.search(s)]
    out = " ".join(kept).strip()
    return out if out else text


def is_assistant_ism(sentence: str) -> bool:
    return bool(_ASSISTANT_ISMS.search(sentence or ""))


# ---------------------------------------------------------------------------- repetition

def _words(text: str) -> list[str]:
    """The words of a line, lowercased. Sound tags like [chuckle] aren't words: a catchphrase with a
    laugh in front of it is still the catchphrase."""
    text = re.sub(r"\[[a-z ]+\]", " ", (text or "").lower().replace("\u2019", "'"))
    return re.findall(r"[a-z0-9']+", text)


def _grams(text: str, n: int = 5) -> set[str]:
    """Every run of n words, lowercased. Two sentences that share one are basically the same line."""
    w = _words(text)
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def repeated_lines(replies: list[str], n: int = 5) -> list[str]:
    """Sentences she has said (nearly word for word) in more than one recent reply."""
    counts: Counter = Counter()
    for r in replies:
        counts.update(_grams(r, n))
    hot = {g for g, c in counts.items() if c >= 2}
    out: list[str] = []
    for r in replies:
        for sent in _SENTENCE.split(r):
            sent = sent.strip()
            if sent and _grams(sent, n) & hot and not any(_grams(sent, n) & _grams(o, n) for o in out):
                out.append(sent)
    return out


def drop_repeats(text: str, earlier: list[str], n: int = 5) -> str:
    """Remove sentences that mostly repeat something from `earlier`. Short ones ("Done.") never count."""
    seen: set[str] = set()
    for e in earlier:
        seen |= _grams(e, n)
    if not seen or not text:
        return text
    sentences = [s for s in _SENTENCE.split(text) if s.strip()]
    kept = [s for s in sentences if not (_grams(s, n) & seen)]
    if kept:
        return " ".join(kept).strip()
    # Every sentence is a repeat. Keep just the least repetitive one: she still answers, but the
    # catchphrase doesn't come along for the ride.
    return least_repeated(sentences, earlier, n) if sentences else text


QUICK_REPLIES = ("Mm-hm?", "Yeah?", "Go on.", "I'm listening.")


def is_copy(opening: str, earlier: list[str], n: int = 5) -> bool:
    """Is she starting to replay an earlier reply word for word? Checked on the first several words,
    before anything is spoken, so she can try again instead of saying it."""
    g = _grams(opening, n)
    return bool(g) and any(g & _grams(e, n) for e in earlier)


def opening_words(text: str) -> int:
    return len(_words(text))


def least_repeated(sentences: list[str], earlier: list[str], n: int = 5, rng=random) -> str:
    """The most original sentence in these pieces. If even that one is a stuck line (mostly a repeat,
    and said in two or more earlier replies), a short neutral reply instead of the catchphrase."""
    # Glue pieces back into whole sentences first: a fast-start "You're gonna be busy," on its own
    # looks new, but the full sentence it belongs to is the catchphrase.
    whole = [s.strip() for s in _SENTENCE.split(" ".join(sentences)) if s.strip()] or sentences

    def overlap(s: str) -> float:
        k = max(1, min(n, len(_words(s))))
        g = _grams(s, k)
        seen = set().union(*(_grams(e, k) for e in earlier)) if earlier else set()
        return len(g & seen) / max(1, len(g))

    best = min(whole, key=overlap)
    times = sum(1 for e in earlier if _grams(best, n) & _grams(e, n))
    return rng.choice(QUICK_REPLIES) if overlap(best) >= 0.75 and times >= 2 else best


def is_repeat(sentence: str, earlier: list[str], n: int = 5) -> bool:
    """Is this basically something she already said? Short pieces (like a fast-start "You're gonna
    be busy,") are checked at their own length, so they can't sneak a catchphrase out a bit at a
    time. Three words or fewer never count ("Done.", "Got it.")."""
    words = _words(sentence)
    if len(words) < 4:
        return False
    k = min(n, len(words))
    g = _grams(sentence, k)
    return bool(g) and any(g & _grams(e, k) for e in earlier)


def dedupe_history(history: list[dict], n: int = 5) -> list[dict]:
    """A copy of the conversation she reads, cleaned so a stuck catchphrase can't teach itself:
    a line she said in two or more replies is removed everywhere (not even the first copy stays as
    an example), and any other repeat is trimmed from later replies."""
    replies = [m["content"] for m in history if m.get("role") == "assistant"]
    counts: Counter = Counter()
    for r in replies:
        counts.update(_grams(r, n))
    stuck = {g for g, c in counts.items() if c >= 2}
    out, said = [], []
    for m in history:
        if m.get("role") != "assistant":
            out.append(m)
            continue
        keep = [s for s in _SENTENCE.split(m["content"]) if s.strip() and not (_grams(s, n) & stuck)]
        content = " ".join(keep).strip()
        if content:
            content = drop_repeats(content, said)
        said.append(m["content"])
        out.append({**m, "content": content or "Mm-hm."})
    return out

NICKNAMES = ("boss", "sir", "dude", "bro", "genius", "champ", "kid", "buddy", "pal", "chief", "my guy")
_WORD = re.compile(r"[a-z']+")
_STOP = set("""a an and are as at be been but by can could did do does doing don't for from get got had has have
he her here hers him his how i i'd i'll i'm i've if in into is isn't it it's its just like me more most my no not
now of off oh ok okay on one or our out over really right said say so some still sure than that that's the their
them then there these they this those though to too up us very was we well were what what's when where which while
who why will with would yeah yes you you'd you'll you're you've your yours actually gonna wanna gotta lol hey
something thing things time back go going know let make need see think want way good bad
anything everything nothing anyone everyone someone anyway gonna gotta kinda sorta pretty much""".split())
# Words that come from doing her job (confirming a save, a timer, a search), not from dragging in a topic.
# Filler she sprinkles everywhere. Never a topic ("he hasn't brought up 'basically'" was a real note).
_FILLER = set("""basically honestly literally actually seriously probably definitely totally pretty kinda
sorta anyway anyways maybe yeah yep nope huh hmm alright cool nice good great guess mean thing things stuff
gonna wanna gotta lot lots bit way even ever never always also every much many thing""".split())

_TOOL_WORDS = set("""vault note notes saved save saving timer timers minute minutes second seconds hour hours
opened opening open search searched searching clock music song volume playing paused spotify app apps website
browser stats gpu cpu memory remember conversation folder weather forecast degrees""".split())


class StyleTracker:
    """Reads her recent replies and writes a one-line note about what to avoid this time."""

    def __init__(self, user_name: str = "", window: int = 4) -> None:
        self.user = (user_name or "").lower()
        self.window = window

    def note(self, history: list[dict], user_text: str = "") -> str:
        straight = lambda t: (t or "").replace("\u2019", "'").replace("\u2018", "'")   # don’t -> don't
        mine = [straight(m["content"]) for m in history if m.get("role") == "assistant"][-self.window:]
        his = straight(" ".join(m["content"] for m in history if m.get("role") == "user")[-2000:] + " " + user_text)
        if len(mine) < 2:
            return ""
        tips = []
        low = [r.lower() for r in mine]

        stuck = repeated_lines(mine)
        if stuck:
            # Never quote the line itself: a small model reads "don't say X" and says X. The line is
            # already purged from the history she sees, so a general nudge is all she needs.
            tips.append("you've been reusing a line across replies; every sentence this time should be new")

        names = list(NICKNAMES) + ([self.user] if self.user else [])
        used = Counter()
        for r in low:
            for n in names:
                if re.search(rf"\b{re.escape(n)}\b", r):
                    used[n] += 1
        tired = [n for n, c in used.items() if c >= (3 if n == self.user else 2)]
        if tired:
            shown = ", ".join(f'"{n}"' if n != self.user else "his name" for n in tired)
            tips.append(f"you've called him {shown} a lot lately, so skip it this time (or call him nothing)")

        # Her verbal tics: opening reply after reply with the same word ("Oh, ...", "Well, ...").
        plain = {"i", "i'm", "it", "it's", "the", "a", "you", "you're", "that", "that's", "this", "your", "my"}
        openers = Counter(_WORD.findall(r)[0] for r in low if _WORD.findall(r))
        same = [o for o, c in openers.most_common() if c >= 2 and o not in plain]
        if same:
            tips.append(f"don't open with \"{same[0].capitalize()}\" again; start differently")

        his_words = set(_WORD.findall(his.lower()))
        for line in stuck:                     # words from a stuck line are already covered above
            his_words |= set(_WORD.findall(line.lower().replace("\u2019", "'")))
        topics = Counter()
        for r in low:
            for w in set(_WORD.findall(r)):
                if len(w) >= 3 and w not in _STOP and w not in _FILLER and w not in _TOOL_WORDS and w not in his_words and w not in names:
                    topics[w] += 1
        dragged = [w for w, c in topics.most_common(3) if c >= 2]
        if dragged:
            tips.append(f"he hasn't brought up \"{dragged[0]}\", so leave it alone")

        return ("Style note for this reply: " + "; ".join(tips) + ".") if tips else ""


# ---------------------------------------------------------------------------- greetings

GREETINGS = {
    "morning": ("Morning, {user}. I'm up.", "Good morning. Systems are up, coffee's your problem.",
                "Morning. I'm online, try to look alive."),
    "afternoon": ("Afternoon, {user}. I'm online.", "I'm up. What are we doing today?",
                  "Online. What's the plan, {user}?"),
    "evening": ("Evening, {user}. Online and ready.", "Good evening. All systems up. Try not to break anything.",
                "I'm up. What are we getting into tonight?"),
    "late": ("Up late again, {user}? Fine. I'm online.", "Online. It's late, you know that, right?",
             "I'm up. Shouldn't you be asleep?"),
}
RESUMED = ("Back already? I'm up.", "Miss me? I'm online.", "And we're back. Where were we?")


def pick_greeting(user: str, hour: int, resumed: bool = False, rng=random) -> str:
    if resumed:
        return rng.choice(RESUMED)
    part = ("late" if hour >= 23 or hour < 5 else "morning" if hour < 12 else
            "afternoon" if hour < 17 else "evening")
    lines = [g for g in GREETINGS[part] if user or "{user}" not in g]
    return rng.choice(lines).format(user=user).replace(", .", ".")
