"""Her chats: many conversations, like Claude or ChatGPT, each one its own file.

    <data>/chats/<id>.json     one chat: id, title, created, updated, messages
    <data>/chats/state.json    which chat was open last (so a restart can reopen it)

A message is {"id", "role", "text", "time", "via", "tools", "cut", "files", "batch"}:
- role: "user" (him), "assistant" (her reply) or "announce" (a timer or alarm she spoke up about)
- via:  "voice", "typed" or "phone" (how he said it)
- tools: the tools she used for that reply (name, args, a short result), for the chips on her page
- files, batch: the files he attached to that message (name, kind, size, mime) and the id of their saved
  folder under <data>/attachments, so the page can show them again

Two classes:
- ChatStore keeps the files. Every write is atomic (a temp file, then a rename), so a crash mid-write
  never leaves half a chat. A damaged file is skipped with one console line, never a crash.
- ChatSession is the chat that's open right now. It swaps the brain's memory when you switch chats.
  Switching only ever happens on the main loop (the page asks through the same queue as typing), so a
  reply that's still being written always lands in the chat it started in.

The per-day conversation log (stella/memory.py) keeps working exactly as before: search_conversations,
review_chat, the goodbye offer and resuming all still read it. This is the page's view on top.
"""

from __future__ import annotations

from stella import busy

import json
import os
import re
import secrets
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{5,47}$")
TITLE_CHARS = 60
TITLE_WORDS = 6
MAX_TEXT = 20000            # one message, in characters (a pasted essay, not a novel)
TOOL_RESULT_CHARS = 1500
NEW_TITLE = "New chat"
_FILLER_START = re.compile(r"^(hey|hi|hello|yo|ok|okay|so|um|uh|please)\b[\s,!.]*", re.I)


def make_id(when: float | None = None) -> str:
    """A chat id that sorts by time and is safe as a file name: 20270101-041233-9f3a1c."""
    dt = datetime.fromtimestamp(time.time() if when is None else when)
    return dt.strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)


def valid_id(chat_id) -> bool:
    return isinstance(chat_id, str) and bool(ID_RE.match(chat_id))


def auto_title(text: str, name: str = "") -> str:
    """A title from his first message: its first few words, cleaned up. No extra brain call."""
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    if name:                                           # "Stella, what's the weather" -> "What's the weather"
        t = re.sub(rf"^(hey\s+)?{re.escape(name)}\b[\s,!.:]*", "", t, flags=re.I)
    for _ in range(5):                                 # "um okay so how do I..." -> "How do I..."
        shorter = _FILLER_START.sub("", t)
        if shorter == t:
            break
        t = shorter
    t = re.sub(r"[`*_#>\[\]{}<]", "", t)
    words = t.split()
    if not words:
        return NEW_TITLE
    title = " ".join(words[:TITLE_WORDS])
    if len(title) > TITLE_CHARS:
        title = title[:TITLE_CHARS].rsplit(" ", 1)[0] or title[:TITLE_CHARS]
    title = title.rstrip(" ,.;:!?-")
    return (title[:1].upper() + title[1:]) if title else NEW_TITLE


def clean_title(text: str) -> str:
    t = re.sub(r"[\x00-\x1f\x7f]", " ", str(text or ""))
    t = re.sub(r"\s+", " ", t).strip()
    return t[:TITLE_CHARS].strip()


def _tools(tools) -> list[dict]:
    out = []
    for t in tools or []:
        if isinstance(t, dict):
            name, args, result = t.get("name"), t.get("args"), t.get("result")
        elif isinstance(t, (list, tuple)) and t:
            name, args, result = t[0], (t[1] if len(t) > 1 else {}), (t[2] if len(t) > 2 else "")
        else:
            continue
        out.append({"name": str(name or ""), "args": args if isinstance(args, dict) else {},
                    "result": str(result or "")[:TOOL_RESULT_CHARS]})
    return out


def _files(files) -> list[dict]:
    """What a message keeps about the files he attached: name, kind, size and mime, nothing else."""
    out = []
    for f in files or []:
        if not isinstance(f, dict) or not f.get("name"):
            continue
        out.append({"name": str(f["name"])[:200], "kind": str(f.get("kind") or ""),
                    "size": int(f.get("size") or 0), "mime": str(f.get("mime") or "")})
    return out[:20]


def with_files(text: str, files) -> str:
    """His words as her memory keeps them when he attached files: the words, then "[attached: a, b]".
    Matches what Brain.stream_reply remembers (stella.attachments.history_marker)."""
    names = [str(f.get("name")) for f in files or [] if isinstance(f, dict) and f.get("name")]
    if not names:
        return text
    marker = f"[attached: {', '.join(names)}]"
    return f"{text}\n{marker}" if str(text or "").strip() else marker


def _snippet(text: str, query_words: list[str], width: int = 140) -> str:
    """A short bit of text around the first match, with ... where it was cut."""
    flat = re.sub(r"\s+", " ", text).strip()
    low = flat.lower()
    hit = min((i for i in (low.find(w) for w in query_words) if i >= 0), default=0)
    start = max(0, hit - width // 3)
    if start:
        space = flat.find(" ", start)
        start = space + 1 if 0 <= space < hit else start
    piece = flat[start:start + width]
    return ("..." if start else "") + piece + ("..." if start + width < len(flat) else "")


class ChatStore:
    """The chat files in one folder. Safe to use from the web thread and the main loop at once."""

    def __init__(self, folder: Path, log: Callable[[str], None] = print) -> None:
        self.folder = Path(folder)
        self.log = log
        self._lock = threading.RLock()
        self._chats: dict[str, dict] = {}
        self._loaded = False

    # ------------------------------------------------------------------ files

    def _path(self, chat_id: str) -> Path:
        if not valid_id(chat_id):
            raise ValueError("not a chat id")
        return self.folder / f"{chat_id}.json"

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            files = sorted(self.folder.glob("*.json"))
        except OSError:
            files = []
        for f in files:
            if f.name == "state.json" or not valid_id(f.stem):
                continue
            try:
                chat = json.loads(f.read_text(encoding="utf-8"))
                if not isinstance(chat, dict) or not isinstance(chat.get("messages"), list):
                    raise ValueError("not a chat")
                chat["id"] = f.stem
                chat["title"] = clean_title(chat.get("title")) or NEW_TITLE
                chat["created"] = float(chat.get("created") or 0)
                chat["updated"] = float(chat.get("updated") or chat["created"])
                chat["messages"] = [m for m in chat["messages"] if isinstance(m, dict) and "role" in m]
                chat["next"] = max([int(m.get("id", 0) or 0) for m in chat["messages"]] + [0]) + 1
                self._chats[f.stem] = chat
            except (OSError, ValueError, TypeError, UnicodeDecodeError) as e:
                self.log(f"[chats] skipped a damaged chat file: {f.name} ({type(e).__name__})")

    @busy.marks_saving
    def _save(self, chat: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self._path(chat["id"])
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        data = {k: chat[k] for k in ("id", "title", "custom_title", "created", "updated", "messages") if k in chat}
        try:
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, path)        # all or nothing
        except OSError as e:
            self.log(f"[chats] couldn't save a chat: {e}")
            try:
                tmp.unlink()
            except OSError:
                pass

    @busy.marks_saving
    def _write_state(self, state: dict) -> None:
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            path = self.folder / "state.json"
            tmp = path.with_name(f".state.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(state), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as e:
            self.log(f"[chats] couldn't save which chat is open: {e}")

    def _read_state(self) -> dict:
        try:
            state = json.loads((self.folder / "state.json").read_text(encoding="utf-8"))
            return state if isinstance(state, dict) else {}
        except (OSError, ValueError, UnicodeDecodeError):
            return {}

    # ------------------------------------------------------------------ reading

    @staticmethod
    def summary(chat: dict) -> dict:
        last = next((m for m in reversed(chat["messages"]) if m.get("text")), None)
        return {"id": chat["id"], "title": chat["title"], "created": chat["created"], "updated": chat["updated"],
                "count": sum(1 for m in chat["messages"] if m.get("role") in ("user", "assistant")),
                "preview": re.sub(r"\s+", " ", (last or {}).get("text", ""))[:90]}

    def list(self) -> list[dict]:
        """Every chat, newest first (by when it was last used)."""
        with self._lock:
            self._load()
            chats = sorted(self._chats.values(), key=lambda c: (c["updated"], c["id"]), reverse=True)
            return [self.summary(c) for c in chats]

    def get(self, chat_id: str) -> dict | None:
        """A copy of one chat (safe to hand to another thread), or None."""
        with self._lock:
            self._load()
            chat = self._chats.get(chat_id) if valid_id(chat_id) else None
            if chat is None:
                return None
            return {**{k: v for k, v in chat.items() if k != "next"},
                    "messages": [dict(m) for m in chat["messages"]]}

    def history(self, chat_id: str, turns: int) -> list[dict]:
        """The last `turns` exchanges of a chat, as the brain keeps them ({"role", "content"}).
        Only whole exchanges (his message, then her reply); announcements and unanswered messages are left out."""
        with self._lock:
            self._load()
            chat = self._chats.get(chat_id)
            msgs = chat["messages"] if chat else []
            out: list[dict] = []
            i = 0
            while i < len(msgs):
                m = msgs[i]
                nxt = msgs[i + 1] if i + 1 < len(msgs) else None
                if m.get("role") == "user" and nxt is not None and nxt.get("role") == "assistant" and nxt.get("text"):
                    out += [{"role": "user", "content": with_files(m.get("text", ""), m.get("files"))},
                            {"role": "assistant", "content": nxt.get("text", "")}]
                    i += 2
                    continue
                i += 1
            return out[-max(0, int(turns)) * 2:] if turns > 0 else []

    def search(self, query: str, limit: int = 20) -> list[dict]:
        """Chats whose title or messages contain every word of the query (any case), best first,
        each with a short snippet and the id of the message that matched (None for a title match)."""
        words = [w for w in re.sub(r"\s+", " ", str(query or "")).lower().strip().split(" ") if w][:8]
        if not words:
            return []
        phrase = " ".join(words)
        hits = []
        with self._lock:
            self._load()
            for chat in self._chats.values():
                title = chat["title"].lower()
                best = None
                for m in chat["messages"]:
                    low = str(m.get("text", "")).lower()
                    if not all(w in low or w in title for w in words) or not any(w in low for w in words):
                        continue
                    score = (3 if phrase in low else 0) + sum(low.count(w) for w in words)
                    if best is None or score > best[0]:
                        best = (score, m)
                if best is not None:
                    score, m = best
                    hits.append({"id": chat["id"], "title": chat["title"], "updated": chat["updated"],
                                 "message": m.get("id"), "role": m.get("role"),
                                 "snippet": _snippet(str(m.get("text", "")), words),
                                 "score": score + (5 if all(w in title for w in words) else 0)})
                elif all(w in title for w in words):
                    hits.append({"id": chat["id"], "title": chat["title"], "updated": chat["updated"],
                                 "message": None, "role": None, "snippet": self.summary(chat)["preview"],
                                 "score": 5})
        hits.sort(key=lambda h: (h["score"], h["updated"]), reverse=True)
        return hits[:max(1, int(limit))]

    def last_active(self, max_age_hours: float) -> str | None:
        """The chat that was open last, if it was used within max_age_hours (for reopening it on boot)."""
        if max_age_hours <= 0:
            return None
        chat_id = self._read_state().get("active")
        with self._lock:
            self._load()
            chat = self._chats.get(chat_id) if valid_id(chat_id) else None
            if chat is None or time.time() - chat["updated"] > max_age_hours * 3600:
                return None
            return chat_id

    def __len__(self) -> int:
        with self._lock:
            self._load()
            return len(self._chats)

    # ------------------------------------------------------------------ writing

    def create(self, title: str = "", when: float | None = None) -> dict:
        when = time.time() if when is None else when
        with self._lock:
            self._load()
            chat_id = make_id(when)
            while chat_id in self._chats:
                chat_id = make_id(when)
            chat = {"id": chat_id, "title": clean_title(title) or NEW_TITLE, "custom_title": False,
                    "created": when, "updated": when, "messages": [], "next": 1}
            self._chats[chat_id] = chat
            self._save(chat)
            return self.summary(chat)

    def add(self, chat_id: str, role: str, text: str, via: str = "", tools=None, cut: bool = False,
            when: float | None = None, name: str = "", files=None, batch: str = "") -> dict | None:
        """Add one message. The chat's first message from him titles it (unless he renamed it); a message
        that's only files takes its title from the first file's name."""
        when = time.time() if when is None else when
        with self._lock:
            self._load()
            chat = self._chats.get(chat_id)
            if chat is None:
                return None
            msg = {"id": chat["next"], "role": role, "text": str(text or "")[:MAX_TEXT], "time": when}
            if via:
                msg["via"] = via
            used = _tools(tools)
            if used:
                msg["tools"] = used
            if cut:
                msg["cut"] = True
            attached = _files(files)
            if attached:
                msg["files"] = attached
                if batch:
                    msg["batch"] = str(batch)[:40]
            chat["next"] += 1
            chat["messages"].append(msg)
            chat["updated"] = when
            if role == "user" and not chat.get("custom_title") and chat["title"] == NEW_TITLE:
                chat["title"] = auto_title(text if str(text or "").strip() or not attached
                                           else attached[0]["name"], name)
            self._save(chat)
            return dict(msg)

    def rename(self, chat_id: str, title: str) -> bool:
        title = clean_title(title)
        with self._lock:
            self._load()
            chat = self._chats.get(chat_id) if valid_id(chat_id) else None
            if chat is None or not title:
                return False
            chat["title"], chat["custom_title"] = title, True
            self._save(chat)
            return True

    def delete(self, chat_id: str) -> bool:
        with self._lock:
            self._load()
            if not valid_id(chat_id) or self._chats.pop(chat_id, None) is None:
                return False
            try:
                self._path(chat_id).unlink()
            except FileNotFoundError:
                pass
            except OSError as e:
                self.log(f"[chats] couldn't delete a chat file: {e}")
            return True

    def drop_last_exchange(self, chat_id: str, with_files: bool = False) -> tuple | None:
        """Take his last message and everything after it off the end of a chat (for Regenerate).
        Returns (what he said, how he said it), or None if there's nothing to redo. with_files adds a
        third item: {"files": [...], "batch": id} for the files he had attached (empty when none)."""
        with self._lock:
            self._load()
            chat = self._chats.get(chat_id)
            if chat is None:
                return None
            msgs = chat["messages"]
            idx = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i].get("role") == "user"), None)
            if idx is None or not any(m.get("role") == "assistant" for m in msgs[idx + 1:]):
                return None
            user = msgs[idx]
            del msgs[idx:]
            self._save(chat)
            got = str(user.get("text", "")), str(user.get("via", "typed"))
            if with_files:
                return got + ({"files": list(user.get("files") or []), "batch": str(user.get("batch") or "")},)
            return got

    def set_active(self, chat_id: str | None) -> None:
        self._write_state({"active": chat_id})


class ChatSession:
    """The chat that's open right now, and the brain's memory of it.

    Reads (current(), the web routes) are safe from any thread. Anything that changes which chat is
    open, or the brain's history, runs on the main loop only: the page asks through the queue."""

    def __init__(self, store: ChatStore, brain, bus=None, name: str = "Stella") -> None:
        self.store, self.brain, self.name = store, brain, name
        self.bus = bus
        self.active: str | None = None
        self.regen_files: dict = {}    # Regenerate: the files on the message it's asking again ({"files", "batch"})

    @property
    def turns(self) -> int:
        return int(getattr(self.brain, "history_turns", 12) or 12)

    def _emit(self, kind: str, **data) -> None:
        if self.bus is not None:
            self.bus.emit(kind, **data)

    def current(self) -> dict:
        """What the page shows: the open chat's id, title and messages (an empty new chat if none)."""
        chat = self.store.get(self.active) if self.active else None
        if chat is None:
            return {"id": None, "title": NEW_TITLE, "messages": []}
        return {"id": chat["id"], "title": chat["title"], "messages": chat["messages"]}

    def _show(self) -> None:
        self._emit("chat", **self.current())
        self._emit("chats")

    # -- main loop only

    def open(self, chat_id: str) -> bool:
        if self.store.get(chat_id) is None:
            return False
        self.active = chat_id
        self.brain.history = self.store.history(chat_id, self.turns)
        self.store.set_active(chat_id)
        self._show()
        return True

    def new(self) -> None:
        """A fresh, empty chat. Nothing is saved until he says something in it."""
        self.active = None
        self.brain.history = []
        self.store.set_active(None)
        self._show()

    def resume(self, hours: float) -> bool:
        """On boot: reopen the last chat if it was used within `hours`. Nothing is sent to the page yet."""
        chat_id = self.store.last_active(hours)
        if not chat_id:
            return False
        self.active = chat_id
        self.brain.history = self.store.history(chat_id, self.turns)
        return bool(self.brain.history) or self.store.get(chat_id) is not None

    def adopt(self, turns: list[dict]) -> None:
        """First run with chats: turn the conversation she just resumed from the old log into a chat,
        so what she remembers is also on the page."""
        if not turns:
            return
        chat = self.store.create()
        for t in turns:
            self.store.add(chat["id"], t["role"], t.get("content", ""), via="voice" if t["role"] == "user" else "",
                           name=self.name)
        self.active = chat["id"]
        self.store.set_active(chat["id"])
        self.brain.history = [dict(t) for t in turns]

    def _ensure(self) -> str:
        if self.active is None or self.store.get(self.active) is None:
            self.active = self.store.create()["id"]
            self.store.set_active(self.active)
        return self.active

    def record(self, user_text: str, reply: str, tools=None, via: str = "typed", cut: bool = False,
               files=None, batch: str = "") -> None:
        """One finished turn: his message (and any files he attached) and her reply (which may be empty if
        she drew a blank)."""
        if not (user_text or "").strip() and not files:
            return
        chat_id = self._ensure()
        self.store.add(chat_id, "user", user_text, via=via or "typed", name=self.name, files=files, batch=batch)
        if reply or cut:
            self.store.add(chat_id, "assistant", reply or "", tools=tools, cut=cut)
        self._emit("chats", active=chat_id)

    def announce(self, text: str) -> None:
        """She spoke up on her own (a timer). Shown in the open chat, but not part of her memory of it."""
        if self.active is None or not (text or "").strip():
            return
        self.store.add(self.active, "announce", text)
        self._emit("chats", active=self.active)

    def take_for_regenerate(self) -> tuple[str, str] | None:
        """Regenerate: drop his last message and her reply from the chat and her memory, so the turn can
        run again. Returns (what he said, how), or None when there's no reply to redo."""
        if self.active is None:
            return None
        got = self.store.drop_last_exchange(self.active, with_files=True)
        if got is None:
            return None
        text, via, self.regen_files = got
        remembered = with_files(text, self.regen_files.get("files"))
        h = getattr(self.brain, "history", None)
        if h is not None and len(h) >= 2 and h[-2].get("role") == "user" and h[-2].get("content") in (text, remembered) \
                and h[-1].get("role") == "assistant":
            del h[-2:]
        self._emit("chat", **self.current())
        return text, via

    def rename(self, chat_id: str, title: str) -> bool:
        """Safe from any thread (it only changes the title)."""
        ok = self.store.rename(chat_id, title)
        if ok:
            self._emit("chats", active=self.active)
            if chat_id == self.active:
                self._emit("title", id=chat_id, title=clean_title(title))
        return ok

    def delete(self, chat_id: str) -> bool:
        """Main loop only: deleting the open chat starts a new one."""
        ok = self.store.delete(chat_id)
        if ok and chat_id == self.active:
            self.new()
        elif ok:
            self._emit("chats", active=self.active)
        return ok

    def command(self, payload) -> bool:
        """A request from the page, taken off the queue by the main loop: {"action": "open"|"new"|"delete", "id"}."""
        if not isinstance(payload, dict):
            return False
        action, chat_id = payload.get("action"), payload.get("id")
        if action == "new":
            self.new()
            return True
        if action == "open" and valid_id(chat_id):
            return self.open(chat_id)
        if action == "delete" and valid_id(chat_id):
            return self.delete(chat_id)
        return False
