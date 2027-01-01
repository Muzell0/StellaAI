"""Hands-free listening: the always-on ear.

The mic stays open, and a background thread runs every 32 ms slice of audio through a small
state machine:

    IDLE      waiting to be addressed.
              wake-word mode: the "Hey Stella" model scores every slice.
              name mode:      the voice detector cuts out each thing anyone says and hands it
                              over so Whisper can check whether it starts with "Stella".
    CAPTURE   she's been addressed (or just finished answering): record the next thing you say.
              If you don't start talking before the timeout, she goes back to IDLE.
    WAITING   the main loop is busy (transcribing). Audio is thrown away.
    SPEAKING  she's thinking or talking, and you're allowed to cut in (barge-in). The mic runs
              through the echo canceller, so her own voice is (mostly) gone; if what's left
              sounds like someone talking, or the wake word, she stops and records you.
              How sure she has to be depends on whether she can hear herself (speakers) or not
              (headphones), which the echo meter works out by itself.

It talks to the main loop through an events queue:
    ("wake", score)        wake word heard
    ("clap", 2)            double clap heard (wake.clap; see stella/clap.py). Same as the wake word
    ("clap_note", text)    what the clap detector made of a sharp sound (only with wake.show_claps)
    ("segment", audio)     name mode: someone said something (might be for her, might not)
    ("command", audio)     what you said after waking her, or a follow-up
    ("timeout", None)      woken (or follow-up window) but you didn't say anything
    ("early", audio)       you paused: here's what you said so far, so Whisper can start on it while
                           we wait to be sure you're done. If you keep talking, a newer "early" comes
                           later; the "segment"/"command" that follows is this same audio plus silence
    ("near", score)        wake word mode: something scored close to the threshold but not over
                           (one report per attempt; for tuning wake.threshold)
    ("barge", how)         he cut in while she was talking ("voice" or "wake"); recording him now
    ("echo", speakers)     the echo meter changed its mind about speakers vs headphones
"""

from __future__ import annotations

import collections
import queue
import threading

import numpy as np

from .vad import FRAME, SAMPLE_RATE

FRAME_SECONDS = FRAME / SAMPLE_RATE  # 0.032

IDLE, CAPTURE, WAITING, SPEAKING = "idle", "capture", "waiting", "speaking"

# Clap wake stays off while her own audio is reaching the speakers, or did in the last 0.6 s
# (chimes, announcements, the tail end of a reply): the echo canceller's reference says so.
HER_SOUND_LEVEL = 0.003      # RMS of what she's playing
HER_SOUND_FRAMES = 60        # 10 ms frames


class BargeRule:
    """How much of "someone talking" it takes to cut her off. Counted over a short sliding window so
    a single click can't do it, but your first ~quarter second of speech can."""

    def __init__(self, hot: int, window: int, threshold: float) -> None:
        self.hot, self.window, self.threshold = hot, window, threshold

    def __repr__(self) -> str:
        return f"BargeRule({self.hot}/{self.window} frames >= {self.threshold})"


# Headphones: the mic can't hear her, so ~0.2 s of you is plenty.
HEADPHONES = BargeRule(hot=6, window=9, threshold=0.5)
# Speakers with the echo canceller: what's left of her almost never looks like speech (no false
# cut-offs in 75 s of simulated room tests), so nearly the same rule. A false alarm makes it stricter.
SPEAKERS = BargeRule(hot=6, window=9, threshold=0.5)


class Segmenter:
    """Cuts one utterance out of a stream of frames using the voice detector."""

    def __init__(self, vad, threshold: float = 0.5, silence_seconds: float = 0.6,
                 start_frames: int = 2, preroll_seconds: float = 0.3, max_seconds: float = 20.0,
                 min_speech_seconds: float = 0.2, early_seconds: float | None = None) -> None:
        self.vad = vad
        # Hand over a sneak peek once you've been quiet this long (None = off). See Listener.
        self.early_seconds = early_seconds
        self.threshold = threshold
        self.keep_threshold = max(0.15, threshold - 0.15)  # easier to keep going than to start
        self.silence_seconds = silence_seconds
        self.start_frames = start_frames
        self.max_frames = int(max_seconds / FRAME_SECONDS)
        self.min_speech_frames = int(min_speech_seconds / FRAME_SECONDS)
        self._pre: collections.deque[np.ndarray] = collections.deque(maxlen=max(1, int(preroll_seconds / FRAME_SECONDS)))
        self.reset()

    def reset(self, timeout: float | None = None) -> None:
        self.timeout = timeout
        self.waited = 0.0
        self.speaking = False
        self.hot = 0
        self.quiet = 0.0
        self.speech_frames = 0
        self.early_sent = False
        self._seg: list[np.ndarray] = []
        self._pre.clear()
        self.vad.reset()

    def feed(self, frame: np.ndarray):
        """Returns None (still going), ("done", audio), ("timeout", None), or ("early", audio): a
        pause long enough to start transcribing but not yet long enough to be sure he's done."""
        p = self.vad(frame)
        if not self.speaking:
            self._pre.append(frame)
            self.hot = self.hot + 1 if p >= self.threshold else 0
            if self.hot >= self.start_frames:
                self.speaking = True
                self._seg = list(self._pre)
                self.speech_frames = self.hot
                self.quiet = 0.0
                return None
            self.waited += FRAME_SECONDS
            if self.timeout is not None and self.waited >= self.timeout:
                return ("timeout", None)
            return None

        self._seg.append(frame)
        if p >= self.keep_threshold:
            self.quiet = 0.0
            self.speech_frames += 1
            self.early_sent = False          # he's talking again: the last peek is stale
        else:
            self.quiet += FRAME_SECONDS
        if self.quiet >= self.silence_seconds or len(self._seg) >= self.max_frames:
            if self.speech_frames < self.min_speech_frames:   # a cough or a click, not speech
                timeout, waited = self.timeout, self.waited
                self.reset(timeout)
                self.waited = waited
                return None
            audio = np.concatenate(self._seg).astype(np.float32)
            self.reset(self.timeout)  # ready for the next utterance
            return ("done", audio)
        if (self.early_seconds and not self.early_sent and self.quiet >= self.early_seconds
                and self.speech_frames >= self.min_speech_frames):
            self.early_sent = True
            return ("early", np.concatenate(self._seg).astype(np.float32))
        return None

    def finish(self):
        """End the utterance now (the page's mic button pressed again). ("done", audio) if he said
        something, otherwise ("timeout", None)."""
        if self.speaking and self.speech_frames >= self.min_speech_frames:
            audio = np.concatenate(self._seg).astype(np.float32)
            self.reset(self.timeout)
            return ("done", audio)
        self.reset(self.timeout)
        return ("timeout", None)


class Listener:
    def __init__(self, events: queue.Queue, vad, wake_detector=None, *, wake_threshold: float = 0.5,
                 vad_threshold: float = 0.5, silence_seconds: float = 0.6, device=None,
                 near_threshold: float | None = None, early_seconds: float | None = None,
                 clap=None) -> None:
        self.events = events
        self.wake = wake_detector              # None = name mode
        self.clap = clap                       # stella.clap.ClapDetector, or None (clap wake off)
        self.clap_debug = False                # pass the clap detector's notes on as ("clap_note", text)
        self.wake_threshold = wake_threshold
        self.near_threshold = near_threshold   # report almost-wakes at or above this (None = off)
        self._near_peak = 0.0
        self.device = device
        self.seg = Segmenter(vad, threshold=vad_threshold, silence_seconds=silence_seconds,
                             early_seconds=early_seconds)
        self.state = WAITING
        self._lock = threading.Lock()
        self._frames: queue.Queue[np.ndarray] = queue.Queue()
        self._flush = False
        self._stream = None
        self._carry = np.zeros(0, dtype=np.float32)
        self.level = 0.0  # mic loudness right now (the web page's orb reacts to it)
        self.echo = None             # echo canceller (stella.echo); None = raw mic
        self.on_barge = None         # called from the audio thread the moment he cuts in
        self.strictness = 0          # goes up after a false alarm (she cut herself off for nothing)
        self._recent: collections.deque = collections.deque(maxlen=24)   # (frame, speech prob)
        self._speakers_seen = None
        self._held_silence: float | None = None   # normal silence_seconds while hold-to-talk is held
        # Muted (the tray icon): no wake word, no name check, no talking over her. Recording still
        # works when you ask for it on purpose (the page's mic button, the remote).
        self.muted = False

    # ------------------------------------------------------------------ control (main thread)

    def idle(self) -> None:
        """Go back to waiting for the wake word / name."""
        with self._lock:
            self.state = IDLE
            self.seg.reset(None)
            if self.wake is not None:
                self.wake.reset()
            self._flush = True

    def capture(self, timeout: float) -> None:
        """Record the next thing said, or emit ("timeout", None) if nobody talks within `timeout`."""
        with self._lock:
            self.state = CAPTURE
            self.seg.reset(timeout)
            self._flush = True

    def pause(self) -> None:
        with self._lock:
            self.state = WAITING

    def speaking(self) -> None:
        """She's about to think and talk: listen for him cutting in."""
        with self._lock:
            self.state = SPEAKING
            self._recent.clear()
            self.seg.vad.reset()
            if self.wake is not None:
                self.wake.reset()

    def hold(self, on: bool, silence_seconds: float = 3.0) -> None:
        """Hold-to-talk (the keychain remote): while the button is held, a pause of up to
        `silence_seconds` doesn't end what he's saying; letting go (finish()) does."""
        with self._lock:
            if on:
                if self._held_silence is None:
                    self._held_silence = self.seg.silence_seconds
                self.seg.silence_seconds = max(silence_seconds, self._held_silence)
            elif self._held_silence is not None:
                self.seg.silence_seconds, self._held_silence = self._held_silence, None

    def false_alarm(self) -> None:
        """She stopped for nothing (it was her own voice, or a noise): be a little harder to cut in."""
        self.strictness = min(self.strictness + 1, 4)

    def rule(self) -> BargeRule | None:
        """Today's barge-in rule, or None if only the wake word may cut her off."""
        meter = getattr(self.echo, "meter", None)
        speakers = meter.speakers if meter is not None else None
        cleaned = bool(getattr(self.echo, "available", False))
        if speakers is False:
            base = HEADPHONES
        elif cleaned:
            base = SPEAKERS            # speakers, or not sure yet: assume speakers
        else:
            return None                # speakers and no echo canceller: her own voice would cut her off
        s = self.strictness
        return BargeRule(min(base.hot + 2 * s, base.window + 2 * s), base.window + 2 * s,
                         min(0.9, base.threshold + 0.05 * s))

    def finish(self) -> bool:
        """Stop recording right now and hand over what was said (or a timeout if nothing was).
        Returns False if she wasn't recording."""
        with self._lock:
            if self.state != CAPTURE:
                return False
            kind, audio = self.seg.finish()
            self.state = WAITING
            self.events.put(("timeout", None) if kind == "timeout" else ("command", audio))
            return True

    # ------------------------------------------------------------------ audio (background thread)

    def start(self) -> None:
        import sounddevice as sd

        def callback(indata, frames, time_info, status):
            self._frames.put(indata[:, 0].copy())

        self._stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                      blocksize=FRAME, device=self.device, callback=callback)
        self._stream.start()
        if self.echo is not None and hasattr(self.echo, "restart"):
            self.echo.restart()      # line the speaker's audio up with the mic from this moment
        threading.Thread(target=self._worker, daemon=True).start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def _clean(self, block: np.ndarray) -> np.ndarray:
        """Every bit of mic audio goes through the echo canceller, even audio about to be thrown
        away: it has to keep pace with what's playing, or it loses track of her voice.

        Which version gets used: the cleaned mic only while she's talking on speakers. On headphones
        the raw mic has none of her in it and hears him perfectly, while the canceller (unsure what's
        echo) would muffle him whenever they overlap. When she's quiet, raw is best for Whisper."""
        if self.echo is None:
            return block
        out = self.echo.clean(block)
        meter = getattr(self.echo, "meter", None)
        speakers = meter.speakers if meter is not None else None
        if speakers is not None and speakers != self._speakers_seen:
            self._speakers_seen = speakers
            self.events.put(("echo", speakers))
        if self.state == SPEAKING and speakers is not False and getattr(self.echo, "available", False):
            return out
        return block

    def feed_mic(self, block: np.ndarray) -> None:
        """One block straight from the mic (the audio thread calls this; tests can too)."""
        self.level = float(np.sqrt(np.mean(block * block))) if len(block) else 0.0
        self.process(self._clean(block))

    def _worker(self) -> None:
        while True:
            block = self._frames.get()
            self.level = float(np.sqrt(np.mean(block * block))) if len(block) else 0.0
            block = self._clean(block)
            if self._flush:
                # Throw away audio that piled up while we were busy.
                self._flush = False
                self._carry = np.zeros(0, dtype=np.float32)
                while not self._frames.empty():
                    try:
                        self._clean(self._frames.get_nowait())
                    except queue.Empty:
                        break
                continue
            self.process(block)

    def process(self, block: np.ndarray) -> None:
        """Handle any amount of 16 kHz float32 audio (split into exact 512-sample frames)."""
        data = np.concatenate([self._carry, block.astype(np.float32)])
        n = len(data) // FRAME
        self._carry = data[n * FRAME:]
        for i in range(n):
            self._process_frame(data[i * FRAME:(i + 1) * FRAME])

    def _her_sound(self) -> bool:
        """Is she making any sound right now, or was she a moment ago? (Needs the echo canceller's
        tap on her audio; without it the listener states alone keep claps away from her voice.)"""
        ref = getattr(getattr(self.echo, "meter", None), "ref", None)
        if not ref:
            return False
        recent = list(ref)[-HER_SOUND_FRAMES:]
        return max(recent) > HER_SOUND_LEVEL

    def _clap(self, frame: np.ndarray, state: str) -> bool:
        """Feed the clap detector (in every state, so it always knows how loud the room is) and
        wake her on a double clap. Only armed while she's idle and silent. Lock held."""
        armed = state == IDLE and not self._her_sound()
        woke = self.clap.feed(frame, armed=armed) and armed
        notes = self.clap.notes
        while notes:
            note = notes.popleft()
            if self.clap_debug:
                self.events.put(("clap_note", note))
        if not woke:
            return False
        if self.wake is not None:
            self.wake.reset()
        self._near_peak = 0.0
        self.state = CAPTURE
        self.seg.reset(timeout=5.0)            # just like "Hey Stella": what he says next is the command
        self.events.put(("clap", 2))
        return True

    def _process_frame(self, frame: np.ndarray) -> None:
        with self._lock:
            state = self.state
            if self.clap is not None and not self.muted and self._clap(frame, state):
                return
            if state == WAITING or (self.muted and state in (IDLE, SPEAKING)):
                return

            if state == SPEAKING:
                self._listen_while_speaking(frame)
                return

            if state == IDLE and self.wake is not None:
                score = self.wake.feed(frame)
                if score >= self.wake_threshold:
                    self.wake.reset()
                    self._near_peak = 0.0
                    self.state = CAPTURE
                    self.seg.reset(timeout=5.0)
                    self.events.put(("wake", score))
                elif self.near_threshold is not None:
                    if score >= self.near_threshold:
                        self._near_peak = max(self._near_peak, score)
                    elif self._near_peak > 0:          # the attempt ended without waking
                        self.events.put(("near", self._near_peak))
                        self._near_peak = 0.0
                return

            result = self.seg.feed(frame)
            if result is None:
                return
            kind, audio = result
            if kind == "early":   # still recording; the main loop can start transcribing this much
                self.events.put(("early", audio))
                return
            self.state = WAITING  # main loop decides what happens next
            if kind == "timeout":
                self.events.put(("timeout", None))
            elif state == IDLE:
                self.events.put(("segment", audio))
            else:
                self.events.put(("command", audio))

    def _listen_while_speaking(self, frame: np.ndarray) -> None:
        """One 32 ms frame while she talks (the lock is held). Cuts in on the wake word, or on enough
        speech in the last few frames."""
        if self.wake is not None:
            score = self.wake.feed(frame)
            if score >= self.wake_threshold:
                self.wake.reset()
                self.state = CAPTURE
                self.seg.reset(timeout=5.0)        # "Hey Stella": what he says next is the command
                self._barged("wake")
                return
        rule = self.rule()
        p = self.seg.vad(frame)
        self._recent.append((frame, p))
        if rule is None:
            return
        recent = list(self._recent)[-rule.window:]
        hot = sum(1 for _, q in recent if q >= rule.threshold)
        if hot < rule.hot:
            return
        # He's talking. Start the recording from the beginning of what he said, not from now,
        # so his first words aren't lost.
        start = next(i for i, (_, q) in enumerate(recent) if q >= rule.threshold)
        lead = list(self._recent)[: len(self._recent) - len(recent) + start]
        self.state = CAPTURE
        self.seg.reset(timeout=4.0)                # if it was nothing after all, a timeout comes back
        self.seg.speaking = True
        self.seg._seg = [f for f, _ in lead[-6:]] + [f for f, _ in recent[start:]]
        self.seg.speech_frames = hot
        self.seg.quiet = 0.0
        self._barged("voice")

    def _barged(self, how: str) -> None:
        self._recent.clear()
        self.events.put(("barge", how))
        cb = self.on_barge
        if cb is not None:
            try:
                cb(how)
            except Exception as e:
                print(f"\n[barge-in] {e}")

