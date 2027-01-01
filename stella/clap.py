"""Clap to wake her (Iron Man 2 style): clap twice, she chimes and listens, just like "Hey Stella".

It listens to the same mic frames the wake word does (no second mic stream) and works in two steps.

1. Is this sound a clap? The audio is looked at in 4 ms slices. Something starts a "maybe" when a
   slice is suddenly much louder than the last few ms and well above the room's usual noise (the
   quietest fifth of the last 2 s). A moment later, once the sound has had 100 ms to play out, it
   gets checked properly:
       crest factor    a clap is one sharp spike: its loudest 4 ms tower over its average
                       loudness across 100 ms. Talking and music are smoother.
       high band       a clap is mostly hiss above 1 kHz. Voices, desk thumps and kick drums
                       live lower down.
       noisiness       a clap is a burst of noise, so its spectrum is ragged but even. A voice
                       or a note is a comb of sharp harmonic peaks.
       decay           a clap is over in a few ms: 50 to 100 ms later the mic is far quieter.
                       Speech and music keep going.

2. Is this a wake? Exactly two claps, 0.15 to 0.8 s apart (configurable), after a short quiet
   spell, then quiet again for a beat. A third clap, or any other sharp sound in the middle of the
   pattern, cancels it, and it stays cancelled until the room has settled down. So a song's drum
   beat, typing, or a round of applause never counts. After a wake there's a short cooldown.

It is deliberately strict: missing a clap is a small annoyance, waking her up for nothing is worse.
It never listens while she's talking or making any sound herself (the listener only arms it when
she's idle and the speaker is silent), and it switches itself off while the room is loud.

Sensitivity (wake.clap_sensitivity): low, medium (default) or high, or any number from 0 (strictest)
to 1 (easiest). It moves every threshold above together.
"""

from __future__ import annotations

import collections

import numpy as np

RATE = 16000
SUB = 64                       # 4 ms slices
SUB_SECONDS = SUB / RATE
FLOOR_SECONDS = 2.0            # the room's noise floor is judged over this much audio
FLOOR_PERCENTILE = 20
WARMUP_SECONDS = 0.5           # need this much audio before the noise floor means anything
EVAL_SAMPLES = 1600            # wait 100 ms after a sound starts before judging it (for the decay check)
KEEP_SAMPLES = 8000            # audio kept for judging (0.5 s)
REFRACTORY_SECONDS = 0.1       # one clap can ripple; don't count it twice
QUIET_BEFORE_SECONDS = 0.4     # the first clap must come out of a quiet spell
MAX_FLOOR_DB = -40.0           # room louder than this (music, a party): claps are off until it calms down
ACTIVITY_RISE_DB = 9.0         # any sound this sudden ...
ACTIVITY_OVER_DB = 12.0        # ... and this far above the floor counts as "something happened"
MIN_FLOOR = 1e-9

SENSITIVITY = {"low": 0.25, "medium": 0.5, "high": 0.75}


def _db(x: float) -> float:
    return 10.0 * np.log10(max(x, 1e-20))


def _lerp(strict: float, easy: float, s: float) -> float:
    return strict + (easy - strict) * s


def parse_sensitivity(value) -> float:
    """low / medium / high, or a number from 0 (strictest) to 1 (easiest). Anything else is medium."""
    if isinstance(value, bool) or value is None:
        return SENSITIVITY["medium"]
    if isinstance(value, str):
        key = value.strip().lower()
        if key in SENSITIVITY:
            return SENSITIVITY[key]
        try:
            value = float(key)
        except ValueError:
            return SENSITIVITY["medium"]
    try:
        return float(min(1.0, max(0.0, float(value))))
    except (TypeError, ValueError):
        return SENSITIVITY["medium"]


class ClapThresholds:
    """What a sound has to pass to count as a clap, for one sensitivity (0 strict ... 1 easy)."""

    def __init__(self, sensitivity: float) -> None:
        s = float(min(1.0, max(0.0, sensitivity)))
        self.sensitivity = s
        self.over_db = _lerp(32.0, 16.0, s)       # how far above the room's noise floor
        self.rise_db = _lerp(18.0, 9.0, s)        # how sudden: jump over the previous few ms
        self.min_peak = _lerp(0.10, 0.02, s)      # loudest sample, on a -1..1 scale
        self.crest = _lerp(3.2, 2.0, s)           # loudest 4 ms / RMS over 100 ms (claps 3 to 4, voices under 2)
        self.high_band = _lerp(0.55, 0.25, s)     # share of energy above 1 kHz
        self.flatness = _lerp(0.35, 0.15, s)      # noise-likeness, 400 Hz to 5 kHz (hiss is about 0.5)
        self.decay_db = _lerp(14.0, 6.0, s)       # how much quieter it is 50 to 100 ms later

    def __repr__(self) -> str:
        return (f"ClapThresholds(s={self.sensitivity:.2f}, over={self.over_db:.1f}dB, rise={self.rise_db:.1f}dB, "
                f"peak>={self.min_peak:.3f}, crest>={self.crest:.2f}, high>={self.high_band:.2f}, "
                f"flat>={self.flatness:.3f}, decay>={self.decay_db:.1f}dB)")


def clap_features(audio: np.ndarray, peak: int) -> dict:
    """Measure the sound whose loudest sample is at index `peak` of `audio` (16 kHz float32).
    Needs about 100 ms of audio after the peak."""
    x = audio
    n = len(x)

    def seg(a: int, b: int) -> np.ndarray:
        return x[max(0, a):min(n, b)].astype(np.float64)

    body = seg(peak - 64, peak + 1536)                       # 100 ms around the hit
    rms = float(np.sqrt(np.mean(body * body))) if len(body) else 0.0
    pk = float(np.max(np.abs(body))) if len(body) else 0.0
    # Crest factor of the loudness envelope: the loudest 4 ms against the whole 100 ms. (Measured
    # on 4 ms slices rather than single samples, so a clap loud enough to clip still scores high.)
    k = len(body) // SUB
    subs = body[: k * SUB].reshape(k, SUB) if k else np.zeros((1, SUB))
    loudest = float(np.sqrt(np.max(np.mean(subs * subs, axis=1))))
    crest = loudest / rms if rms > 0 else 0.0

    head = seg(peak - 16, peak + 144)                        # the first 10 ms
    tail = seg(peak + 800, peak + 1600)                      # 50 to 100 ms later
    e_head = float(np.mean(head * head)) if len(head) else 0.0
    e_tail = float(np.mean(tail * tail)) if len(tail) else e_head
    decay = float(_db(e_head) - _db(e_tail))

    win = seg(peak - 64, peak + 448)                         # 32 ms for the spectrum
    if len(win) < 512:
        win = np.pad(win, (0, 512 - len(win)))
    spec = np.abs(np.fft.rfft(win * np.hanning(512))) ** 2
    freqs = np.fft.rfftfreq(512, 1.0 / RATE)
    total = float(spec[freqs >= 100].sum()) + 1e-20
    high = float(spec[freqs >= 1000].sum()) / total
    # Noise-likeness: flatness of the spectrum once its overall shape is divided out (so a clap
    # cupped toward 1 kHz still counts), over 400 Hz to 5 kHz. Hiss scores about 0.5, a voice or a
    # note (a comb of harmonics) far less.
    smooth = np.convolve(spec, np.ones(9) / 9.0, mode="same") + 1e-20
    band = (freqs >= 400) & (freqs <= 5000)
    band &= smooth > smooth[band].max() * 1e-4          # skip bins that are basically empty
    ratio = spec[band] / smooth[band] + 1e-20
    flatness = float(np.exp(np.mean(np.log(ratio))) / np.mean(ratio)) if ratio.size >= 8 else 0.0
    return {"peak": pk, "crest": crest, "high_band": high, "flatness": flatness, "decay_db": decay}


class ClapDetector:
    """Feed it every mic frame (any length, 16 kHz float32). feed() returns True the moment a double
    clap is confirmed. `armed=False` (she's talking, or busy) still lets it keep track of the room,
    but it won't count claps or wake her."""

    def __init__(self, sensitivity="medium", gap=(0.15, 0.8), cooldown: float = 2.0) -> None:
        self.set_sensitivity(sensitivity)
        lo, hi = float(gap[0]), float(gap[1])
        if not 0.05 <= lo < hi:
            raise ValueError(f"clap gap must be two numbers like [0.15, 0.8], got {gap!r}")
        self.gap_min, self.gap_max = lo, hi
        self.cooldown = float(cooldown)
        self.notes: collections.deque[str] = collections.deque(maxlen=50)   # what it heard, for tuning
        self._energies: collections.deque[float] = collections.deque(maxlen=int(FLOOR_SECONDS / SUB_SECONDS))
        self._pos = 0                       # samples fed so far (never goes back, so the cooldown survives reset())
        self._cooldown_until = -1.0
        self.reset()

    def set_sensitivity(self, sensitivity) -> None:
        self.th = ClapThresholds(parse_sensitivity(sensitivity))

    def reset(self) -> None:
        """Forget the room and any half-heard pattern (the cooldown stays)."""
        self._energies.clear()
        self.floor = MIN_FLOOR
        self._floor_ready = False
        self._buf = np.zeros(0, dtype=np.float32)
        self._buf_start = self._pos         # sample index of self._buf[0]
        self._carry = np.zeros(0, dtype=np.float32)
        self._recent_e: collections.deque[float] = collections.deque([0.0] * 5, maxlen=5)
        self._pending: collections.deque[dict] = collections.deque()
        self._last_onset = -10.0            # last sudden sound found (before judging)
        self._judged_onset = -10.0          # last sudden sound judged
        self._claps: list[float] = []
        self._deadline = 0.0
        self._locked = False
        self._armed_since: float | None = None

    # ------------------------------------------------------------------ feeding

    @property
    def now(self) -> float:
        return self._pos / RATE

    def feed(self, frame: np.ndarray, armed: bool = True) -> bool:
        frame = np.asarray(frame, dtype=np.float32).ravel()
        self._buf = np.concatenate([self._buf, frame])
        if len(self._buf) > KEEP_SAMPLES:
            drop = len(self._buf) - KEEP_SAMPLES
            self._buf = self._buf[drop:]
            self._buf_start += drop
        data = np.concatenate([self._carry, frame])
        n = len(data) // SUB
        self._carry = data[n * SUB:]
        if len(self._energies) >= WARMUP_SECONDS / SUB_SECONDS:
            self.floor = max(MIN_FLOOR, float(np.percentile(self._energies, FLOOR_PERCENTILE)))
            self._floor_ready = True
        if n:
            subs = data[: n * SUB].reshape(n, SUB).astype(np.float64)
            for e in np.mean(subs * subs, axis=1):
                self._slice(float(e))
        if not armed:
            self._armed_since = None
            if self._claps:
                self._claps = []
        elif self._armed_since is None:
            self._armed_since = self.now
        return self._judge(armed)

    def _slice(self, e: float) -> None:
        start = self._pos
        self._pos += SUB
        prev = max(list(self._recent_e)[:4])        # 4 to 20 ms ago (skip the slice right before)
        self._recent_e.append(e)
        self._energies.append(e)
        if not self._floor_ready:
            return
        t = start / RATE
        if t - self._last_onset < REFRACTORY_SECONDS:
            return
        base = max(prev, self.floor)
        rise = _db(e) - _db(base)
        over = _db(e) - _db(self.floor)
        if rise >= ACTIVITY_RISE_DB and over >= ACTIVITY_OVER_DB:
            self._last_onset = t
            self._pending.append({"t": t, "sample": start, "rise": rise, "over": over,
                                  "floor_db": _db(self.floor)})

    # ------------------------------------------------------------------ deciding

    def _judge(self, armed: bool) -> bool:
        """Classify sounds old enough to judge, then move the pattern along, all on a clock that
        runs 100 ms behind (so every sound before that moment has been judged)."""
        woke = False
        while self._pending and self._pending[0]["sample"] + EVAL_SAMPLES <= self._pos:
            cand = self._pending.popleft()
            is_clap, why = self._classify(cand)
            self._event(cand["t"], is_clap, why, armed)
        lag_now = (self._pos - EVAL_SAMPLES) / RATE
        if self._claps and not self._locked:
            if len(self._claps) == 2 and lag_now >= self._deadline:
                self._claps = []
                if armed:
                    self._cooldown_until = lag_now + self.cooldown
                    self.notes.append("double clap: waking her")
                    woke = True
            elif len(self._claps) == 1 and lag_now > self._claps[0] + self.gap_max:
                self._claps = []
                self.notes.append("one clap (clap twice to wake her)")
        if self._locked and lag_now - self._judged_onset > self.gap_max + 0.2:
            self._locked = False            # the room has settled down again
            self._claps = []
        return woke

    def _classify(self, cand: dict) -> tuple[bool, str]:
        th = self.th
        if cand["floor_db"] > MAX_FLOOR_DB:
            return False, f"room too loud ({cand['floor_db']:.0f} dB)"
        if cand["rise"] < th.rise_db:
            return False, f"not sudden enough ({cand['rise']:.0f} < {th.rise_db:.0f} dB)"
        if cand["over"] < th.over_db:
            return False, f"too quiet ({cand['over']:.0f} < {th.over_db:.0f} dB over the room)"
        a = cand["sample"] - self._buf_start
        lo = max(0, a - SUB)
        hi = min(len(self._buf), a + 4 * SUB)
        if hi <= lo:
            return False, "lost"
        peak = lo + int(np.argmax(np.abs(self._buf[lo:hi])))
        f = clap_features(self._buf, peak)
        if f["peak"] < th.min_peak:
            return False, f"too soft (peak {f['peak']:.3f} < {th.min_peak:.3f})"
        if f["crest"] < th.crest:
            return False, f"not spiky enough (crest {f['crest']:.1f} < {th.crest:.1f})"
        if f["high_band"] < th.high_band:
            return False, f"too bassy (high band {f['high_band']:.2f} < {th.high_band:.2f})"
        if f["flatness"] < th.flatness:
            return False, f"too tonal (noisiness {f['flatness']:.3f} < {th.flatness:.3f})"
        if f["decay_db"] < th.decay_db:
            return False, f"rings on (decay {f['decay_db']:.0f} < {th.decay_db:.0f} dB)"
        return True, (f"clap (crest {f['crest']:.1f}, high {f['high_band']:.2f}, "
                      f"noisy {f['flatness']:.2f}, decay {f['decay_db']:.0f} dB)")

    def _event(self, t: float, is_clap: bool, why: str, armed: bool) -> None:
        """One judged sound at time t moves the pattern along. (The wake itself happens in _judge,
        once the quiet after the second clap has passed.)"""
        before, self._judged_onset = self._judged_onset, t
        if is_clap or why.startswith(("not spiky", "too bassy", "too tonal", "rings on", "too soft")):
            self.notes.append(why if is_clap else f"sharp sound, not a clap: {why}")
        if self._locked:
            return
        if not is_clap:
            if self._claps:                 # something else in the middle of the pattern: not a wake
                self._claps = []
                self._locked = True
                self.notes.append(f"pattern broken by another sound: {why}")
            return
        if not armed:
            return
        if t < self._cooldown_until:
            self.notes.append("cooldown: ignoring claps for a moment")
            return
        if not self._claps:
            quiet = t - before
            settled = self._armed_since is not None and t - self._armed_since >= QUIET_BEFORE_SECONDS
            if quiet >= QUIET_BEFORE_SECONDS and settled:
                self._claps = [t]
            else:
                self.notes.append("clap came right after another sound: ignored")
            return
        gap = t - self._claps[-1]
        if len(self._claps) == 1:
            if gap < self.gap_min:
                self._claps = []
                self._locked = True
                self.notes.append(f"claps too close together ({gap:.2f} s)")
            elif gap <= self.gap_max:
                self._claps.append(t)
                self._deadline = t + min(self.gap_max, max(0.3, 1.3 * gap))
            else:
                self._claps = [t] if gap >= QUIET_BEFORE_SECONDS else []
            return
        self._claps = []                    # a third clap: applause or a beat, not a wake
        self._locked = True
        self.notes.append("three or more claps: not a wake")
        return


def _on(value) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "on", "yes", "1")
    return bool(value)


def clap_settings(wcfg: dict) -> dict | None:
    """The clap wake settings from the wake section of config.yaml, or None when it's off (the default)."""
    wcfg = wcfg or {}
    if not _on(wcfg.get("clap", False)):
        return None
    gap = wcfg.get("clap_gap_seconds") or (0.15, 0.8)
    try:
        lo, hi = (float(g) for g in gap)
        if not 0.05 <= lo < hi <= 3.0:
            raise ValueError
    except (TypeError, ValueError):
        print(f"[clap] wake.clap_gap_seconds should be two numbers like [0.15, 0.8], not {gap!r}; using that")
        lo, hi = 0.15, 0.8
    raw = wcfg.get("clap_sensitivity", "medium")
    return {"sensitivity": parse_sensitivity(raw), "label": str(raw).strip().lower() if raw is not None else "medium",
            "gap": (lo, hi), "cooldown": max(0.0, float(wcfg.get("clap_cooldown_seconds", 2.0) or 0.0))}


def make_clap(wcfg: dict) -> ClapDetector | None:
    s = clap_settings(wcfg)
    if s is None:
        return None
    return ClapDetector(s["sensitivity"], gap=s["gap"], cooldown=s["cooldown"])
