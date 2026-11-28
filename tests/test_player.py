"""Gapless playback and natural pauses. Simulates the sound card, so no audio device needed."""

import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import stella.player as player  # noqa: E402
import stella.speak as speak  # noqa: E402
import stella.voices as voices  # noqa: E402
from stella.player import AudioOut, pause_after, trim_silence  # noqa: E402

SR = 1000  # tiny fake sample rate keeps the math easy: 1 sample = 1 ms


def test_trim_silence_cuts_edges_but_keeps_a_little():
    clip = np.concatenate([np.zeros(300), np.ones(100) * 0.5, np.zeros(400)]).astype(np.float32)
    out = trim_silence(clip, SR, keep=0.02)
    assert len(out) == 100 + 20 + 20


def test_trim_silence_leaves_all_quiet_clip_alone():
    clip = np.zeros(50, dtype=np.float32)
    assert len(trim_silence(clip, SR)) == 50


def test_pause_matches_punctuation():
    assert pause_after("It can't escape.", 0.22, 0.10, 0.02) == 0.22
    assert pause_after('She said "wow!"', 0.22, 0.10, 0.02) == 0.22
    assert pause_after("Here's a wild one,", 0.22, 0.10, 0.02) == 0.10
    assert pause_after("Black holes are regions in space", 0.22, 0.10, 0.02) == 0.02


def test_audio_out_plays_back_to_back_with_no_gaps():
    out = AudioOut(SR)
    out.play(np.ones(30, dtype=np.float32))
    out.play(np.ones(30, dtype=np.float32) * 2)
    assert not out.is_idle()
    a = out._fill(25)
    b = out._fill(25)
    c = out._fill(25)
    got = np.concatenate([a, b, c])
    # 30 ones, then 30 twos, immediately after, then silence. No zeros in between.
    assert np.all(got[:30] == 1)
    assert np.all(got[30:60] == 2)
    assert np.all(got[60:] == 0)
    assert out.is_idle()


def test_audio_out_resamples_when_device_needs_another_rate():
    out = AudioOut(24000)
    out.rate = 48000  # pretend the device only takes 48k
    out.play(np.ones(100, dtype=np.float32))
    assert len(out._chunks[0]) == 200


class FakeKokoro:
    """Returns 50 ms of 'speech' wrapped in 100 ms of silence on both sides, like Kokoro does."""
    direct = False
    sample_rate = SR

    def __init__(self, cfg):
        pass

    def synth(self, text):
        return np.concatenate([np.zeros(100), np.ones(50) * 0.5, np.zeros(100)]).astype(np.float32)


def test_speaker_trims_and_adds_natural_pauses(monkeypatch):
    monkeypatch.setattr(voices, "KokoroVoice", FakeKokoro)
    monkeypatch.setattr(player.AudioOut, "start", lambda self: None)
    monkeypatch.setattr(player.AudioOut, "wait", lambda self: self._idle.wait())

    s = speak.Speaker({"engine": "kokoro", "pauses": {"sentence": 0.2, "comma": 0.1, "split": 0.0}}, {})
    played = []

    def sound_card():  # pulls audio like a real device callback would
        while True:
            played.append(s._out._fill(10))
            time.sleep(0.001)

    s.say("Black holes are regions in space")   # split: no pause
    s.say("where light can't escape.")          # sentence: 0.2 s pause
    while s._out.is_idle():                      # start the "sound card" once audio is queued,
        time.sleep(0.001)                        # so we measure from the first real sample
    threading.Thread(target=sound_card, daemon=True).start()
    s.wait()

    audio = np.concatenate(played)
    loud = np.flatnonzero(audio > 0)
    first_start = loud[0]
    # Each chunk: 20 ms kept silence + 50 ms speech + 20 ms kept silence (Kokoro's 100 ms trimmed).
    # Chunk 1 ends with a split (0 s pause), so chunk 2's speech starts 20 + 20 ms after chunk 1's ends.
    gaps = np.flatnonzero(np.diff(loud) > 1)
    assert len(gaps) == 1
    silence_between = loud[gaps[0] + 1] - loud[gaps[0]] - 1
    assert silence_between == 40  # 20 ms trailing keep + 20 ms leading keep, nothing else
    assert first_start == 20       # no 100 ms Kokoro lead-in, no lead_in padding


def test_speaker_prepares_text_for_each_voice(monkeypatch):
    said = []

    class TagVoice:
        name, direct, phonemes, sample_rate = "chatterbox", True, False, 24000
        tags = frozenset({"laugh", "sigh"})

        def speak(self, text):
            said.append(text)

    monkeypatch.setattr(voices, "_build", lambda engine, cfg: TagVoice())
    s = speak.Speaker({"engine": "chatterbox"}, {})
    assert s.tags == {"laugh", "sigh"}
    s.say("It's 11:31 PM. *laughs* Go to bed.")
    s.wait()
    assert said == ["It's eleven thirty-one PM. [laugh] Go to bed."]
