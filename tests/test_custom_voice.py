"""Her own voice: tts.custom_voice, clip checks and tidying, and scripts/make_voice.py.

No real voices or mic: clips are made-up tones and noise, the mic and Kokoro are faked.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import make_voice  # noqa: E402
from stella import voiceclip, voices  # noqa: E402

SR = 24000


def talking(seconds=10.0, sr=SR, level=0.3, gaps=True, seed=0):
    """Something voice-shaped: a wobbling tone in syllable-ish bursts, with short pauses."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    audio = level * np.sin(2 * np.pi * (180 + 40 * np.sin(2 * np.pi * 3 * t)) * t)
    if gaps:
        audio *= (np.sin(2 * np.pi * 2.5 * t) > -0.6)
    return (audio + rng.normal(0, 0.002, len(t))).astype(np.float32)


def silence(seconds, sr=SR):
    return np.zeros(int(seconds * sr), dtype=np.float32)


# ---------- checking a clip ----------

def test_good_clip_has_no_problems():
    assert voiceclip.check_clip(talking(10), SR) == []


@pytest.mark.parametrize("audio, sr, word", [
    (talking(2), SR, "too short"),
    (talking(40), SR, "long"),
    (silence(10), SR, "silent"),
    (talking(10, level=0.005), SR, "quiet"),
    (np.clip(talking(10, level=3.0), -1, 1), SR, "clipped"),
    (talking(10, sr=8000), 8000, "sample rate"),
    (np.concatenate([talking(2), silence(10)]), SR, "mostly silence"),
])
def test_bad_clips_are_explained(audio, sr, word):
    problems = voiceclip.check_clip(audio, sr)
    assert any(word in p for p in problems), problems


def test_noisy_background_is_flagged():
    rng = np.random.default_rng(1)
    noisy = talking(10) + rng.normal(0, 0.08, int(10 * SR)).astype(np.float32)
    assert any("noisy" in p for p in voiceclip.check_clip(noisy, SR))


# ---------- tidying a clip ----------

def test_prepare_trims_silence_normalizes_and_resamples():
    raw = np.concatenate([silence(2, 48000), talking(9, sr=48000, level=0.05), silence(3, 48000)])
    clean = voiceclip.prepare_clip(raw, 48000)
    seconds = len(clean) / voiceclip.CLIP_RATE
    assert 9.0 <= seconds <= 9.6                       # the long silences at each end are gone
    assert 0.85 <= float(np.max(np.abs(clean))) <= 0.9  # loud and even, never clipped
    assert voiceclip.check_clip(clean, voiceclip.CLIP_RATE) == []


def test_prepare_caps_the_length_at_a_pause():
    clean = voiceclip.prepare_clip(talking(40), SR, max_seconds=15)
    assert 12.0 <= len(clean) / voiceclip.CLIP_RATE <= 15.0


def test_stereo_clip_is_mixed_down():
    left = talking(8)
    clean = voiceclip.prepare_clip(np.stack([left, left], axis=1), SR)
    assert clean.ndim == 1


def test_load_save_round_trip_and_flac(tmp_path):
    path = voiceclip.save_clip(talking(9), tmp_path / "v.wav")
    audio, sr = voiceclip.load_clip(path)
    assert sr == SR and abs(len(audio) / sr - 9) < 0.01
    import soundfile as sf
    sf.write(str(tmp_path / "v.flac"), talking(9), SR)
    info, problems = voiceclip.describe(tmp_path / "v.flac")
    assert info.startswith("9.0 s") and problems == []
    (tmp_path / "junk.wav").write_bytes(b"definitely not audio")
    with pytest.raises(ValueError):
        voiceclip.load_clip(tmp_path / "junk.wav")


# ---------- tts.custom_voice ----------

def test_custom_voice_off_by_default_changes_nothing():
    from stella.config import load_config
    cfg = load_config(ROOT / "config.yaml", local=ROOT / "no-such-local.yaml")
    assert voices.apply_custom_voice(cfg["tts"]) is cfg["tts"]


def test_custom_voice_fills_each_engine(tmp_path):
    clip = voiceclip.save_clip(talking(10), tmp_path / "stella.wav")
    pack = tmp_path / "stella.pt"
    pack.write_bytes(b"fake")
    tts = {"engine": "kokoro", "kokoro": {"voice": "bf_emma", "speed": 1.05},
           "chatterbox": {"voice_clip": "", "port": 8791}, "elevenlabs": {"voice_id": "stock"},
           "custom_voice": {"clip": str(clip), "kokoro_voice": str(pack), "elevenlabs_voice_id": "hers123"}}
    out = voices.apply_custom_voice(tts, say=lambda m: None)
    assert out["chatterbox"] == {"voice_clip": str(clip), "port": 8791}
    assert out["kokoro"] == {"voice": str(pack), "speed": 1.05}
    assert out["elevenlabs"]["voice_id"] == "hers123"
    assert tts["kokoro"]["voice"] == "bf_emma"                     # the original config isn't changed


def test_relative_paths_are_inside_stellaai(monkeypatch, tmp_path):
    (tmp_path / "voices").mkdir()
    voiceclip.save_clip(talking(10), tmp_path / "voices" / "stella.wav")
    monkeypatch.setattr(voices, "ROOT", tmp_path)
    out = voices.apply_custom_voice({"custom_voice": {"clip": "voices/stella.wav"}}, say=lambda m: None)
    assert out["chatterbox"]["voice_clip"] == str(tmp_path / "voices" / "stella.wav")


def test_missing_or_wrong_files_keep_the_stock_voice(tmp_path):
    said = []
    (tmp_path / "notes.txt").write_text("x")
    tts = {"engine": "kokoro", "kokoro": {"voice": "bf_emma"},
           "custom_voice": {"clip": str(tmp_path / "gone.wav"), "kokoro_voice": str(tmp_path / "notes.txt")}}
    out = voices.apply_custom_voice(tts, say=said.append)
    assert out["kokoro"]["voice"] == "bf_emma"
    assert "voice_clip" not in (out.get("chatterbox") or {})
    assert any("can't find" in m for m in said) and any(".pt" in m for m in said)


def test_weak_clip_is_reported_at_boot_for_chatterbox(tmp_path):
    said = []
    clip = voiceclip.save_clip(talking(2), tmp_path / "short.wav")
    voices.apply_custom_voice({"engine": "chatterbox", "custom_voice": {"clip": str(clip)}}, say=said.append)
    assert any("too short" in m for m in said)


def test_make_voice_uses_her_voice(monkeypatch, tmp_path):
    seen = {}

    class FakeKokoro:
        name, direct, phonemes, sample_rate = "kokoro", False, True, 24000

        def __init__(self, cfg):
            seen.update(cfg)

    pack = tmp_path / "stella.pt"
    pack.write_bytes(b"fake")
    monkeypatch.setattr(voices, "KokoroVoice", FakeKokoro)
    voices.make_voice({"engine": "kokoro", "kokoro": {"voice": "bf_emma"},
                       "custom_voice": {"kokoro_voice": str(pack)}}, say=lambda m: None)
    assert seen["voice"] == str(pack)


def test_missing_chatterbox_clip_falls_back_instead_of_going_silent(monkeypatch, tmp_path):
    msgs = []

    class FakeKokoro:
        name, direct, phonemes, sample_rate = "kokoro", False, True, 24000

        def __init__(self, cfg):
            pass

    monkeypatch.setattr(voices, "KokoroVoice", FakeKokoro)
    v = voices.make_voice({"engine": "chatterbox", "chatterbox": {
        "port": 1, "voice_clip": str(tmp_path / "nope.wav"), "python": str(tmp_path / "py")}}, say=msgs.append)
    assert isinstance(v, FakeKokoro)
    assert any("can't find the voice clip" in m for m in msgs)


def test_elevenlabs_voice_id_from_env(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "sk-test")
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "from-env")
    monkeypatch.setattr(voices.ElevenLabsVoice, "_probe", lambda self: None)
    assert voices.ElevenLabsVoice({}).voice_id == "from-env"
    assert voices.ElevenLabsVoice({"voice_id": "from-config"}).voice_id == "from-config"
    monkeypatch.delenv("ELEVENLABS_VOICE_ID")
    with pytest.raises(RuntimeError, match="custom_voice"):
        voices.ElevenLabsVoice({})


# ---------- scripts/make_voice.py ----------

def test_prep_command(tmp_path, capsys):
    import soundfile as sf
    src = tmp_path / "designed.flac"
    sf.write(str(src), np.concatenate([silence(1), talking(10, level=0.1), silence(2)]), 44100)
    out = tmp_path / "stella.wav"
    assert make_voice.main(["prep", str(src), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Looks good to clone" in text and "custom_voice:" in text and "clip:" in text
    audio, sr = voiceclip.load_clip(out)
    assert sr == voiceclip.CLIP_RATE and len(audio) / sr < 11
    assert make_voice.main(["prep", str(out), "--out", str(out)]) == 2     # never overwrites the original


def test_check_command(tmp_path, capsys):
    clip = voiceclip.save_clip(talking(2), tmp_path / "short.wav")
    assert make_voice.main(["check", str(clip)]) == 1
    assert "too short" in capsys.readouterr().out
    assert make_voice.main(["check", str(tmp_path / "missing.wav")]) == 1


def test_record_command_with_a_fake_mic(tmp_path, monkeypatch, capsys):
    class FakeSD:
        def rec(self, n, samplerate, channels, dtype, device):
            self.asked = (n, samplerate, device)
            return np.concatenate([silence(1, samplerate), talking(12, sr=samplerate, level=0.1),
                                   silence(n / samplerate - 13, samplerate)]).reshape(-1, 1)

        def wait(self):
            pass

    fake = FakeSD()
    monkeypatch.setattr(make_voice.time, "sleep", lambda s: None)
    real = make_voice.record_audio
    monkeypatch.setattr(make_voice, "record_audio", lambda seconds, device=None: real(seconds, device, sd=fake))
    out = tmp_path / "stella.wav"
    assert make_voice.main(["record", "--out", str(out), "--seconds", "15", "--yes", "--device", "3"]) == 0
    assert fake.asked == (15 * 48000, 48000, 3)
    assert out.exists() and (tmp_path / "stella.raw.wav").exists()
    assert make_voice.main(["record", "--out", str(out), "--yes"]) == 2     # won't replace without --force
    assert "already exists" in capsys.readouterr().out


def test_blend_mix_parsing():
    assert make_voice.parse_mix(["bf_emma:3", "af_heart:1"]) == [("bf_emma", 0.75), ("af_heart", 0.25)]
    assert make_voice.parse_mix(["bf_emma"]) == [("bf_emma", 1.0)]
    for bad in (["bf_emma:x"], ["bf_emma:0"], [":0.5"], []):
        with pytest.raises(ValueError):
            make_voice.parse_mix(bad)


def test_blend_saves_a_kokoro_voice_file(tmp_path):
    torch = pytest.importorskip("torch")

    class FakePipeline:
        packs = {"bf_emma": torch.ones(4, 1, 8), "af_heart": torch.zeros(4, 1, 8)}

        def load_voice(self, name):
            return self.packs[name]

    out = tmp_path / "stella.pt"
    make_voice.blend([("bf_emma", 0.6), ("af_heart", 0.4)], out, pipeline=FakePipeline())
    saved = torch.load(str(out), weights_only=True)
    assert saved.shape == (4, 1, 8) and torch.allclose(saved, torch.full((4, 1, 8), 0.6))


def test_blend_command_rejects_bad_input(capsys):
    assert make_voice.main(["blend", "bf_emma:-1"]) == 2
    assert make_voice.main(["blend", "bf_emma", "--out", "voices/x.wav"]) == 2
