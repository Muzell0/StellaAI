"""Transcribe a folder (or a zip) of videos into one readable document, using Stella's own Whisper.

    python scripts/transcribe_videos.py "C:\\Users\\you\\Downloads\\some videos.zip"
    python scripts/transcribe_videos.py "C:\\Users\\you\\Downloads\\some folder"

Writes transcripts/<name>.md in her data folder: every video's title (from its filename) and what's said in it,
in order. Handy for learning from videos you save: hand the transcript to Stella (or to Claude).
Uses the Whisper model and device from your config (GPU if you have one). Videos are only read.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from stella.paths import current as data_folder  # noqa: E402  (her data folder: %APPDATA%\Stella on Windows)

VIDEO = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".mp3", ".m4a", ".wav"}


def pretty_title(name: str) -> str:
    """'005 - Thanks for the feedback #marvel #ai [7089...].mp4' -> '005 - Thanks for the feedback'."""
    t = Path(name).stem
    t = re.sub(r"\s*\[\d{6,}\]\s*$", "", t)          # TikTok id
    t = re.sub(r"\s*#\S+", "", t)                      # hashtags
    t = re.sub(r"\s*\.\.\.\s*$", "", t)
    return re.sub(r"\s+", " ", t).strip(" -") or Path(name).stem


def find_videos(folder: Path) -> list[Path]:
    return sorted((p for p in folder.rglob("*") if p.suffix.lower() in VIDEO and p.is_file()),
                  key=lambda p: p.name.lower())


def transcribe_all(videos: list[Path], transcribe, title: str) -> str:
    """transcribe(path) -> text. Returns the markdown document."""
    out = [f"# {title}\n", f"{len(videos)} videos, transcribed {time.strftime('%Y-%m-%d')}.\n"]
    for i, v in enumerate(videos, 1):
        print(f"  [{i}/{len(videos)}] ...", end="\r", flush=True)
        t0 = time.perf_counter()
        try:
            text = transcribe(v).strip()
        except Exception as e:  # a broken file shouldn't stop the rest
            text = f"(couldn't transcribe: {e})"
        print(f"  [{i}/{len(videos)}] {time.perf_counter() - t0:4.1f}s  {pretty_title(v.name)[:70]}", flush=True)
        out.append(f"\n## {pretty_title(v.name)}\n\n{text or '(no speech)'}\n")
    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Transcribe a folder or zip of videos")
    ap.add_argument("source", help="a folder of videos, or a .zip of them")
    ap.add_argument("--model", default=None, help="Whisper model (default: stt.model from config)")
    a = ap.parse_args()

    src = Path(a.source)
    if not src.exists():
        print(f"Not found: {src}")
        return 1
    import stella.quiet  # noqa: F401
    from stella.config import load_config
    from stella.stt import Transcriber

    cfg = load_config()
    stt = cfg.get("stt", {}) or {}
    if a.model:
        stt = {**stt, "model": a.model}
    tmp = None
    try:
        if src.suffix.lower() == ".zip":
            tmp = Path(tempfile.mkdtemp(prefix="stella_videos_"))
            print(f"Unzipping {src.name}...")
            with zipfile.ZipFile(src) as z:
                z.extractall(tmp)
            folder = tmp
        else:
            folder = src
        videos = find_videos(folder)
        if not videos:
            print("No videos found.")
            return 1
        print(f"Loading Whisper '{stt.get('model', 'small.en')}'...")
        # Load it exactly the way Stella's ears do: on Windows that order matters (CUDA libraries
        # have to be loaded first, or the GPU can hang on the first real transcription).
        ears = Transcriber(stt)
        model, language = ears.model, ears.language
        print(f"  running on {ears.device} ({ears.compute_type})")

        def transcribe(path: Path) -> str:
            segments, _ = model.transcribe(str(path), language=language, beam_size=5, vad_filter=True,
                                           condition_on_previous_text=False)
            return " ".join(s.text.strip() for s in segments)

        print(f"Transcribing {len(videos)} videos...")
        doc = transcribe_all(videos, transcribe, src.stem)
        out_dir = data_folder() / "transcripts"
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{src.stem}.md"
        out.write_text(doc, encoding="utf-8")
        print(f"\nDone: {out}")
        return 0
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
