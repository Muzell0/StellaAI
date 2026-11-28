"""The video transcriber's plumbing (titles, ordering, error handling). No Whisper needed."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import transcribe_videos as tv  # noqa: E402


def test_titles_drop_hashtags_and_ids():
    name = "005 - Thanks for the passive feedback #lewlater #marvel #ironman #programmi... [7089892169418280197].mp4"
    assert tv.pretty_title(name) == "005 - Thanks for the passive feedback"


def test_document_in_order_and_survives_a_bad_file(tmp_path):
    for n in ["002 - b [123456789].mp4", "001 - a [123456789].mp4", "notes.txt", "003 - c.mp4"]:
        (tmp_path / n).write_bytes(b"x")
    vids = tv.find_videos(tmp_path)
    assert [v.name[:3] for v in vids] == ["001", "002", "003"]

    def fake(path):
        if path.name.startswith("002"):
            raise RuntimeError("corrupt")
        return f"speech in {path.name[:3]}"

    doc = tv.transcribe_all(vids, fake, "Test")
    assert doc.index("## 001 - a") < doc.index("## 002 - b") < doc.index("## 003 - c")
    assert "speech in 001" in doc and "couldn't transcribe: corrupt" in doc
