"""The boot warning about other programs hogging GPU memory."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.gpucheck import report, running_hogs  # noqa: E402


def test_names_the_culprits_once():
    names = ["explorer.exe", "koboldcpp.exe", "Medal.exe", "MedalEncoder.exe", "wallpaper64.exe", "python.exe"]
    assert running_hogs(names) == ["KoboldCpp (SillyTavern's model)", "Medal (instant replay recording)", "Wallpaper Engine"]
    assert running_hogs(["python.exe", "ollama.exe"]) == []


def test_report_lines():
    said = []
    report(said.append, names=["koboldcpp.exe"], mem=(9000, 12282), ollama_mb=0)
    assert "8.8 of 12.0 GB used by other programs" in said[0] and "(tight!)" in said[0]
    assert "KoboldCpp" in said[1] and "is running" in said[1]
    said.clear()
    report(said.append, names=["python.exe"], mem=(900, 12282), ollama_mb=0)
    assert said == ["[boot] GPU memory: 0.9 of 12.0 GB used by other programs"]


def test_her_own_brain_doesnt_count_as_a_hog():
    said = []
    report(said.append, names=["python.exe"], mem=(7475, 12282), ollama_mb=6450)
    assert said[0].startswith("[boot] GPU memory: 1.0 of 12.0 GB used by other programs (plus 6.3 GB: her brain")
    assert "(tight!)" not in said[0]
