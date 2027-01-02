"""The setup puts the PyTorch that uses the graphics card on a PC with an Nvidia one (installer/setup-steps.ps1)."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

STEPS = Path(__file__).resolve().parent.parent / "installer" / "setup-steps.ps1"


def _text() -> str:
    return STEPS.read_text(encoding="utf-8-sig")


def _find_nvidia() -> str:
    return re.search(r"^function Find-Nvidia \{.*?^\}", _text(), re.S | re.M).group(0)


def test_the_graphics_card_is_only_looked_for_one_way():
    """A plain Get-Command misses nvidia-smi from the setup, which is a 32-bit program."""
    assert "Sysnative" in _find_nvidia()
    assert "nvidia-smi" not in re.sub(r"(?m)#.*$", "", _text().replace(_find_nvidia(), ""))


def test_a_slow_pytorch_is_swapped_when_the_setup_runs_again():
    packages = _text().split('"packages" {', 1)[1].split('"brain" {', 1)[0]
    assert packages.index("torch.version.cuda") < packages.index('"uninstall"') < packages.index("whl/cu128")


@pytest.mark.skipif(os.name != "nt" or not shutil.which("nvidia-smi"), reason="needs Windows and an Nvidia card")
def test_the_card_is_found_from_a_32_bit_program_too():
    shell = Path(os.environ["windir"]) / "SysWOW64" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    if not shell.exists():
        pytest.skip("no 32-bit PowerShell")
    r = subprocess.run([str(shell), "-NoProfile", "-Command", _find_nvidia() + "\n[Environment]::Is64BitProcess; Find-Nvidia"],
                       capture_output=True, text=True, timeout=60)
    assert r.stdout.split()[0] == "False" and r.stdout.strip().lower().endswith("nvidia-smi.exe"), r.stdout + r.stderr
