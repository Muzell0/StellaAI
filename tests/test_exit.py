"""Shutdown phrases follow whatever name is set in config.yaml."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.core import is_exit  # noqa: E402


def test_plain_exit_words():
    assert is_exit("Goodbye.", "Stella")
    assert is_exit("shut down", "Stella")


def test_with_name():
    assert is_exit("Goodbye Stella!", "Stella")
    assert is_exit("Stella, shut down.", "Stella")
    assert is_exit("bye stella", "Stella")


def test_normal_sentences_dont_exit():
    assert not is_exit("Stella, say goodbye to my friend", "Stella")
    assert not is_exit("how do I exit vim", "Stella")


def test_old_name_no_longer_works():
    assert not is_exit("goodbye eve", "Stella")


def test_sign_offs():
    import random
    from stella import core
    rng = random.Random(1)
    late = {core.pick_sign_off("Angelo", 23, rng) for _ in range(40)}
    assert all("Angelo" in s for s in late)                     # late night: tells you to sleep
    day = {core.pick_sign_off("Angelo", 15, rng) for _ in range(40)}
    assert day <= set(core.SIGN_OFFS) and len(day) > 1           # daytime: varies
    assert core.pick_sign_off("", 2, rng) in core.SIGN_OFFS      # no name: no "{user}" left over
