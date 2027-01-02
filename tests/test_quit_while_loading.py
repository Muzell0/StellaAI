"""Closing her (/api/quit) in the minute between her page opening and her ears being ready."""

import threading

import main
from stella import busy


class Voice:
    def __init__(self, breaks=False):
        self.closed, self.breaks = 0, breaks

    def close(self):
        self.closed += 1
        if self.breaks:
            raise RuntimeError("no voice server")


def test_it_closes_her_voice_and_leaves():
    left, voice = [], Voice()
    main.quit_while_loading(voice, leave=left.append)
    assert voice.closed == 1 and left == [0]       # 0: the launcher doesn't start her again


def test_it_leaves_even_when_her_voice_wont_close():
    left = []
    main.quit_while_loading(Voice(breaks=True), leave=left.append)
    assert left == [0]


def test_it_lets_a_save_finish_first():
    left, done = [], threading.Event()
    with busy.saving():
        t = threading.Thread(target=main.quit_while_loading, args=(Voice(), lambda code: (left.append(code), done.set())))
        t.start()
        assert not done.wait(0.3)
    assert done.wait(2) and left == [0]
    t.join(2)
