"""Is she in the middle of saving something? Her ping's "busy" flag uses this (with her own state), so
whatever started her knows that stopping her right now would lose work.

    with busy.saving():
        write the file

Counts nest and work from any thread. Standard library only.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

_lock = threading.Lock()
_count = 0


@contextmanager
def saving():
    global _count
    with _lock:
        _count += 1
    try:
        yield
    finally:
        with _lock:
            _count -= 1


def active() -> bool:
    return _count > 0


def marks_saving(fn):
    """Decorator: the whole call counts as saving."""
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with saving():
            return fn(*args, **kwargs)
    return wrapper
