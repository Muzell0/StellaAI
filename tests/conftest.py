"""Keeps the tests out of your own Stella: on Windows her data folder is %APPDATA%\\Stella, so they get a throwaway one."""

import os
import tempfile

if os.name == "nt":
    _home = tempfile.TemporaryDirectory(prefix="stella-tests-", ignore_cleanup_errors=True)
    os.environ["APPDATA"] = _home.name
