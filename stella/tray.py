"""Stella's icon by the clock (the system tray), so she can run in the background.

Right-click the icon:
    Open her page          her own app window (or a browser tab, with web.open_as: browser); double-clicking the icon does this too
    Mute mic               she stops listening for her name (typing still works). Click again to unmute
    Show / Hide console    her console window (Windows only)
    Restart                she signs off and starts fresh
    Quit                   she signs off, the same way as saying "goodbye"

Hovering over the icon shows what she's doing: waiting, listening, thinking, talking, or muted.

The icon runs on its own thread, so it never holds up her ears or her voice. Every button only
asks the main loop to do something (through the same queue as the web page), so muting, restarting
and quitting all happen on the main thread, in order, like any other request.

Needs pystray and Pillow (both in requirements.txt). If either is missing, she prints one line at
boot saying how to get them and carries on without the icon. Only pystray and Pillow are imported
lazily here, so this file loads fine (and its tests run) without them.
"""

from __future__ import annotations

import os
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ICON = Path(__file__).resolve().parent.parent / "assets" / "icon" / "stella-tray.png"
INSTALL_HINT = "pip install pystray Pillow"

# What the tooltip says for each state her bus reports (stella/core.py, Stella.state)
STATE_WORDS = {
    "booting": "starting up",
    "idle": "waiting",
    "ready": "waiting",
    "listening": "listening",
    "hearing": "listening",
    "thinking": "thinking",
    "speaking": "talking",
    "offline": "signing off",
}


class TrayUnavailable(Exception):
    """pystray or Pillow can't be used here. The message says how to fix it, in plain words."""


def wanted(cfg: dict | None, no_tray: bool = False, platform: str | None = None) -> bool:
    """Should she show a tray icon? tray.enabled is auto (Windows only), true or false; --no-tray wins."""
    if no_tray:
        return False
    value = (cfg or {}).get("enabled", "auto")
    platform = platform or sys.platform
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("auto", ""):
            return platform == "win32"
        return v in ("true", "yes", "on", "1")
    return bool(value)


def tooltip(name: str, state: str, muted: bool) -> str:
    """'Stella: listening', 'Stella: muted', 'Stella: talking (mic muted)'. Windows cuts tooltips at 127."""
    words = STATE_WORDS.get(state, state or "waiting")
    if muted:
        words = "muted" if words == "waiting" else f"{words} (mic muted)"
    return f"{name}: {words}"[:127]


# ---------------------------------------------------------------------- the console window (Windows)

class ConsoleWindow:
    """Shows and hides the console window she runs in. Does nothing (available is False) off Windows,
    or when there's no console window to find."""

    SW_HIDE, SW_SHOW = 0, 5

    def __init__(self) -> None:
        self._user32 = None
        self._hwnd = 0
        if os.name != "nt":
            return
        try:
            import ctypes
            self._hwnd = int(ctypes.windll.kernel32.GetConsoleWindow() or 0)
            self._user32 = ctypes.windll.user32
        except Exception:  # noqa: BLE001  no console, or ctypes can't reach Windows: just skip it
            self._hwnd, self._user32 = 0, None

    @property
    def available(self) -> bool:
        return bool(self._hwnd and self._user32 is not None)

    def visible(self) -> bool:
        if not self.available:
            return False
        return bool(self._user32.IsWindowVisible(self._hwnd))

    def show(self) -> None:
        if self.available:
            self._user32.ShowWindow(self._hwnd, self.SW_SHOW)

    def hide(self) -> None:
        if self.available:
            self._user32.ShowWindow(self._hwnd, self.SW_HIDE)

    def toggle(self) -> None:
        if self.visible():
            self.hide()
        else:
            self.show()

    def on_close(self, fn: Callable[[], None]) -> bool:
        """Call fn() when the console window is closed with its X (or Windows logs off or shuts down),
        so the tray icon can take itself away instead of lingering until the mouse passes over it.
        Returns False where that can't be watched."""
        if not self.available:
            return False
        try:
            import ctypes
            from ctypes import wintypes

            def handler(event: int) -> bool:
                if event in (2, 5, 6):       # CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT
                    try:
                        fn()
                    except Exception:  # noqa: BLE001
                        pass
                return False                 # let Windows (and Python) carry on closing as usual

            proto = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)
            self._close_handler = proto(handler)      # kept, so it isn't garbage collected
            return bool(ctypes.windll.kernel32.SetConsoleCtrlHandler(self._close_handler, True))
        except Exception:  # noqa: BLE001
            return False


# ---------------------------------------------------------------------- the menu, backend-neutral

@dataclass
class Item:
    """One line of the right-click menu. label, checked, enabled and visible are read each time the
    menu opens, so they can be functions that look at her current state."""
    label: str | Callable[[], str]
    action: Callable[[], None] | None = None
    checked: Callable[[], bool] | None = None
    enabled: Callable[[], bool] | None = None
    visible: Callable[[], bool] | None = None
    default: bool = False        # what double-clicking the icon does

    def text(self) -> str:
        return self.label() if callable(self.label) else self.label


SEPARATOR = Item("-")


class PystrayBackend:
    """The real icon. Only built once pystray and Pillow have imported fine."""

    def __init__(self, pystray, image) -> None:
        self._pystray = pystray
        self._image = image
        self._icon = None
        self._thread: threading.Thread | None = None

    def start(self, name: str, title: str, items: list[Item]) -> None:
        ps = self._pystray

        def wrap(item: Item):
            if item is SEPARATOR:
                return ps.Menu.SEPARATOR

            def run(icon, _menu_item):
                if item.action is not None:
                    item.action()

            return ps.MenuItem(
                lambda _i: item.text(), run, default=item.default,
                checked=(lambda _i: bool(item.checked())) if item.checked else None,
                enabled=(lambda _i: bool(item.enabled())) if item.enabled else True,
                visible=(lambda _i: bool(item.visible())) if item.visible else True)

        self._icon = ps.Icon(name, self._image, title, menu=ps.Menu(*[wrap(i) for i in items]))
        icon = self._icon

        def loop() -> None:
            try:
                icon.run()
            except Exception as e:  # noqa: BLE001  the icon died: she carries on without it
                print(f"\n[tray] the tray icon stopped ({str(e) or type(e).__name__}); {name} keeps running without it.")

        # On Windows the icon's message loop is happy on any thread. Daemon: it never keeps her alive.
        self._thread = threading.Thread(target=loop, daemon=True, name="tray")
        self._thread.start()

    def set_title(self, title: str) -> None:
        if self._icon is not None:
            self._icon.title = title

    def refresh(self) -> None:
        if self._icon is not None:
            self._icon.update_menu()

    def hide(self) -> None:
        """Take the icon off the taskbar right now (the console is closing)."""
        if self._icon is not None:
            self._icon.visible = False

    def stop(self) -> None:
        if self._icon is not None:
            try:
                self._icon.stop()
            except Exception:  # noqa: BLE001  already gone
                pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2.0)


def _icon_image(Image, ImageDraw):
    """Her tray icon from assets/, or a simple gold star-dot on purple if the file is missing."""
    try:
        return Image.open(ICON).convert("RGBA")
    except Exception:  # noqa: BLE001
        img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.ellipse((2, 2, 62, 62), fill=(46, 24, 82, 255))
        d.ellipse((22, 22, 42, 42), fill=(255, 200, 110, 255))
        return img


def load_backend() -> PystrayBackend:
    """The real tray, or TrayUnavailable saying what's missing."""
    if sys.platform == "darwin":
        raise TrayUnavailable("the tray icon isn't supported on macOS yet")
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        raise TrayUnavailable(f"Pillow isn't installed (to get it: {INSTALL_HINT})") from None
    try:
        import pystray
    except ImportError:
        raise TrayUnavailable(f"pystray isn't installed (to get it: {INSTALL_HINT})") from None
    except Exception as e:  # noqa: BLE001  e.g. Linux with no desktop to put an icon on
        raise TrayUnavailable(f"pystray can't start here ({str(e).splitlines()[0] if str(e) else type(e).__name__})") from None
    return PystrayBackend(pystray, _icon_image(Image, ImageDraw))


# ---------------------------------------------------------------------- the tray itself

class Tray:
    """The icon, its menu, and its tooltip. Handlers are plain functions from main.py; a handler left
    as None greys its line out (say, Open her page when the page is off)."""

    def __init__(self, name: str, backend, *, open_page: Callable[[], None] | None = None,
                 toggle_mute: Callable[[], None] | None = None, is_muted: Callable[[], bool] = lambda: False,
                 restart: Callable[[], None] | None = None, quit: Callable[[], None] | None = None,
                 console: ConsoleWindow | None = None) -> None:
        self.name = name
        self.backend = backend
        self.open_page, self.toggle_mute, self.is_muted = open_page, toggle_mute, is_muted
        self.restart, self.quit = restart, quit
        self.console = console if console is not None else ConsoleWindow()
        self.state = "booting"
        self.muted = False
        self._title = ""
        self._lock = threading.Lock()
        self._leaving = False

    # ---- the menu
    def items(self) -> list[Item]:
        con = self.console
        return [
            Item("Open her page", self._open, enabled=lambda: self.open_page is not None, default=True),
            Item("Mute mic", self._mute, checked=lambda: self.is_muted(),
                 enabled=lambda: self.toggle_mute is not None and not self._leaving),
            SEPARATOR,
            Item(lambda: "Hide console" if con.visible() else "Show console", self._console,
                 visible=lambda: con.available),
            SEPARATOR,
            Item("Restart", self._restart, enabled=lambda: self.restart is not None and not self._leaving),
            Item("Quit", self._quit, enabled=lambda: self.quit is not None and not self._leaving),
        ]

    def _open(self) -> None:
        if self.open_page is not None:
            self.open_page()

    def _mute(self) -> None:
        if self.toggle_mute is not None and not self._leaving:
            self.toggle_mute()

    def _console(self) -> None:
        self.console.toggle()
        self._refresh()

    def _refresh(self) -> None:
        """Redraw the menu (labels and check marks). Never worth an error: a click must still count."""
        try:
            self.backend.refresh()
        except Exception:  # noqa: BLE001
            pass

    def _restart(self) -> None:
        if self.restart is not None and self._begin_leaving():
            self.restart()

    def _quit(self) -> None:
        if self.quit is not None and self._begin_leaving():
            self.quit()

    def _begin_leaving(self) -> bool:
        """Quit and Restart only count once (a double click mustn't queue two sign-offs)."""
        with self._lock:
            if self._leaving:
                return False
            self._leaving = True
        self._refresh()
        return True

    # ---- the tooltip
    def on_event(self, event: dict) -> None:
        """Her bus calls this for everything she does (stella/web.py, Bus.watch). Only state and mute
        changes touch the tooltip, and only when its text actually changes."""
        kind = event.get("type")
        if kind == "state":
            self.state = str(event.get("state") or self.state)
        elif kind == "mute":
            self.muted = bool(event.get("on"))
        else:
            return
        self._update_title()

    def title(self) -> str:
        return tooltip(self.name, self.state, self.muted)

    def _update_title(self) -> None:
        text = self.title()
        with self._lock:
            if text == self._title:
                return
            self._title = text
        try:
            self.backend.set_title(text)
        except Exception:  # noqa: BLE001  a tooltip is never worth an error
            pass

    # ---- life
    def start(self) -> None:
        self._title = self.title()
        self.backend.start(self.name, self._title, self.items())
        watch_close = getattr(self.console, "on_close", None)
        if watch_close is not None and hasattr(self.backend, "hide"):
            watch_close(self.backend.hide)   # closing the console with its X takes the icon away too

    def stop(self, show_console: bool = False) -> None:
        """Take the icon away. show_console brings her console back first (after a crash, say, so a
        hidden window can't hide the error)."""
        if show_console:
            self.console.show()
        try:
            self.backend.stop()
        except Exception:  # noqa: BLE001
            pass


def start(cfg: dict | None, *, name: str, no_tray: bool = False, backend=None, log=print, **handlers) -> Tray | None:
    """Start the tray if it's wanted and can run, else None. Prints one [boot] line either way, and
    never raises: without the tray she works exactly as before."""
    cfg = cfg or {}
    if not wanted(cfg, no_tray):
        return None
    try:
        tray = Tray(name, backend if backend is not None else load_backend(), **handlers)
        tray.start()
    except TrayUnavailable as e:
        log(f"[boot] tray icon: off, {e}")
        return None
    except Exception as e:  # noqa: BLE001  a broken tray must never stop her booting
        log(f"[boot] tray icon: off, it couldn't start ({e})")
        return None
    hidden = False
    if cfg.get("hide_console") and tray.console.available:
        tray.console.hide()
        hidden = True
    log("[boot] tray icon: on (right-click it to open her page, mute the mic, restart or quit"
        + ("; her console is hidden, the icon can show it" if hidden else "") + ")")
    return tray
