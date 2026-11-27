"""Media keys: play/pause, skip, volume. Works with Spotify, YouTube, basically anything,
because it presses the same media keys a keyboard has."""

from __future__ import annotations

import sys
import time

from . import tool

VK = {
    "play_pause": 0xB3,
    "next": 0xB0,
    "previous": 0xB1,
    "stop": 0xB2,
    "volume_up": 0xAF,
    "volume_down": 0xAE,
    "mute": 0xAD,
}
KEYUP = 0x0002
STEP_PERCENT = 2  # each Windows volume key press moves the volume about 2%


def press(vk: int, times: int = 1) -> None:
    import ctypes

    user32 = ctypes.windll.user32
    for _ in range(times):
        user32.keybd_event(vk, 0, 0, 0)
        user32.keybd_event(vk, 0, KEYUP, 0)
        time.sleep(0.01)


@tool(
    "media_control",
    "Control music and video playback or the PC's volume: play or pause, next track, previous "
    "track, stop, volume up, volume down, or mute (mute toggles).",
    {
        "action": {"type": "string",
                   "enum": ["play_pause", "next", "previous", "stop", "volume_up", "volume_down", "mute"]},
        "percent": {"type": "number",
                    "description": "For volume up or down: how much to change it, in percent. Default 10."},
    },
    required=["action"],
)
def media_control(ctx, action: str, percent: float = 10) -> str:
    if sys.platform != "win32":
        return "error: media control only works on Windows right now"
    vk = VK.get(action)
    if vk is None:
        return f"error: unknown action '{action}'"
    times = 1
    if action in ("volume_up", "volume_down"):
        times = max(1, min(50, round(float(percent or 10) / STEP_PERCENT)))
    press(vk, times)
    done = {
        "play_pause": "Toggled play/pause.",
        "next": "Skipped to the next track.",
        "previous": "Went back a track.",
        "stop": "Stopped playback.",
        "mute": "Toggled mute.",
        "volume_up": f"Turned the volume up about {times * STEP_PERCENT}%.",
        "volume_down": f"Turned the volume down about {times * STEP_PERCENT}%.",
    }
    return done[action]
