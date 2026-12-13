# Keychain remote (ESP32)

A one-button remote for Stella that fits on a keychain. **Click** to wake her, **hold** to talk (she sends what you said the moment you let go), **double-click** to make her stop. It talks to her over your home Wi-Fi, so it works anywhere in the house her PC's mic can still hear you. (Streaming audio from the keychain's own mic is a later upgrade; for now the PC does the listening.)

## Parts (starter tier)

| Part | Why | About |
|---|---|---|
| Seeed Studio XIAO ESP32S3 (or the Sense version, which adds a mic and camera for later) | thumb-sized, Wi-Fi, battery charger built in | $8 to $14 |
| A 6 mm tactile button (or any momentary button) | the button | under $1 |
| Small LiPo, 3.7 V, 100 to 400 mAh (optional) | runs it off the cable; it charges over USB-C | $5 |
| A keychain case, 3D-printed or a small project box | | |

Any ESP32 board works if you change `BUTTON_PIN` and `LED_PIN` at the top of the sketch (the button must be on an RTC-capable pin for deep sleep).

## Wiring

```
  XIAO ESP32S3
  D1 (GPIO 2) ──── button ──── GND
```

No resistor: the sketch turns on the chip's internal pull-up. For a battery, solder it to the BAT+ / BAT- pads on the back. The built-in orange LED blinks once when Stella got a press, three times when she didn't.

## 1. Turn on the remote in Stella (on the PC)

```powershell
python scripts/remote_token.py
```

Copy the token it prints. In `config.local.yaml`:

```yaml
remote:
  enabled: true
  host: 0.0.0.0        # so the ESP32 can reach her over Wi-Fi. She still refuses anything that isn't your home network.
  port: 8770
  token: <the token>
```

Restart Stella (hands-free mode; the remote is off with `--text` or `--ptt`). The boot log says `[boot] remote: listening on port 8770`.

**Windows firewall:** the first time, Windows may ask whether Python can use the network. Allow it on **private** networks only. Or add the rule yourself (PowerShell as admin):

```powershell
New-NetFirewallRule -DisplayName "Stella remote" -Direction Inbound -Protocol TCP -LocalPort 8770 -Profile Private -Action Allow
```

Make sure Windows calls your home Wi-Fi a *Private* network (Settings > Network > Wi-Fi > your network). Never forward port 8770 on your router: the remote is LAN only on purpose.

**Test it from the PC before flashing anything:**

```powershell
curl.exe -X POST -H "Authorization: Bearer <the token>" http://127.0.0.1:8770/remote/wake
```

You should hear the chime and get `{"ok": true, ...}`. A 401 means the token doesn't match.

## 2. Flash the ESP32

1. Install the [Arduino IDE](https://www.arduino.cc/en/software). In **Boards Manager**, install **esp32 by Espressif Systems**.
2. Open `hardware/esp32_remote/esp32_remote.ino`. Pick the board **XIAO_ESP32S3** and its port.
3. Copy `secrets.example.h` to `secrets.h` (same folder) and fill in your Wi-Fi name and password (2.4 GHz), your PC's address (run `ipconfig` and use the IPv4 Address, like `192.168.1.50`), the port, and the token. `secrets.h` is gitignored.
4. Upload. Open the Serial Monitor at 115200 baud: two blinks means it's on Wi-Fi, and each press prints what Stella answered.

Tip: give the PC a fixed address in your router (a "DHCP reservation"), so `STELLA_HOST` never goes stale.

## Using it

| Do this | She does |
|---|---|
| Click | Chime, listens for up to 10 seconds (like "Hey Stella") |
| Hold, talk, let go | Listens the whole time you hold (pauses don't cut you off), answers when you let go |
| Double-click | Stops talking or listening, back to waiting |
| Click or hold while she's talking | She stops mid-sentence and listens to you |

After 5 minutes without a press it goes into deep sleep (`SLEEP_AFTER_MS`). The press that wakes it still counts; it just takes a second or two longer while Wi-Fi reconnects.

## Troubleshooting

| LED / Serial says | Fix |
|---|---|
| 3 blinks, `no Wi-Fi` | Wrong Wi-Fi name or password, or a 5 GHz-only network |
| 3 blinks, `-1` | It can't reach the PC: check `STELLA_HOST`, that Stella is running with the remote on, `host: 0.0.0.0`, and the firewall rule |
| 3 blinks, `401` | The token in `secrets.h` doesn't match `remote.token` |
| 3 blinks, `403` | The ESP32's address isn't a home-network address (guest Wi-Fi or a VPN in between?) |
| 3 blinks, `429` | Too many wrong tokens: fix the token, wait a minute |

## Security notes

- The token is made on your PC by `scripts/remote_token.py` and lives only in `config.local.yaml` (or `STELLA_REMOTE_TOKEN`) and `secrets.h`. Both are gitignored. Made a new token? Update both and re-flash.
- All the remote can do is wake, listen, and stop. It can't read anything, type to her, or run tools.
- Plain HTTP on your own Wi-Fi: someone already on your network who sniffs traffic could copy the token and wake her. That's the trade for a tiny, cheap remote; don't use it on shared or public Wi-Fi.
