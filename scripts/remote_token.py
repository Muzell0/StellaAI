"""Make a token for the keychain remote (stella/remote.py). Run it on your own PC:

    python scripts/remote_token.py

It prints a fresh random token. Put the same token in two places, and nowhere else:
  1. config.local.yaml (gitignored), under remote.token
  2. hardware/esp32_remote/secrets.h (gitignored), as STELLA_TOKEN

Anyone with the token who is on your Wi-Fi can wake or stop Stella, so don't share it or commit it.
Made a new one? Update both places and re-flash the remote.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.remote import make_token  # noqa: E402


def main() -> int:
    token = make_token()
    print(f"""
Your new remote token:

    {token}

1. In config.local.yaml:

    remote:
      enabled: true
      host: 0.0.0.0          # so the ESP32 on your Wi-Fi can reach her (LAN only)
      token: {token}

2. In hardware/esp32_remote/secrets.h:

    #define STELLA_TOKEN "{token}"

Keep it out of anything you push or share.
""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
