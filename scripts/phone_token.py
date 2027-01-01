"""Phone access over Tailscale: make the key, or print the link that pairs your phone.

    python scripts/phone_token.py          make a new key (and the lines for config.local.yaml)
    python scripts/phone_token.py --link   print the pairing link for the key you already set

The key lives in config.local.yaml (gitignored) as web.phone_token, or in the STELLA_PHONE_TOKEN
environment variable (.env). Only devices on your Tailscale network can use it, and only once each:
the link pairs the phone, then the key disappears from its address bar.

Anyone with the key AND a device on your Tailscale network can read and type to Stella, so don't
share it. Made a new one? Every paired phone is signed out; pair them again with --link.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stella.remote import make_token  # noqa: E402
from stella.standard import DEFAULT_PORT  # noqa: E402
from stella.web import PhoneError, phone_addresses, phone_settings  # noqa: E402


def new_key() -> int:
    token = make_token()
    print(f"""
Your new phone key:

    {token}

1. In config.local.yaml (add to the web: section if you already have one):

    web:
      phone_access: true
      phone_token: {token}

2. Restart Stella. Then get the link for your phone:

    python scripts/phone_token.py --link

Keep it out of anything you push or share.
""")
    return 0


def pairing_link(config: str | None = None) -> int:
    from stella.config import load_config

    cfg = load_config(config)
    web = dict(cfg.get("web") or {})
    on = bool(web.get("phone_access", False))
    web["phone_access"] = True            # read the key even if phone access is still off
    try:
        settings = phone_settings(web)
    except PhoneError as e:
        print(f"No phone key yet: {e}.")
        return 1
    token = settings["token"]
    port = int(web.get("port", DEFAULT_PORT) or DEFAULT_PORT)
    urls = phone_addresses(port)
    print()
    if not on:
        print("Heads up: web.phone_access is still false in config.local.yaml. Set it to true and restart her.\n")
    if urls:
        print("On your phone (with Tailscale on), open this once to pair it:\n")
        print(f"    {urls[0]}/?key={token}\n")
        if len(urls) > 1:
            print("If that name doesn't load, try:")
            for url in urls[1:]:
                print(f"    {url}/?key={token}")
            print()
        print(f"After that, just open {urls[0]} (save it to your home screen).")
    else:
        print("Couldn't ask Tailscale for this PC's name (is the Tailscale app running?).")
        print("Find the PC's name in the Tailscale app, then open this on your phone once:\n")
        print(f"    http://YOUR-PC-NAME:{port}/?key={token}\n")
    print("\nThat link has your key in it: send it to yourself privately and delete the message after.\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phone access over Tailscale: make a key or print the pairing link.")
    parser.add_argument("--link", action="store_true", help="print the pairing link for the key you already set")
    parser.add_argument("--config", default=None, help="config file (default: config.yaml + config.local.yaml)")
    args = parser.parse_args(argv)
    return pairing_link(args.config) if args.link else new_key()


if __name__ == "__main__":
    sys.exit(main())
