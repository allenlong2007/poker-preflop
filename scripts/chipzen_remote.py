"""Run HUBot v8 on Chipzen.ai as a remote (External API) bot. The code never leaves this Mac.

Setup, once:
  1. On chipzen.ai: My Bots > Create bot > External API. Copy the bot id (a UUID).
  2. On the bot page: API tokens > Create token. Save it to output/chipzen/token (git-ignored), then
     `chmod 600 output/chipzen/token`. It is shown once; rotate it on the site if it leaks.

Run (keep the Mac awake and on AC for every fixture):
  caffeinate -is .venv/bin/python scripts/chipzen_remote.py <bot id>

Decisions are logged to output/chipzen/decisions.jsonl. The token is never printed.
"""
import argparse
import asyncio
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bot.chipzen.adapter import PROFILE_NAMES, make_bot, profile_engine  # noqa: E402

TOKEN_FILE = ROOT / "output" / "chipzen" / "token"


def read_token(path=TOKEN_FILE):
    """The token from a private file: no symlinks, owned by this user, no group/other permissions."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return ""
    with os.fdopen(fd) as f:
        st = os.fstat(f.fileno())
        if st.st_uid != os.getuid() or st.st_mode & 0o077:
            sys.exit(f"refusing {path}: it must be yours and private (chmod 600)")
        return f.read().strip()


def private_dir(path):
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def main(argv):
    from chipzen import run_external_bot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bot_id")
    parser.add_argument("--out", type=Path, default=ROOT / "output/chipzen")
    parser.add_argument("--profile", choices=PROFILE_NAMES, default="v8")
    args = parser.parse_args(argv)
    output = args.out if args.out.is_absolute() else ROOT / args.out
    if args.profile != "v8" and output.resolve() == (ROOT / "output/chipzen").resolve():
        parser.error("non-v8 profiles require a separate --out directory")
    os.umask(0o077)
    output = private_dir(output)
    token_file = output / "token"
    token = (os.environ.get("CHIPZEN_TOKEN") if args.profile == "v8" else None) or read_token(token_file)
    if not token.startswith("cz_extbot_"):
        sys.exit(f"no token: put it in {token_file} (chmod 600)")
    try:                                       # python.org builds ship no CA bundle; verification stays on
        import certifi
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    except ImportError:
        pass
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    log = logging.getLogger("hubot.chipzen")
    while True:                                # the SDK gives up after a few failed reconnects; keep the seat alive
        try:
            asyncio.run(run_external_bot(
                lambda: make_bot(log_dir=output, engine=profile_engine(args.profile)),
                bot_id=args.bot_id, env="prod", token=token,
                client_name="hubot" if args.profile == "v8" else "UHbot_v1",
                user_agent="hubot/8" if args.profile == "v8" else "UHbot/1"))
            log.warning("lobby closed; reconnecting in 15s")
        except KeyboardInterrupt:
            raise
        except Exception:
            log.exception("runner crashed; reconnecting in 15s")
        time.sleep(15)


if __name__ == "__main__":
    main(sys.argv[1:])
