# cython: language_level=3str
"""Chipzen 6-max sit and go bot: the multiway strategy only (bot/multiway). No heads-up engine code is shipped.

build.sh copies bot/multiway into this folder as the `multiway` package before the Docker build.
"""
import json
import logging
from pathlib import Path

from chipzen import Action, Bot
from chipzen.client import run_bot

from multiway.strategy import MultiwayStrategy, TableView

log = logging.getLogger("sixmax")
PROFILES = Path(__file__).with_name("profiles.json")


def big_blind(history, fallback=None):
    bb = sb = 0
    for a in history:
        if a.get("action") == "post_big_blind":
            bb = max(bb, int(a.get("amount") or 0))
        elif a.get("action") == "post_small_blind":
            sb = max(sb, int(a.get("amount") or 0))
    level = max(bb, 2 * sb)
    return level if level > 0 else fallback


def live_seats(state):
    others = [s for s in range(len(state.opponent_stacks) + 1) if s != state.your_seat]
    acted = {a.get("seat") for a in state.action_history}
    stacks = dict(zip(others, (int(x) for x in state.opponent_stacks)))
    live = {state.your_seat, state.dealer_seat} | {s for s, x in stacks.items() if x > 0 or s in acted}
    return tuple(sorted(live)), {s: x for s, x in stacks.items() if s in live}


def load_profiles():
    try:
        return json.loads(PROFILES.read_text(encoding="utf-8"))
    except Exception:
        return {}


class SixMaxBot(Bot):
    def __init__(self):
        super().__init__()
        self.strategy = MultiwayStrategy(profiles=load_profiles())
        self.names, self.last_bb = {}, None

    def on_match_start(self, match_info):
        seats = (match_info or {}).get("seats") or []
        self.names = {int(s["seat"]): str(s.get("display_name", ""))[:64] for s in seats if s.get("seat") is not None}
        cfg = (match_info or {}).get("game_config") or {}
        if cfg.get("big_blind"):
            self.last_bb = int(cfg["big_blind"])

    def decide(self, state):
        valid = set(state.valid_actions)
        try:
            bb = big_blind(state.action_history, self.last_bb)
            self.last_bb = bb or self.last_bb
            seats, stacks = live_seats(state)
            view = TableView(hole="".join(map(str, state.hole_cards)), board="".join(map(str, state.board)),
                             phase=state.phase, pot=state.pot, to_call=state.to_call, my_stack=state.your_stack,
                             seat=state.your_seat, dealer=state.dealer_seat, min_raise=state.min_raise,
                             max_raise=state.max_raise, valid=tuple(state.valid_actions),
                             history=list(state.action_history), seats=seats, stacks=stacks, bb=bb or 0,
                             names=self.names)
            kind, amount = self.strategy.decide(view)
        except Exception:
            log.exception("decision failed, playing the safe default")
            kind, amount = ("check", 0) if "check" in valid else ("fold", 0)
        if kind == "raise" and "raise" in valid:
            return Action.raise_to(int(amount))
        if kind == "raise":
            kind = "call" if "call" in valid else "check"
        if kind not in valid:
            kind = "check" if "check" in valid else "fold"
        return {"fold": Action.fold, "check": Action.check, "call": Action.call}[kind]()


def main():
    """Entry point for the image. The platform injects CHIPZEN_WS_URL and CHIPZEN_TOKEN (or CHIPZEN_TICKET)."""
    import asyncio
    import os
    import sys
    url = os.environ.get("CHIPZEN_WS_URL") or (sys.argv[1] if len(sys.argv) > 1 else None)
    if not url:
        print("error: CHIPZEN_WS_URL not set and no URL passed on the command line", file=sys.stderr)
        sys.exit(1)
    asyncio.run(run_bot(url, SixMaxBot(), token=os.environ.get("CHIPZEN_TOKEN"),
                        ticket=os.environ.get("CHIPZEN_TICKET")))


if __name__ == "__main__":
    main()
