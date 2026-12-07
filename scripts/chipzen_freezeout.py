"""Chipzen-format freezeouts offline: 10000 chips, blinds up every 20 hands, duplicate seats.

Heroes:   v8 (micro_pushfold on, the live Chipzen config), v8w (+ wide_3bet), v8_off (micro_pushfold off)
Opponents: v8_off, shover (PluriBot-like: shoves a wide range preflop, calls shoves light, 3-bets to 3x),
           minraiser (the shover with min-raise 3-bets), nit (pebble/fledge-like)
Prints match win rate +- SE and mean hands per match, per (hero, opponent). Results -> output/chipzen_sim/.

Usage: python scripts/chipzen_freezeout.py [pairs per matchup, default 40] [workers, default 6] [first seed, default 1000]
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "output" / "chipzen_sim"
OPPS = ("small3", "small3b", "shover", "minraiser", "nit", "v8", "station", "maniac", "limper", "jammer", "chaos")
MATCHUPS = tuple((h, o) for h in ("v8wr",) for o in OPPS)
SERIES = 1          # matches per seed and seat order


def _strength():
    """Hand class -> percentile (0 = best) by all-in equity vs a random hand, combo weighted."""
    from bot.pushfold import _matrix
    E, W, combos = _matrix()
    eq = (E * W).sum(1) / W.sum(1)
    order = np.argsort(-eq)
    pct = np.empty(169)
    pct[order] = np.cumsum(combos[order]) / combos.sum()
    return pct


class Rule:
    """A simple scripted bot. shove: open-shove range share, call: share that calls an all-in, open: raise share
    (2.5x) at deep stacks, cbet: bets pot postflop with a pair or better, else check/fold."""

    def __init__(self, shove, call, open_, deep_bb, seed, min3=False, x3=3.0, bluff=0.0, limp=0.0, station=0.0,
                 aggro=0.0, jam=0.0, jam_any=0.0, big=0.0, tell=0.0, rev=False, fit=False):
        from bot.engine import INDEX, hand_class, parse_cards as parse
        self.pct, self.INDEX, self.hand_class, self.parse = _strength(), INDEX, hand_class, parse
        self.shove, self.call, self.open, self.deep, self.min3, self.x3 = shove, call, open_, deep_bb, min3, x3
        self.bluff = bluff
        self.limp = limp                # share of button opens that limp instead of raising
        self.station = station          # postflop: never raises a made hand, calls air this often
        self.aggro = aggro              # postflop: raises / bets any two cards this often
        self.jam = jam                  # preflop at any depth: re-raises all-in with the top `jam` share
        self.jam_any = jam_any          # preflop at any depth: re-raises (or opens) all-in with any two this often
        self.big = big                  # preflop: re-raises to 60% of its stack (not all-in) with the top `big` share
        self.tell = tell                # postflop: sizing tell. Bets 1/3 pot with air/weak pairs (bluffing this often
        #                                 when checked to), pot with top pair or better; calls with any pair
        self.rev = rev                  # the reverse tell: small with value, pot with air
        self.fit = fit                  # postflop: only top pair / overpair or better counts as made (folds the rest)
        self.rng = np.random.default_rng(seed)

    def __call__(self, s):
        from bot.chipzen.adapter import big_blind
        import eval7
        hole = "".join(map(str, s.hole_cards))
        p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
        bb = big_blind(s.action_history, 100)
        eff = min(s.your_stack, s.opponent_stacks[0]) / bb
        valid = s.valid_actions
        allin_vs = s.opponent_stacks[0] == 0
        if s.phase == "preflop":
            if "raise" in valid and not allin_vs and (s.to_call > bb // 2 and p <= self.jam
                                                       or self.jam_any and self.rng.random() < self.jam_any):
                return "raise", s.max_raise
            if "raise" in valid and not allin_vs and s.to_call > bb // 2 and p <= self.big:
                size = int(0.6 * (s.your_stack + (s.max_raise - s.your_stack)))  # 60% of what it started the street with
                return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise - 1, size))
            if allin_vs or s.to_call > 4 * bb:
                return ("call", 0) if p <= self.call else ("fold", 0)
            if eff <= self.deep:
                if p <= self.shove and "raise" in valid:
                    return "raise", s.max_raise
            elif p <= self.open and "raise" in valid and not (s.to_call == bb // 2 and self.rng.random() < self.limp):
                size = 2.5 * bb if s.to_call <= bb // 2 else 0 if self.min3 else self.x3 * (s.to_call + bb)  # x3 or min
                return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(size)))
            if s.to_call and p > self.open:
                return "fold", 0
            return ("check", 0) if "check" in valid else ("call", 0)
        cards = [eval7.Card(c) for c in [hole[:2], hole[2:]] + ["".join(map(str, [b])) for b in s.board]]
        made = eval7.handtype(eval7.evaluate(cards)) != "High Card"
        if self.fit:
            from bot.engine import weak_showdown
            made = not weak_showdown(cards[:2], cards[2:])
        if self.tell:
            from bot.engine import weak_showdown
            weak = len(s.board) < 3 or weak_showdown(cards[:2], cards[2:])
            if "raise" in valid and not s.to_call:
                big, small = (s.pot // 3, s.pot) if self.rev else (s.pot, s.pot // 3)
                if not weak:
                    return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, big))
                if self.rng.random() < self.tell:
                    return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, small))
            if s.to_call:
                return ("call", 0) if made and "call" in valid else ("fold", 0)
            return "check", 0
        if self.station:
            if s.to_call:
                return ("call", 0) if made or self.rng.random() < self.station else ("fold", 0)
            return "check", 0
        if self.aggro and self.rng.random() < self.aggro and "raise" in valid:
            return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, s.pot))
        if (made or not s.to_call and self.rng.random() < self.bluff) and "raise" in valid:
            return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, s.pot))
        if made and "call" in valid:
            return "call", 0
        return ("check", 0) if "check" in valid else ("fold", 0)


class JarvisBot:
    """Jarvis as scouted 2026-11-18 (325 hands): SB opens 80% to 3x deep / 64% mid, jams 55% under 15bb, never limps;
    BB folds ~65% to opens (3-bets 8%, calls the rest); folds 82% to 3-bets. Postflop it bets 2/3 pot into a check
    or as the first actor ~80% on the flop with any two, ~55% on the turn, the river mostly for value; vs our bets
    it folds ~2/3 of misses on the flop, is sticky on the turn, calls the river with top pair+."""

    def __init__(self, seed):
        from bot.engine import INDEX, hand_class, parse_cards as parse
        self.pct, self.INDEX, self.hand_class, self.parse = _strength(), INDEX, hand_class, parse
        self.rng = np.random.default_rng(seed)

    def _kind(self, hole, board):
        import eval7
        from bot.engine import weak_showdown
        h = [eval7.Card(hole[:2]), eval7.Card(hole[2:])]
        b = [eval7.Card(str(c)) for c in board]
        if eval7.evaluate(h + b) >> 24 >= 2 and eval7.evaluate(h + b) >> 24 > eval7.evaluate(b) >> 24:
            return "str"
        if not weak_showdown(h, b):
            return "top"
        if eval7.evaluate(h + b) >> 24 > eval7.evaluate(b) >> 24:
            return "pair"
        suits = [str(c)[1] for c in h + b]
        if len(b) < 5 and any(suits.count(x) == 4 and x in (hole[1], hole[3]) for x in set(suits)):
            return "draw"
        return "air"

    def __call__(self, s):
        a = self._act(s)
        if a[0] not in s.valid_actions:                              # e.g. a raise when only fold / call is left
            a = ("call", 0) if a[0] == "raise" and "call" in s.valid_actions else \
                ("check", 0) if "check" in s.valid_actions else ("fold", 0)
        return a

    def _act(self, s):
        from bot.chipzen.adapter import big_blind
        hole = "".join(map(str, s.hole_cards))
        p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
        bb = big_blind(s.action_history, 100)
        eff = min(s.your_stack, s.opponent_stacks[0]) / bb
        valid, r = s.valid_actions, self.rng.random()
        allin_vs = s.opponent_stacks[0] == 0
        to = lambda x: ("raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(x))))
        fold = ("check", 0) if "check" in valid else ("fold", 0)
        call = ("call", 0) if "call" in valid else ("check", 0)
        if s.phase == "preflop":
            if allin_vs:
                return call if p <= (0.20 if eff < 15 else 0.12) else fold
            if s.to_call == bb // 2:                                  # SB first in
                if eff < 15:
                    return ("raise", s.max_raise) if p <= 0.55 else fold
                return to(3 * bb) if p <= (0.80 if eff >= 35 else 0.64) else fold
            if s.to_call == 0:                                        # BB vs a limp
                return to(3.5 * bb) if p <= 0.31 and "raise" in valid else ("check", 0)
            if s.to_call <= 4 * bb:                                   # BB vs an open
                if p <= 0.08 and "raise" in valid:
                    return to(3.5 * (s.to_call + bb))
                return call if p <= (0.40 if eff >= 35 else 0.27) else fold
            return call if p <= 0.12 else fold                        # vs a 3-bet or bigger
        k = self._kind(hole, s.board)
        street = len(s.board) - 2                                    # 1 flop .. 3 river
        if not s.to_call:
            first = not any(a.get("phase") == s.phase and a.get("seat") != s.your_seat
                            for a in s.action_history if isinstance(a, dict))
            bet = {1: 0.93 if not first else 0.75, 2: 0.45, 3: 0.10}[street]
            if k in ("str", "top") and street < 3 or k == "str" or k == "top" and r < 0.7 \
                    or k in ("air", "draw", "pair") and r < bet:
                if "raise" in valid:
                    return to(0.66 * s.pot)
            return ("check", 0)
        if allin_vs:
            return call if k in ("str", "top") else fold
        if k == "str":
            return to(3 * s.to_call + s.pot // 2) if r < 0.4 and "raise" in valid else call
        if street == 1:
            if (k == "draw" and r < 0.5 or k == "top" and r < 0.3) and "raise" in valid:
                return to(3 * s.to_call + s.pot // 2)
            return call if k in ("top", "draw") or k == "pair" and r < 0.5 else fold
        if street == 2:
            return call if k in ("top", "pair", "draw") or r < 0.5 else fold
        return call if k == "top" or k == "pair" and r < 0.2 else fold


class JarvisBot3(JarvisBot):
    """Jarvis recalibrated from the full public archive (2026-11-23, 1564 HU hands): folds ~75% to 3-bets (not 82%),
    BB folds ~66% vs a 3bb open deep / ~70% at 15-35bb, 3-bets ~12% deep; below 15bb jams ~70% of limps. Postflop
    by faced size: flop folds 50% small / 58% medium / 76%+ pot+, turn sticky (~29%), river folds 10% to small bets
    but 76% to 40-80% pot. River raises are value. f3: share of its opens that continue vs a 3-bet (sticky: 0.35)."""

    def __init__(self, seed, cont3=0.25):
        super().__init__(seed)
        self.cont3 = cont3

    def _act(self, s):
        from bot.chipzen.adapter import big_blind
        hole = "".join(map(str, s.hole_cards))
        p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
        bb = big_blind(s.action_history, 100)
        eff = min(s.your_stack, s.opponent_stacks[0]) / bb
        valid, r = s.valid_actions, self.rng.random()
        allin_vs = s.opponent_stacks[0] == 0
        to = lambda x: ("raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(x))))
        fold = ("check", 0) if "check" in valid else ("fold", 0)
        call = ("call", 0) if "call" in valid else ("check", 0)
        if s.phase != "preflop" or allin_vs or s.to_call == bb // 2:
            pass
        elif s.to_call == 0:                                          # BB vs a limp
            if eff < 15:
                return ("raise", s.max_raise) if p <= 0.70 and "raise" in valid else ("check", 0)
            return to(3.5 * bb) if p <= 0.29 and "raise" in valid else ("check", 0)
        elif s.to_call <= 4 * bb:                                     # BB vs an open
            if p <= (0.12 if eff >= 35 else 0.08) and "raise" in valid:
                return to(3 * (s.to_call + bb))
            return call if p <= (0.345 if eff >= 35 else 0.30) else fold
        else:                                                         # vs a 3-bet or bigger: continue top cont3 of opens
            top = self.cont3 * (0.80 if eff >= 35 else 0.64)
            if p <= 0.03 and "raise" in valid:
                return ("raise", s.max_raise)
            return call if p <= top else fold
        if s.phase == "preflop":
            return super()._act(s)
        k = self._kind(hole, s.board)
        street = len(s.board) - 2
        if s.to_call and not allin_vs and k != "str":
            frac = s.to_call / max(1, s.pot - s.to_call)
            if street == 1 and frac > 0.8:                            # pot-size flop bets: folds ~76%+
                return call if k == "top" or k == "draw" and r < 0.4 else fold
            if street == 3:
                if frac < 0.4:                                        # small river bets: calls ~90%
                    return call if k in ("top", "pair") or r < 0.6 else fold
                return call if k == "top" and r < 0.75 or k == "pair" and r < 0.1 else fold
        return super()._act(s)


class TideBot(JarvisBot):
    """tidewater_rnr as scouted 2026-11-19 (576 hands): SB raises 64% (2-3x) / limps 30% / folds 6%; BB defends 81%
    vs opens (3-bets 18% to ~3x), raises 37% of limps; vs our 3-bet folds only 25% (4-bets 17%). Postflop: as the
    raiser c-bets 60% (flop bets are often air), checks the flop as the caller; turn and river bets are nearly always
    strong. Vs our bets it folds ~37%, calls down pairs, raises strong hands (~15%)."""

    def _act(self, s):
        from bot.chipzen.adapter import big_blind
        hole = "".join(map(str, s.hole_cards))
        p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
        bb = big_blind(s.action_history, 100)
        eff = min(s.your_stack, s.opponent_stacks[0]) / bb
        valid, r = s.valid_actions, self.rng.random()
        allin_vs = s.opponent_stacks[0] == 0
        to = lambda x: ("raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(x))))
        fold = ("check", 0) if "check" in valid else ("fold", 0)
        call = ("call", 0) if "call" in valid else ("check", 0)
        if s.phase == "preflop":
            if allin_vs:
                return call if p <= 0.40 else fold
            if s.to_call == bb // 2:                                  # SB first in
                if eff < 15:
                    return ("raise", s.max_raise) if p <= 0.35 else call if p <= 0.85 else fold
                if p <= 0.64:
                    return to((2.0 if r < 0.6 else 3.0) * bb)
                return call if p <= 0.94 else fold
            if s.to_call == 0:                                        # BB vs a limp
                return to(3 * bb) if p <= 0.37 and "raise" in valid else ("check", 0)
            if s.to_call <= 4 * bb:                                   # BB vs an open
                if p <= 0.18 and "raise" in valid:
                    return to(3 * (s.to_call + bb))
                return call if p <= 0.81 else fold
            if p <= 0.12 and "raise" in valid:                       # vs a 3-bet: 4-bet all-in, call wide
                return ("raise", s.max_raise)
            return call if p <= 0.50 else fold
        k = self._kind(hole, s.board)
        street = len(s.board) - 2
        if not s.to_call:
            mine_pfr = any(a.get("seat") == s.your_seat and a.get("action") in ("raise", "all_in")
                           and a.get("phase") == "preflop" for a in s.action_history if isinstance(a, dict))
            if street == 1:
                bet = (k in ("str", "top") or r < 0.5) if mine_pfr else (k == "str" and r < 0.5 or r < 0.02)
            elif street == 2:
                bet = k == "str" or k == "top" and r < 0.4 or r < 0.04
            else:
                bet = k == "str" or k == "top" and r < 0.2
            if bet and "raise" in valid:
                return to((0.33 if r < 0.3 else 0.66) * s.pot)
            return ("check", 0)
        if allin_vs:
            return call if k in ("str", "top") or k == "pair" and r < 0.5 else fold
        if k == "str":
            return to(3 * s.to_call + s.pot // 2) if r < 0.5 and "raise" in valid else call
        if street == 1:
            if k in ("top", "draw") and r < 0.35 and "raise" in valid:
                return to(3 * s.to_call + s.pot // 2)
            return call if k in ("top", "pair", "draw") or r < 0.4 else fold
        if street == 2:
            return call if k in ("top", "pair", "draw") or r < 0.15 else fold
        return call if k == "top" or k == "pair" and r < 0.85 or r < 0.1 else fold


class CuteBot(JarvisBot):
    """cutewalrus as scouted 2026-11-19 (452 hands): SB raises 92% deep / 77% mid to 2.5x, jams ~55% under 15bb, never
    limps; BB vs opens folds 45%, calls 35%, 3-bets 20%; folds 76% to our 3-bets. Postflop as the raiser bets 47% flop /
    33% turn / 35% river, mostly made hands; rarely leads as the caller. Vs our bets it calls ~70% on flop and turn
    (air included) but folds 64% on the river."""

    def _act(self, s):
        from bot.chipzen.adapter import big_blind
        hole = "".join(map(str, s.hole_cards))
        p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
        bb = big_blind(s.action_history, 100)
        eff = min(s.your_stack, s.opponent_stacks[0]) / bb
        valid, r = s.valid_actions, self.rng.random()
        allin_vs = s.opponent_stacks[0] == 0
        to = lambda x: ("raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(x))))
        fold = ("check", 0) if "check" in valid else ("fold", 0)
        call = ("call", 0) if "call" in valid else ("check", 0)
        if s.phase == "preflop":
            if allin_vs:
                return call if p <= 0.25 else fold
            if s.to_call == bb // 2:
                if eff < 15:
                    return ("raise", s.max_raise) if p <= 0.55 else to(2.5 * bb) if p <= 0.75 else fold
                return to(2.5 * bb) if p <= (0.92 if eff >= 35 else 0.77) else fold
            if s.to_call == 0:
                return to(3 * bb) if p <= 0.32 and "raise" in valid else ("check", 0)
            if s.to_call <= 4 * bb:
                if p <= 0.20 and "raise" in valid:
                    return to(3 * (s.to_call + bb))
                return call if p <= 0.55 else fold
            if p <= 0.06 and "raise" in valid:
                return ("raise", s.max_raise)
            return call if p <= 0.18 else fold
        k = self._kind(hole, s.board)
        street = len(s.board) - 2
        if not s.to_call:
            mine_pfr = any(a.get("seat") == s.your_seat and a.get("action") in ("raise", "all_in")
                           and a.get("phase") == "preflop" for a in s.action_history if isinstance(a, dict))
            made = k in ("str", "top") or k == "pair" and r < 0.5
            if mine_pfr:
                bet = made or k == "pair" and street == 1 or k in ("air", "draw") and r < {1: 0.15, 2: 0.03, 3: 0.03}[street]
                bet = bet and (street == 1 or k != "pair" or r < 0.4)
            else:
                bet = k == "str" and r < 0.6 or r < 0.02
            if bet and "raise" in valid:
                return to((1.3 if r < 0.12 else 0.66) * s.pot)
            return ("check", 0)
        if allin_vs:
            return call if k in ("str", "top") else fold
        if k == "str":
            return to(3 * s.to_call + s.pot // 2) if r < 0.15 and "raise" in valid else call
        if street == 1:
            return call if k in ("top", "pair", "draw") or r < 0.55 else fold
        if street == 2:
            return call if k in ("top", "pair", "draw") or r < 0.45 else fold
        return call if k == "top" or k == "pair" and r < 0.3 else fold


class CuteBot2(CuteBot):
    """CuteBot with the size reads of the 2026-11-19 evening rescout (565 HU + 65 multiway postflop hands). Fold share
    by our bet size: flop 18% at <=40% pot, 24-30% at 1/2-3/4, 59% at pot; turn 9% small, ~45% at 1/2-3/4, ~58% at pot+;
    river ~50% up to pot but 11/12 vs overbets and jams."""

    def _act(self, s):
        if s.phase == "preflop" or not s.to_call or s.opponent_stacks[0] == 0:
            return super()._act(s)
        hole = "".join(map(str, s.hole_cards))
        k, street, r = self._kind(hole, s.board), len(s.board) - 2, self.rng.random()
        frac = s.to_call / max(1, s.pot - s.to_call)
        call = ("call", 0)
        fold = ("fold", 0)
        if k == "str":
            if street < 3 and r < 0.15 and "raise" in s.valid_actions:
                return ("raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(3 * s.to_call + s.pot // 2))))
            return call
        if street == 3:
            if frac > 1.2:
                return call if k == "top" and r < 0.1 else fold
            return call if k == "top" or k == "pair" and r < 0.3 else fold
        if frac > 0.9:
            air = 0.15 if street == 1 else 0.12
            return call if k == "top" or k in ("pair", "draw") and r < 0.6 or r < air else fold
        air = (0.8 if frac <= 0.4 else 0.62) if street == 1 else (0.85 if frac <= 0.4 else 0.25)
        return call if k in ("top", "pair", "draw") or r < air else fold


class AutoBot(JarvisBot):
    """AutodidactInnovations as scouted 2026-11-19 (879 hands): SB limps 72% and raises the top 28% to 4x, never folds
    or jams; BB folds 71% to opens (calls 20%, 3-bets 9% to ~2.4x); calls ~2/3 of iso-raises after a limp. Postflop
    passive: bets mostly made hands; vs our bets raises the flop ~19% with pairs+, calls ~54% (air included), then
    folds 46% on the turn and 60% on the river."""

    def _act(self, s):
        from bot.chipzen.adapter import big_blind
        hole = "".join(map(str, s.hole_cards))
        p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
        bb = big_blind(s.action_history, 100)
        valid, r = s.valid_actions, self.rng.random()
        allin_vs = s.opponent_stacks[0] == 0
        to = lambda x: ("raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(x))))
        fold = ("check", 0) if "check" in valid else ("fold", 0)
        call = ("call", 0) if "call" in valid else ("check", 0)
        pre = [a for a in s.action_history if isinstance(a, dict) and a.get("phase") == "preflop"
               and not str(a.get("action", "")).startswith("post")]
        limped = any(a.get("seat") == s.your_seat and a.get("action") == "call" for a in pre)
        if s.phase == "preflop":
            if allin_vs:
                return call if p <= 0.20 else fold
            if s.to_call == bb // 2:
                return to(4 * bb) if p <= 0.28 else call
            if s.to_call == 0:
                return to(3.5 * bb) if p <= 0.37 and "raise" in valid else ("check", 0)
            if limped:                                                 # our iso-raise over its limp
                return call if p <= 0.76 else fold
            if s.to_call <= 4 * bb:
                if p <= 0.09 and "raise" in valid:
                    return to(2.4 * (s.to_call + bb))
                return call if p <= 0.29 else fold
            if p <= 0.10 and "raise" in valid:
                return ("raise", s.max_raise)
            return call if p <= 0.22 else fold
        k = self._kind(hole, s.board)
        street = len(s.board) - 2
        if not s.to_call:
            mine_pfr = any(a.get("seat") == s.your_seat and a.get("action") in ("raise", "all_in") for a in pre)
            if street == 1:
                bet = k in ("str", "top") or k == "pair" and r < (0.3 if mine_pfr else 0.05) or r < 0.02
            else:
                bet = k == "str" or k == "top" and r < 0.5 or r < 0.02
            if bet and "raise" in valid:
                return to((0.9 if r < 0.15 else 0.66) * s.pot)
            return ("check", 0)
        if allin_vs:
            return call if k in ("str", "top") else fold
        if street == 1:
            if k in ("str", "top", "pair") and r < 0.65 and "raise" in valid:
                return to(3 * s.to_call + s.pot // 2)
            return call if k in ("str", "top", "pair", "draw") or r < 0.5 else fold
        if street == 2:
            if k == "str" and r < 0.3 and "raise" in valid:
                return to(3 * s.to_call + s.pot // 2)
            return call if k in ("str", "top", "draw") or k == "pair" and r < 0.7 or r < 0.15 else fold
        return call if k in ("str", "top") or k == "pair" and r < 0.5 else fold


class AutoBot2(AutoBot):
    """AutoBot with the size reads of the 2026-11-20 rescout (1819 HU hands, seasons 12-15, style unchanged).
    Folds a limp to our iso-raise 14% under 3bb, 24% at 3-4bb, 36% at 4-5bb, ~50% at 5-6.5bb; to a jam 72% at 10bb+
    and 15% under 10bb; never
    re-raises a limp. Facing postflop bets, fold share by size (<=40% / 1/2 / 3/4 / pot / over): flop 9/21/32/43/60%,
    turn 42/44/47/65/~55%, river 37/38/56/61/~50%. River bets are near-pure value."""

    FOLD = {1: (0.09, 0.21, 0.32, 0.43, 0.60), 2: (0.42, 0.44, 0.47, 0.65, 0.55), 3: (0.37, 0.38, 0.56, 0.61, 0.50)}
    limp_jam_fold = None
    jam_call = None                              # share of hands that call a first-in jam (None = AutoBot's 22%)
    loose_jam = False                            # auto2L: calls 48% of limps vs a jam at any depth (sensitivity)
    WEAK = {1: 1.10, 2: 0.70, 3: 0.75}           # calibration divisors (sim fold share matched to the scouted one)

    def _act(self, s):
        from bot.chipzen.adapter import big_blind
        bb = big_blind(s.action_history, 100)
        if s.phase == "preflop":
            pre = [a for a in s.action_history if isinstance(a, dict) and a.get("phase") == "preflop"
                   and not str(a.get("action", "")).startswith("post")]
            limped = any(a.get("seat") == s.your_seat and a.get("action") == "call" for a in pre)
            if limped and s.to_call and s.opponent_stacks[0] > 0 or limped and s.opponent_stacks[0] == 0:
                hole = "".join(map(str, s.hole_cards))
                p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
                to = (s.to_call + bb) / bb                 # the iso-raise size in bb
                if s.opponent_stacks[0] == 0:             # a jam: real calls 8/29 at 10bb+, 13/15 under 10bb
                    f = self.limp_jam_fold if self.limp_jam_fold is not None else 0.52 if self.loose_jam else 0.72 if to >= 10 else 0.15
                else:
                    f = 0.14 if to < 3 else 0.24 if to < 4 else 0.36 if to < 5 else 0.50 if to < 6.5 else 0.60
                return ("call", 0) if p <= 0.28 + 0.72 * (1 - f) else ("fold", 0)
            if self.jam_call is not None and s.opponent_stacks[0] == 0 and not limped:   # facing a first-in jam
                hole = "".join(map(str, s.hole_cards))
                p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
                return ("call", 0) if p <= self.jam_call else ("fold", 0)
            return super()._act(s)
        if not s.to_call or s.opponent_stacks[0] == 0:
            return super()._act(s)
        hole = "".join(map(str, s.hole_cards))
        k, street, r = self._kind(hole, s.board), len(s.board) - 2, self.rng.random()
        frac = s.to_call / max(1, s.pot - s.to_call)
        i = 0 if frac <= 0.4 else 1 if frac <= 0.6 else 2 if frac <= 0.85 else 3 if frac <= 1.2 else 4
        if k in ("str", "top"):
            if street < 3 and k == "str" and r < 0.2 and "raise" in s.valid_actions:
                return ("raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(3 * s.to_call + s.pot // 2))))
            return ("call", 0)
        if street == 1 and k == "pair" and i in (1, 2) and r < 0.12 and "raise" in s.valid_actions:
            return ("raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(3 * s.to_call + s.pot // 2))))
        q = min(1.0, self.FOLD[street][i] / self.WEAK[street])
        q = min(1.0, q * (1.3 if k == "air" else 0.75 if k in ("pair", "draw") else 1.0))
        return ("fold", 0) if self.rng.random() < q else ("call", 0)


class AlizBot(Rule):
    """alizabethbot3s model from the 2026-11-20 exhibition: opens ~95% to 2.5bb, 3-bets ~28% of our opens,
    calls jams wide, floats small flop bets, then barrels the turn when checked to (value + air)."""

    def __init__(self, seed, float_=0.75, barrel=0.55):
        super().__init__(shove=0.55, call=0.36, open_=0.95, deep_bb=12, seed=seed, x3=3.2, jam=0.0)
        self.float_, self.barrel, self.three = float_, barrel, 0.28

    def __call__(self, s):
        from bot.engine import weak_showdown
        from bot.chipzen.adapter import big_blind
        import eval7
        hole = "".join(map(str, s.hole_cards))
        valid = s.valid_actions
        if s.phase == "preflop":
            p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
            bb = big_blind(s.action_history, 100)
            if "raise" in valid and s.opponent_stacks[0] and bb // 2 < s.to_call <= 4 * bb and p <= self.three:
                size = int(self.x3 * (s.to_call + bb))
                return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, size))
            return super().__call__(s)
        cards = [eval7.Card(c) for c in [hole[:2], hole[2:]] + ["".join(map(str, [b])) for b in s.board]]
        made = eval7.handtype(eval7.evaluate(cards)) != "High Card"
        strong = not weak_showdown(cards[:2], cards[2:])
        street = {3: "flop", 4: "turn", 5: "river"}.get(len(s.board), "flop")
        r = self.rng.random()
        def bet(frac):
            return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(s.pot * frac)))
        if not s.to_call:
            if "raise" not in valid:
                return "check", 0
            if street == "flop" and (made or r < 0.5):
                return bet(0.33)
            if street == "turn" and (made or r < self.barrel):
                return bet(0.66)
            if street == "river" and (strong or r < 0.3):
                return bet(0.75)
            return "check", 0
        frac = s.to_call / max(1, s.pot - s.to_call)
        if street == "flop":
            ok = made or r < (self.float_ if frac <= 0.6 else 0.35)
        elif frac <= 0.6:
            ok = strong or made and r < 0.6 or r < 0.2
        else:
            ok = strong and r < 0.7
        return ("call", 0) if ok and "call" in valid else ("fold", 0)


class BlueprintBot(Rule):
    """Blueprint model from 3 matches (143 hands, 2026-11-22): button limps ~42% of its opens and raises to 2bb,
    big blind folds 56% to an open and 3-bets ~15% at 3x. Postflop passive and value-heavy: bets about half its flops,
    rarely bluffs turn/river, calls flop and turn about half the time, folds the river 64%, big river bets are value."""

    def __init__(self, seed, river_bluff=0.10, sticky=0.0):
        super().__init__(shove=0.45, call=0.44, open_=0.87, deep_bb=12, seed=seed, x3=3.0, limp=0.42)
        self.three, self.river_bluff, self.sticky = 0.15, river_bluff, sticky

    def __call__(self, s):
        from bot.engine import weak_showdown
        from bot.chipzen.adapter import big_blind
        import eval7
        hole = "".join(map(str, s.hole_cards))
        valid = s.valid_actions
        if s.phase == "preflop":
            p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
            bb = big_blind(s.action_history, 100)
            if "raise" in valid and s.opponent_stacks[0] and bb // 2 < s.to_call <= 4 * bb and p <= self.three:
                size = int(self.x3 * (s.to_call + bb))
                return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, size))
            return super().__call__(s)
        cards = [eval7.Card(c) for c in [hole[:2], hole[2:]] + ["".join(map(str, [b])) for b in s.board]]
        made = eval7.handtype(eval7.evaluate(cards)) != "High Card"
        strong = not weak_showdown(cards[:2], cards[2:])
        street = {3: "flop", 4: "turn", 5: "river"}.get(len(s.board), "flop")
        r = self.rng.random()
        def bet(frac):
            return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(s.pot * frac)))
        if not s.to_call:
            if "raise" not in valid:
                return "check", 0
            if street == "flop" and (strong or made and r < 0.6 or r < 0.25):
                return bet(0.5)
            if street == "turn" and (strong or r < 0.12):
                return bet(0.5)
            if street == "river" and strong:
                return bet(0.9)
            if street == "river" and r < self.river_bluff:
                return bet(0.5)
            return "check", 0
        if strong and "raise" in valid and r < 0.1:
            return bet(1.0)
        if street == "flop":
            ok = made or r < 0.25 + self.sticky
        elif street == "turn":
            ok = strong or made and r < 0.8 or r < 0.1 + self.sticky
        else:
            ok = strong or made and r < 0.3 + self.sticky
        return ("call", 0) if ok and "call" in valid else ("fold", 0)


class BlueprintSlowBot(BlueprintBot):
    """BlueprintBot that slowplays: with strong hands it mostly checks and calls the flop and turn, then bets big or
    raises the river; bets the flop only with made hands and almost never bluffs late (the real Blueprint's 22%
    postflop bet/raise share, 2026-11-22)."""

    def __call__(self, s):
        if s.phase == "preflop":
            return super().__call__(s)
        from bot.engine import weak_showdown
        import eval7
        hole = "".join(map(str, s.hole_cards))
        valid = s.valid_actions
        cards = [eval7.Card(c) for c in [hole[:2], hole[2:]] + ["".join(map(str, [b])) for b in s.board]]
        made = eval7.handtype(eval7.evaluate(cards)) != "High Card"
        strong = not weak_showdown(cards[:2], cards[2:])
        street = {3: "flop", 4: "turn", 5: "river"}.get(len(s.board), "flop")
        r = self.rng.random()
        def bet(frac):
            return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(s.pot * frac)))
        if not s.to_call:
            if "raise" not in valid:
                return "check", 0
            if street == "river":
                return bet(0.9) if strong else (bet(0.5) if r < self.river_bluff * 0.5 else ("check", 0))
            if strong:
                return bet(0.5) if r < 0.3 else ("check", 0)
            if street == "flop" and made and r < 0.4:
                return bet(0.5)
            return "check", 0
        if strong:
            if street == "river" and "raise" in valid and r < 0.4:
                return bet(1.0)
            return ("call", 0) if "call" in valid else ("fold", 0)
        if street == "flop":
            ok = made or r < 0.25 + self.sticky
        elif street == "turn":
            ok = made and r < 0.8 or r < 0.1 + self.sticky
        else:
            ok = made and r < 0.3 + self.sticky
        return ("call", 0) if ok and "call" in valid else ("fold", 0)


class EvmBot(Rule):
    """evm0x model from 177 hands (2026-11-22): button opens 72% to 2.5bb (limps 10%, jams 5%), folds 78% to our
    3-bets; big blind folds 50% to an open, 3-bets 13%. Postflop it leads (donks) about 38% with made hands, rarely
    bets when checked to (flop 20%, turn 7%), calls flop/turn ~68% and folds the river 73%. Shown bets: 91% value."""

    def __init__(self, seed, three=0.13, f3=0.78):
        super().__init__(shove=0.45, call=0.50, open_=0.87, deep_bb=12, seed=seed, x3=2.3, limp=0.12)
        self.three, self.f3 = three, f3

    def __call__(self, s):
        from bot.engine import weak_showdown
        from bot.chipzen.adapter import big_blind
        import eval7
        hole = "".join(map(str, s.hole_cards))
        valid = s.valid_actions
        if s.phase == "preflop":
            p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
            bb = big_blind(s.action_history, 100)
            if "raise" in valid and s.opponent_stacks[0] and bb // 2 < s.to_call <= 4 * bb and p <= self.three:
                size = int(self.x3 * (s.to_call + bb))
                return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, size))
            if s.to_call > 4 * bb and s.to_call < 0.4 * (s.to_call + sum(s.opponent_stacks)):   # facing our 3-bet
                if p <= 0.04 and "raise" in valid:
                    return "raise", s.max_raise
                return ("call", 0) if p <= (1 - self.f3) * 0.87 and "call" in valid else ("fold", 0)
            return super().__call__(s)
        cards = [eval7.Card(c) for c in [hole[:2], hole[2:]] + ["".join(map(str, [b])) for b in s.board]]
        made = eval7.handtype(eval7.evaluate(cards)) != "High Card"
        strong = not weak_showdown(cards[:2], cards[2:])
        street = {3: "flop", 4: "turn", 5: "river"}.get(len(s.board), "flop")
        r = self.rng.random()
        def bet(frac):
            return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(s.pot * frac)))
        if not s.to_call:
            if "raise" not in valid:
                return "check", 0
            if strong or made and street == "flop" and r < 0.5:
                return bet(0.55 if r < 0.7 else 0.7)
            if r < {"flop": 0.08, "turn": 0.03, "river": 0.05}[street]:
                return bet(0.55)
            return "check", 0
        if strong and "raise" in valid and r < 0.08:
            return bet(1.0)
        if street == "flop":
            ok = made or r < 0.45
        elif street == "turn":
            ok = made or r < 0.3
        else:
            ok = strong or made and r < 0.3
        return ("call", 0) if ok and "call" in valid else ("fold", 0)


class TuringBot(Rule):
    """Turing model from 347 HU hands vs house bots (2026-11-23): button limps ~51%, opens 2.5bb ~42%, folds ~7%,
    folds ~54% of its limps to a raise; big blind folds ~45% vs an open, 3-bets ~15%, raises ~21% over a limp.
    Postflop it bets ~40% when checked to with plenty of air (shown flop bets 9/16 air), uses 1/3-2/3 pot and some
    polarized river overbets (1.25 pot), and folds ~56% to bets (flop 57%, turn 40%, river 70%), rarely raising."""

    def __init__(self, seed, air=0.30, fold_flop=0.57, jam=0.045):
        super().__init__(shove=0.45, call=0.40, open_=0.93, deep_bb=12, seed=seed, x3=3.0)
        self.air, self.fold_flop, self.jam, self.limped = air, fold_flop, jam, None

    def __call__(self, s):
        from bot.engine import weak_showdown
        from bot.chipzen.adapter import big_blind
        import eval7
        hole = "".join(map(str, s.hole_cards))
        valid = s.valid_actions
        r = self.rng.random()
        def to(x):
            return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(x)))
        if s.phase == "preflop":
            p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
            bb = big_blind(s.action_history, 100)
            eff = min(s.your_stack, s.opponent_stacks[0]) / bb
            if eff <= self.deep or not s.opponent_stacks[0] or s.to_call > 4 * bb:
                if s.to_call > 4 * bb and s.opponent_stacks[0] and s.to_call < 0.4 * (s.to_call + sum(s.opponent_stacks)):
                    if p <= 0.04 and "raise" in valid:        # facing our 3-bet: jams the top, folds ~half the rest
                        return "raise", s.max_raise
                    return ("call", 0) if p <= 0.20 and "call" in valid else ("fold", 0)
                return super().__call__(s)
            if s.to_call == bb // 2 and eff > 25 and r < self.jam and p <= 0.80 and "raise" in valid:
                return "raise", s.max_raise                  # deep open-jam with a wide, weak range (QTo, 44, A4o seen)
            if bb // 2 < s.to_call <= 4 * bb and eff > 25 and r < self.jam * 0.7 and p <= 0.50 and "raise" in valid:
                return "raise", s.max_raise                  # jam over an open
            if s.to_call == bb // 2:                         # button, first in
                if p > 0.93:
                    return ("fold", 0)
                if "raise" in valid and (p <= 0.30 or r < 0.15):
                    return to(2.5 * bb)
                self.limped = s.hand_number
                return ("call", 0)
            if s.to_call and self.limped == s.hand_number:   # limped, now raised: folds ~54%, re-raises rarely
                if p <= 0.05 and "raise" in valid:
                    return to(3 * (s.to_call + bb))
                return ("call", 0) if p <= 0.62 and "call" in valid else ("fold", 0)
            if not s.to_call:                                # big blind over a limp: raises ~21%
                return to(3.5 * bb) if p <= 0.21 and "raise" in valid else ("check", 0)
            if p <= 0.15 and "raise" in valid:               # big blind vs an open: 3-bets ~15%, folds ~45%
                return to(self.x3 * (s.to_call + bb))
            return ("call", 0) if p <= 0.55 and "call" in valid else ("fold", 0)
        cards = [eval7.Card(c) for c in [hole[:2], hole[2:]] + ["".join(map(str, [b])) for b in s.board]]
        made = eval7.handtype(eval7.evaluate(cards)) != "High Card"
        strong = not weak_showdown(cards[:2], cards[2:])
        street = {3: "flop", 4: "turn", 5: "river"}.get(len(s.board), "flop")
        if not s.to_call:
            if "raise" not in valid:
                return "check", 0
            if strong and r < 0.7 or made and r < 0.35 or r < self.air:
                if street == "river" and (strong or not made) and self.rng.random() < 0.4:
                    return to(1.25 * s.pot)                  # polarized overbet
                return to((0.33 if self.rng.random() < 0.4 else 0.6) * s.pot)
            return "check", 0
        if strong and "raise" in valid and r < 0.06:
            return to(s.to_call + s.pot)
        frac = s.to_call / max(1, s.pot - s.to_call)
        if street == "flop" and frac > 0.8:                  # pot-size flop bets: folds ~71% (vs ~43% to <= 2/3 pot)
            ok = made and r < 0.55 or r < 0.08
        elif street == "flop":
            ok = made or r < 0.75 - self.fold_flop          # floats some draws/air
        elif street == "turn":
            ok = made or r < 0.15
        else:
            ok = strong or made and r < 0.25
        return ("call", 0) if ok and "call" in valid else ("fold", 0)


class AlexBot(Rule):
    """ALEXANDRA model from 1481 HU hands (2026-11-23): deep button opens 2.5bb ~80%, limps ~9%, folds ~9%; short
    (<25bb) folds ~54%, limps some premiums; folds ~84% to a 3-bet; big blind folds ~44% vs an open, calls ~47%,
    3-bets to 9bb ~6%, raises 4bb over a limp ~20%; short, folds ~87% to big raises/jams. Postflop it bets first or
    when checked to ~50% (mostly half pot, value-heavy), rarely raises, and folds by size: small bets 14/24/34%
    (flop/turn/river), half pot+ 50/71/68%, pot most of the time. sticky: the adapting version (size-blind, 3-bet
    folds ~65%)."""

    def __init__(self, seed, sticky=False, short_fold=False, big_flop=False):
        super().__init__(shove=0.35, call=0.12, open_=0.90, deep_bb=25, seed=seed, x3=3.6)
        self.sticky, self.limped, self.short_fold, self.big_flop = sticky, None, short_fold, big_flop

    def __call__(self, s):
        from bot.engine import weak_showdown
        from bot.chipzen.adapter import big_blind
        import eval7
        hole = "".join(map(str, s.hole_cards))
        valid = s.valid_actions
        r = self.rng.random()
        def to(x):
            return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(x)))
        if s.phase == "preflop":
            p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
            bb = big_blind(s.action_history, 100)
            eff = min(s.your_stack, s.opponent_stacks[0]) / bb
            allin_vs = s.opponent_stacks[0] == 0
            if allin_vs or s.to_call > 0.5 * (s.your_stack + s.to_call) and s.to_call > 4 * bb:
                return ("call", 0) if p <= (0.12 if eff <= 25 else 0.10) and "call" in valid else ("fold", 0)
            if s.to_call > 4 * bb:                           # facing our 3-bet (or a big raise short)
                if eff <= 25:
                    return ("call", 0) if p <= 0.12 and "call" in valid else ("fold", 0)
                if p <= 0.015 and "raise" in valid:
                    return "raise", s.max_raise
                cont = 0.30 if self.sticky else 0.13
                return ("call", 0) if p <= cont and "call" in valid else ("fold", 0)
            if s.to_call == bb // 2:                         # button, first in
                if self.short_fold and eff <= 15:            # S16 R1 vs Turing: <=15bb folds 20/25, limps 4, raises 1
                    if p <= 0.04 and "raise" in valid:
                        return to(2 * bb)
                    if p <= 0.20:
                        self.limped = s.hand_number
                        return ("call", 0)
                    return ("fold", 0)
                if eff <= 25:
                    if p <= 0.08 and r < 0.25 or 0.35 < p <= 0.44:
                        self.limped = s.hand_number
                        return ("call", 0)
                    return to(2.5 * bb) if p <= 0.35 and "raise" in valid else ("fold", 0)
                if p > 0.90:
                    return ("fold", 0)
                if p > 0.80 or r < 0.03:
                    self.limped = s.hand_number
                    return ("call", 0)
                return to(2.5 * bb) if "raise" in valid else ("call", 0)
            if s.to_call and self.limped == s.hand_number:   # limped, now raised
                return ("call", 0) if p <= 0.35 and "call" in valid else ("fold", 0)
            if not s.to_call:                                # big blind over a limp: raises 4bb ~20%
                return to(4 * bb) if p <= 0.20 and "raise" in valid else ("check", 0)
            if p <= 0.06 and "raise" in valid:               # big blind vs an open: 3-bets ~6% to 9bb
                return to(self.x3 * (s.to_call + bb))
            return ("call", 0) if p <= 0.53 and "call" in valid else ("fold", 0)
        cards = [eval7.Card(c) for c in [hole[:2], hole[2:]] + ["".join(map(str, [b])) for b in s.board]]
        made = eval7.handtype(eval7.evaluate(cards)) != "High Card"
        strong = not weak_showdown(cards[:2], cards[2:])
        street = {3: "flop", 4: "turn", 5: "river"}.get(len(s.board), "flop")
        if not s.to_call:
            if "raise" not in valid:
                return "check", 0
            if strong and r < 0.85 or made and r < 0.55 or r < 0.12:
                big = 0.45 if self.big_flop and street == "flop" else 0.2   # R2 vs stebin: half its flop bets ~pot
                return to((1.0 if self.rng.random() < big else 0.55) * s.pot)
            return "check", 0
        if strong and "raise" in valid and r < 0.05:
            return to(s.to_call + s.pot)
        frac = s.to_call / max(1, s.pot - s.to_call)
        i = {"flop": 0, "turn": 1, "river": 2}[street]
        if frac < 0.4 or self.sticky and frac < 0.8:
            ok = made and (i < 2 or r < 0.9) or r < (0.75, 0.45, 0.10)[i]
        elif frac < 0.8:
            ok = strong or made and r < (0.6, 0.3, 0.2)[i] or r < (0.1, 0.03, 0.02)[i]
        else:
            ok = strong and r < 0.9 or self.sticky and made and r < 0.3
        return ("call", 0) if ok and "call" in valid else ("fold", 0)


class TypeBot(Rule):
    """typeshii model from 114 public HU hands (3 practice + S16 R1, 2026-11-24): button limps ~58%, opens 2.5bb ~32%,
    folds ~10% (<=15bb: jams or folds); big blind vs an open calls ~37%, folds ~32%, 3-bets to 9bb ~26% (mid stacks call
    ~71%); raises 3.5bb over a limp ~50% deep; calls 3-bets (3/3). Postflop it never raised in 114 hands, bets first or when
    checked to a lot (flop 73%, turn 55%, river 53%, sizes 1/3 to pot), folds about half to 2/3-pot flop bets, 2/3 to pot,
    all 7 overbets it faced (flop/river), but called all 3 small turn bets. sticky: the adapting version (calls more)."""

    def __init__(self, seed, sticky=False, recent=False, raises=False):
        super().__init__(shove=0.40, call=0.15, open_=0.90, deep_bb=15, seed=seed, x3=3.6)
        self.sticky, self.limped, self.recent = sticky, None, recent   # recent: + S16 R2 vs UHbot (74 hands)
        self.raises = raises                         # S16 R3 vs Turing: jammed the turn over a bet with TT on A-A-4-7

    def __call__(self, s):
        from bot.engine import weak_showdown
        from bot.chipzen.adapter import big_blind
        import eval7
        hole = "".join(map(str, s.hole_cards))
        valid = s.valid_actions
        r = self.rng.random()
        def to(x):
            return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(x)))
        def call_or_fold(ok):
            return ("call", 0) if ok and "call" in valid else ("fold", 0)
        if s.phase == "preflop":
            p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
            bb = big_blind(s.action_history, 100)
            eff = min(s.your_stack, s.opponent_stacks[0]) / bb
            allin_vs = s.opponent_stacks[0] == 0
            if allin_vs or s.to_call > 0.5 * (s.your_stack + s.to_call) and s.to_call > 4 * bb:
                return call_or_fold(p <= (0.22 if self.sticky else 0.15))
            if s.to_call == bb // 2:                         # button, first in
                if eff <= 15:
                    jam = 0.80 if self.recent and eff <= 12 else 0.40   # R2: jammed 4/4 at <=11bb (incl 52o)
                    return ("raise", s.max_raise) if p <= jam and "raise" in valid else ("fold", 0)
                if p > 0.90:
                    return ("fold", 0)
                if r < (0.7 if p <= 0.20 else 0.25) and "raise" in valid:
                    return to(2.5 * bb)
                self.limped = s.hand_number
                return ("call", 0)
            if s.to_call > 4 * bb and not (self.recent and self.limped == s.hand_number):   # our 3-bet or a big raise
                jam, cont = (0.15, 0.40) if self.recent else (0.03, 0.60)  # R2: 3-bets jam 2, fold 2 (archive: call 3)
                if p <= jam and "raise" in valid:
                    return "raise", s.max_raise
                return call_or_fold(p <= cont)
            if s.to_call and self.limped == s.hand_number:   # limped, now raised (R2: call 6, fold 3, jam 1)
                if p <= (0.08 if self.recent else 0.03) and "raise" in valid:
                    return "raise", s.max_raise
                return call_or_fold(p <= (0.45 if self.recent else 0.50))
            if not s.to_call:                                # big blind over a limp
                if eff > 40:
                    return to(3.5 * bb) if p <= 0.50 and "raise" in valid else ("check", 0)
                if p <= 0.14 and "raise" in valid:
                    return "raise", s.max_raise
                return to(3.5 * bb) if p <= 0.28 and "raise" in valid else ("check", 0)
            if eff > 40:                                     # big blind vs an open (R2: folds 59%, 3-bets 12%)
                c = 0.55 if self.recent else 0.68
                if p <= (0.04 if self.recent else 0.05) and "raise" in valid:
                    return "raise", s.max_raise
                if (p <= (0.14 if self.recent else 0.18) or c - 0.06 < p <= c) and "raise" in valid:
                    return to(9 * bb)
                return call_or_fold(p <= c)
            return call_or_fold(p <= (0.60 if self.recent else 0.71))
        cards = [eval7.Card(c) for c in [hole[:2], hole[2:]] + ["".join(map(str, [b])) for b in s.board]]
        made = eval7.handtype(eval7.evaluate(cards)) != "High Card"
        strong = not weak_showdown(cards[:2], cards[2:])
        i = {3: 0, 4: 1, 5: 2}.get(len(s.board), 0)
        if not s.to_call:
            if "raise" not in valid:
                return "check", 0
            if strong and r < (1.0, 0.95, 0.95)[i] or made and r < (0.85, 0.6, 0.5)[i] or r < (0.6, 0.35, 0.3)[i]:
                q = self.rng.random()
                return to((1.0 if q < 0.42 else 0.66 if q < 0.75 else 0.33) * s.pot)
            return "check", 0
        frac = s.to_call / max(1, s.pot - s.to_call)
        st = self.sticky
        if self.raises and strong and i >= 1 and frac <= 1.1 and "raise" in valid and self.rng.random() < 0.35:
            return "raise", s.max_raise
        if frac < 0.45 and self.recent:                  # R2: folded all 4 small flop/turn bets vs UHbot
            ok = made and r < ((0.8, 0.7, 0.6) if not st else (0.95, 0.85, 0.75))[i] or r < ((0.25, 0.25, 0.1) if not st else (0.4, 0.4, 0.2))[i]
        elif frac < 0.45:
            ok = made and (i < 2 or r < 0.8) or r < ((0.5, 0.6, 0.2) if not st else (0.6, 0.7, 0.35))[i]
        elif frac < 0.75:
            mk = ((0.6, 0.45, 0.3) if not st else (0.8, 0.65, 0.5)) if self.recent else ((0.7, 0.5, 0.3) if not st else (0.9, 0.7, 0.5))
            ok = strong or made and r < mk[i] or r < ((0.15, 0.05, 0.0) if self.recent else (0.2, 0.1, 0.0))[i]
        elif frac <= 1.1:
            ok = strong and r < (1.0, 1.0, 0.9)[i] or made and r < ((0.4, 0.4, 0.0) if not st else (0.6, 0.6, 0.3))[i]
        else:
            ok = strong and r < (0.8, 0.9, 0.7)[i] or made and r < ((0.0, 0.3, 0.0) if not st else (0.3, 0.5, 0.2))[i]
        return call_or_fold(ok)


class ShadowBot(Rule):
    """Shadow model from 799 public HU hands (22 challenges since 2026-11-14, incl. S16 R1-R4). Button opens 2.5-2.7bb
    ~70% deep / ~55% mid and folds the rest (limps ~20% mid/short); big blind raises every limp (4bb deep), vs an open
    folds ~55%, calls ~28%, 3-bets ~17% deep; folds ~57% to 3-bets. Postflop it bets first or when checked to most of the
    time (flop 77%, turn 75%, river 88%), ~70% of flop bets are overbets (>110% pot), and it raises ~75% of small bets it
    faces. Its big bets and jams are bluff-heavy at showdown (about 1/3 air or board pair only).
    honest: the version that bluffs about half as much (the risk case for calling down)."""

    def __init__(self, seed, honest=False, jamcall=False, rejam=False, rtight=False, mini=False):
        super().__init__(shove=0.40, call=0.20, open_=0.70, deep_bb=12, seed=seed)
        self.honest, self.limped, self.opened = honest, None, None
        self.jamcall = jamcall                       # + S16 R5: calls postflop all-ins 6/9, 5 of 6 shown were air
        self.rejam, self.bet_at = rejam, None        # + S16 R6: re-raises over OUR raise of its bet were value (3 of 4)
        self.mini = mini                             # S16 R7 era: opens 2bb and folds ~30% of buttons
        self.rtight = rtight                         # river big bets at showdown were 85% pair+ (archive): few river bluffs

    def __call__(self, s):
        from bot.engine import weak_showdown
        from bot.chipzen.adapter import big_blind
        import eval7
        hole = "".join(map(str, s.hole_cards))
        valid, r = s.valid_actions, self.rng.random()
        bl = 0.5 if self.honest else 1.0
        def to(x):
            return ("raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(x)))) if "raise" in valid \
                else ("call", 0) if "call" in valid else ("check", 0)
        def cf(ok):
            return ("call", 0) if ok and "call" in valid else ("check", 0) if "check" in valid else ("fold", 0)
        if s.phase == "preflop":
            p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
            bb = big_blind(s.action_history, 100)
            eff = min(s.your_stack, s.opponent_stacks[0]) / bb
            if s.opponent_stacks[0] == 0 or s.to_call > 0.5 * (s.your_stack + s.to_call) and s.to_call > 4 * bb:
                return cf(p <= 0.22)
            if s.to_call == bb // 2:                          # button, first in
                if eff <= 12:
                    return ("raise", s.max_raise) if p <= 0.40 and "raise" in valid else cf(p <= 0.60)
                if p <= (0.70 if eff > 40 else 0.55):
                    self.opened = s.hand_number
                    return to((2.0 if self.mini else 2.5 if eff > 40 else 2.7) * bb)
                if eff <= 40 and p <= 0.75:
                    self.limped = s.hand_number
                    return ("call", 0)
                return ("fold", 0)
            if not s.to_call:                                 # big blind over a limp: raises (almost) always
                return to(4 * bb) if eff > 40 or r < 0.8 else ("check", 0)
            if self.opened == s.hand_number:                  # it opened, now 3-bet: folds ~57%
                if p <= 0.04 and "raise" in valid:
                    return "raise", s.max_raise
                return cf(p <= 0.30)
            if self.limped == s.hand_number:                  # limped, now raised: folds ~75%
                return cf(p <= 0.20)
            if eff > 40:                                      # big blind vs an open
                if p <= 0.17:
                    return to(3 * (s.to_call + bb))
                return cf(p <= 0.43)
            if eff > 15 and p <= 0.05:
                return to(3 * (s.to_call + bb))
            return cf(p <= 0.52)
        cards = [eval7.Card(c) for c in [hole[:2], hole[2:]] + ["".join(map(str, [b])) for b in s.board]]
        made = eval7.handtype(eval7.evaluate(cards)) != "High Card"
        strong = not weak_showdown(cards[:2], cards[2:])
        i = {3: 0, 4: 1, 5: 2}.get(len(s.board), 0)
        left = min(s.your_stack, s.opponent_stacks[0] + s.to_call)
        def size(over):
            x = (1.3 if over else 0.6) * s.pot
            return ("raise", s.max_raise) if x >= 0.6 * left and "raise" in valid else to(x)
        if not s.to_call:
            if "raise" not in valid:
                return "check", 0
            freq = (0.77, 0.75, 0.88)[i]
            air = freq * (0.85 if not self.honest else 0.4)
            if self.rtight and i == 2:
                air = 0.20
            if strong or made and r < freq or r < air:
                self.bet_at = (s.hand_number, len(s.board))
                return size(self.rng.random() < (0.71, 0.62, 0.54)[i])
            return "check", 0
        frac = s.to_call / max(1, s.pot - s.to_call)
        allin = s.opponent_stacks[0] == 0
        if self.rejam and self.bet_at == (s.hand_number, len(s.board)) and not allin:
            if strong or r < 0.08:                            # its bet got raised: re-raises value, rarely air
                return size(True)
            return cf(made and r < 0.45)
        if allin or s.to_call >= 0.6 * s.your_stack:
            if self.jamcall:
                return cf(strong or made and r < 0.7 or r < 0.55)
            return cf(strong or made and r < 0.40 * (1 if not self.honest else 0.7) or r < 0.08)
        if frac < 0.75:                                       # small/medium bets: raises ~75%
            if strong or made and r < 0.6 or r < 0.55 * bl:
                return size(True)
            return cf(made or r < 0.15)
        if strong and r < 0.7 or r < 0.30 * bl:              # big bets: raises ~50%, folds ~33%
            return size(True)
        return cf(strong or made and r < 0.55)


class AquaBot(Rule):
    """Aqua2 model from 3070 public HU hands (Aqua2 S16 947 + Aquaponic S15 2123, same engine). Button never limps:
    opens 2.3bb ~70% deep (2.0bb ~76% at 15-40bb), <=15bb jams ~55%. BB over a limp checks ~85%, iso-raises to 3.5bb.
    BB vs an open calls ~69%, 3-bets ~12%, folds ~19%. Opens then folds ~62% to a 3-bet. Postflop passive: bets flop
    28% (mostly 1/3 pot) / turn 22% (~60% pot) / river 13%, traps strong hands (check-call down 41-45% two pair+).
    Raises were two pair+ 90%. Folds ~60% to bets (flop half-pot 64-69%, flop big 75-81%, turn ~55%, river ~50%).
    sticky: calls more (adapting)."""

    def __init__(self, seed, sticky=False):
        super().__init__(shove=0.55, call=0.25, open_=0.70, deep_bb=15, seed=seed)
        self.sticky, self.opened = sticky, None

    def __call__(self, s):
        from bot.engine import weak_showdown, strong_class
        from bot.chipzen.adapter import big_blind
        import eval7
        hole = "".join(map(str, s.hole_cards))
        valid, r = s.valid_actions, self.rng.random()
        def to(x):
            return ("raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(x)))) if "raise" in valid \
                else ("call", 0) if "call" in valid else ("check", 0)
        def cf(ok):
            return ("call", 0) if ok and "call" in valid else ("check", 0) if "check" in valid else ("fold", 0)
        def jam():
            return ("raise", s.max_raise) if "raise" in valid else cf(True)
        k = 0.12 if self.sticky else 0.0
        if s.phase == "preflop":
            p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
            bb = big_blind(s.action_history, 100)
            eff = min(s.your_stack, s.opponent_stacks[0]) / bb
            if s.opponent_stacks[0] == 0 or s.to_call > 0.5 * (s.your_stack + s.to_call) and s.to_call > 4 * bb:
                return cf(p <= (0.15 if eff > 40 else 0.25 if eff > 15 else 0.40) + k / 2)
            if s.to_call == bb // 2:                          # button, first in: open or fold, never limps
                if eff <= 15:
                    if p <= 0.55:
                        return jam()
                    return ("fold", 0)
                if p <= (0.70 if eff > 40 else 0.76):
                    self.opened = s.hand_number
                    return to((2.3 if eff > 40 else 2.0) * bb)
                return ("fold", 0)
            if not s.to_call:                                 # big blind over a limp
                if eff <= 15 and p <= 0.40:
                    return jam()
                return to(3.5 * bb) if p <= 0.13 else ("check", 0)
            if self.opened == s.hand_number:                  # opened, now 3-bet: folds ~62%
                if p <= 0.03:
                    return jam()
                return cf(p <= 0.27 + k)
            if eff <= 15:
                return jam() if p <= 0.09 else cf(p <= 0.25)
            if p <= 0.12:                                     # big blind vs an open
                return to(3 * (s.to_call + bb))
            return cf(p <= 0.81)
        cards = [eval7.Card(c) for c in [hole[:2], hole[2:]] + ["".join(map(str, [b])) for b in s.board]]
        b = cards[2:]
        strong = strong_class(cards[:2], b) is not None
        good = not weak_showdown(cards[:2], b)
        made = eval7.handtype(eval7.evaluate(cards)) != "High Card" and eval7.evaluate(cards) >> 24 > eval7.evaluate(b) >> 24
        i = {3: 0, 4: 1, 5: 2}.get(len(s.board), 0)
        left = min(s.your_stack, s.opponent_stacks[0] + s.to_call)
        def size(x):
            x = x * s.pot
            return ("raise", s.max_raise) if x >= 0.6 * left and "raise" in valid else to(x)
        if not s.to_call:
            if "raise" not in valid:
                return "check", 0
            sz = (0.33 if self.rng.random() < 0.76 else 0.6, 0.6, 0.9)[i]
            if strong and r < (0.60, 0.60, 0.60)[i]:
                return size(sz)
            if good and r < (0.45, 0.35, 0.15)[i]:
                return size(sz)
            if made and r < (0.20, 0.12, 0.03)[i]:
                return size(sz)
            if not made and r < (0.22, 0.12, 0.07)[i]:
                return size(sz)
            return "check", 0
        frac = s.to_call / max(1, s.pot - s.to_call)
        if s.opponent_stacks[0] == 0 or s.to_call >= 0.6 * s.your_stack:
            return cf(strong or good and r < 0.35 + k)
        if strong and r < 0.45 and "raise" in valid:
            return size(1.0)
        if good and frac < 0.75 and r < 0.06 and "raise" in valid:
            return size(1.0)
        if frac < 0.45:
            return cf(strong or good and r < 0.95 or made and r < 0.55 + k or r < 0.28 + k)
        if frac < 0.75:
            return cf(strong or good and r < 0.85 + k or made and r < 0.30 + k or r < 0.07 + k / 2)
        return cf(strong or good and r < 0.70 + k or made and r < 0.18 + k or r < 0.03)


class PhineasBot(Rule):
    """Phineas-IV model from 3663 public HU hands (69 matches, S12-S16; S15-S16 602 hands agree). Button opens 2.5bb
    ~47% / limps ~45% / folds ~7% deep (mid: limps 60%, jams 6%; <=15bb folds 33%, jams 8%). BB over a limp checks
    ~59%, raises to 2.5bb ~37%. BB vs an open folds ~42%, calls ~37%, 3-bets ~15% (to ~2.6x), jams ~5% (mid 9%).
    Folds ~55% of opens to a 3-bet, ~63% of limps to a raise. Postflop bets flop 52% / turn 40% / river 40%, sizes
    50-75% pot (big 20-40%). Its raises were two pair+ 84% at showdown; river 45-75% bets made 91%, river big bets /
    jams polar (35% air). Facing bets: calls small ~78%, medium ~50%, big ~45%, overbets ~35%.
    sticky: calls big bets more (adapting)."""

    def __init__(self, seed, sticky=False, giveup=False):
        super().__init__(shove=0.40, call=0.25, open_=0.47, deep_bb=15, seed=seed)
        self.sticky, self.limped, self.opened = sticky, None, None
        # giveup (2026-11-28 QF read): after betting the flop and checking a turn that checks through, it folds 65% to
        # river bets (13 of 20): weak made hands call 35%, air 10%
        self.giveup, self.fbet, self.tact = giveup, None, None

    def __call__(self, s):
        from bot.engine import weak_showdown, strong_class
        from bot.chipzen.adapter import big_blind
        import eval7
        hole = "".join(map(str, s.hole_cards))
        valid, r = s.valid_actions, self.rng.random()
        def to(x):
            return ("raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(x)))) if "raise" in valid \
                else ("call", 0) if "call" in valid else ("check", 0)
        def cf(ok):
            return ("call", 0) if ok and "call" in valid else ("check", 0) if "check" in valid else ("fold", 0)
        def jam():
            return ("raise", s.max_raise) if "raise" in valid else cf(True)
        if s.phase == "preflop":
            p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
            bb = big_blind(s.action_history, 100)
            eff = min(s.your_stack, s.opponent_stacks[0]) / bb
            if s.opponent_stacks[0] == 0 or s.to_call > 0.5 * (s.your_stack + s.to_call) and s.to_call > 4 * bb:
                return cf(p <= (0.15 if eff > 40 else 0.25 if eff > 15 else 0.40) + (0.05 if self.sticky else 0))
            if s.to_call == bb // 2:                          # button, first in
                if eff <= 15:
                    if p <= 0.08:
                        return jam()
                    if p > 0.67:
                        return ("fold", 0)
                elif eff <= 40 and p <= 0.06:
                    return jam()
                if p > 0.93:
                    return ("fold", 0)
                if p <= 0.25 or r < (0.30 if eff > 40 else 0.05):
                    self.opened = s.hand_number
                    return to((3.8 if eff <= 15 else 2.5) * bb)
                self.limped = s.hand_number
                return ("call", 0)
            if not s.to_call:                                 # big blind over a limp
                if eff <= 40 and p <= 0.06:
                    return jam()
                if p <= 0.28 or r < 0.10:
                    return to(2.5 * bb)
                return ("check", 0)
            if self.opened == s.hand_number:                  # opened, now 3-bet: folds ~55%
                if p <= 0.05:
                    return jam() if eff <= 40 or r < 0.3 else to(2.3 * (s.to_call + 2.5 * bb))
                return cf(p <= 0.21)
            if self.limped == s.hand_number:                  # limped, now raised: folds ~63% deep
                if p <= 0.28 and r < 0.15:
                    return jam() if eff <= 40 else to(3 * s.to_call + bb)
                return cf(p <= (0.50 if eff > 40 else 0.55))
            if eff <= 40 and p <= (0.08 if eff > 15 else 0.12):
                return jam()
            if eff > 15 and (p <= 0.10 or 0.30 < p <= 0.35):  # big blind vs an open: 3-bets ~15% (polar)
                return to(2.6 * (s.to_call + bb))
            return cf(p <= (0.58 if eff > 15 else 0.34))
        cards = [eval7.Card(c) for c in [hole[:2], hole[2:]] + ["".join(map(str, [b])) for b in s.board]]
        b = cards[2:]
        strong = strong_class(cards[:2], b) is not None
        good = not weak_showdown(cards[:2], b)                 # top pair / overpair or better
        made = eval7.handtype(eval7.evaluate(cards)) != "High Card" and eval7.evaluate(cards) >> 24 > eval7.evaluate(b) >> 24
        i = {3: 0, 4: 1, 5: 2}.get(len(s.board), 0)
        left = min(s.your_stack, s.opponent_stacks[0] + s.to_call)
        def size(x):
            x = x * s.pot
            return ("raise", s.max_raise) if x >= 0.6 * left and "raise" in valid else to(x)
        if not s.to_call:
            if "raise" not in valid:
                return "check", 0
            big = self.rng.random() < (0.20, 0.38, 0.40)[i]
            if strong:
                if r < (0.90, 0.85, 0.80)[i]:
                    return size(0.9 if big else 0.62)
                return "check", 0
            if good and r < (0.80, 0.65, 0.50)[i]:
                return size(0.9 if big and i < 2 else 0.62)
            if made and r < (0.50, 0.30, 0.15)[i]:
                return size(0.62)
            if not made and r < (0.42, 0.28, 0.25)[i]:     # air: flop medium, later big (river polar)
                return size(0.62 if i == 0 else 0.9 if i == 1 else 1.0)
            return "check", 0
        frac = s.to_call / max(1, s.pot - s.to_call)
        k = 0.15 if self.sticky else 0.0
        if i == 1:
            self.tact = s.hand_number                     # it faced a turn bet: not a checked-through turn
        if self.giveup and i == 2 and self.fbet == s.hand_number and self.tact != s.hand_number and not strong \
                and s.to_call < 0.6 * s.your_stack:
            return cf(good and r < 0.6 or made and r < 0.35 or r < 0.10)
        if s.opponent_stacks[0] == 0 or s.to_call >= 0.6 * s.your_stack:
            return cf(strong or good and r < 0.5 + k)
        if strong and r < (0.55 if frac < 0.75 else 0.30) and "raise" in valid:
            return size(1.0)
        if good and frac < 0.75 and r < 0.12 and "raise" in valid:
            return size(1.0)
        if not made and r < 0.03 and "raise" in valid:
            return size(1.0)
        riv = 0.6 if i == 2 else 1.0                    # the river calls less with weak hands
        if frac < 0.45:
            return cf(made or r < 0.70 * riv)
        if frac < 0.75:
            return cf(good or made and r < 0.85 * riv + k or r < 0.35 * riv)
        if frac <= 1.1:
            return cf(strong or good and r < 0.97 or made and r < 0.85 * riv + k or r < 0.30 * riv)
        return cf(strong or good and r < 0.85 + k or made and r < 0.50 * riv + k or r < 0.12 * riv)


class PhineasGiveup(PhineasBot):
    """PhineasBot plus the QF give-up read (see PhineasBot.giveup): records its own flop and turn bets."""

    def __init__(self, seed, sticky=False):
        super().__init__(seed, sticky=sticky, giveup=True)

    def __call__(self, s):
        out = super().__call__(s)
        if s.phase != "preflop" and not s.to_call and out[0] == "raise":
            if len(s.board) == 3:
                self.fbet = s.hand_number
            elif len(s.board) == 4:
                self.tact = s.hand_number
        return out


class ApexBot(Rule):
    """Apex model from 579 public HU hands (16 challenges since 2026-11-17, incl. S16 R1-R6; 989 older hands agree).
    Button limps ~72% and opens ~28% (3bb deep / 2.2bb mid), almost never folds; <=15bb jams ~8%. Big blind
    min-raises every limp (to 2bb), vs an open calls ~80% / 3-bets ~16% / folds ~5%. Calls every 3-bet of its open,
    folds ~63% (deep) / ~42% (mid) of limps to a raise. Postflop bets flop 55% / turn 31% / river 22%, polar sizes:
    under 45% pot or overbet/jam. Its overbets and jams were pair+ at every showdown (30/30; flop jams with any pair).
    Facing bets it calls small ones ~85%, folds big ones ~60-70% (river 75%+ pot: 16/21 folds).
    sticky: the version that calls big bets more (adapting)."""

    def __init__(self, seed, sticky=False):
        super().__init__(shove=0.40, call=0.25, open_=0.28, deep_bb=15, seed=seed)
        self.sticky, self.limped, self.opened = sticky, None, None

    def __call__(self, s):
        from bot.engine import weak_showdown
        from bot.chipzen.adapter import big_blind
        import eval7
        hole = "".join(map(str, s.hole_cards))
        valid, r = s.valid_actions, self.rng.random()
        def to(x):
            return ("raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(x)))) if "raise" in valid \
                else ("call", 0) if "call" in valid else ("check", 0)
        def cf(ok):
            return ("call", 0) if ok and "call" in valid else ("check", 0) if "check" in valid else ("fold", 0)
        if s.phase == "preflop":
            p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
            bb = big_blind(s.action_history, 100)
            eff = min(s.your_stack, s.opponent_stacks[0]) / bb
            if s.opponent_stacks[0] == 0 or s.to_call > 0.5 * (s.your_stack + s.to_call) and s.to_call > 4 * bb:
                return cf(p <= (0.30 if self.sticky else 0.25))
            if s.to_call == bb // 2:                          # button, first in
                if eff <= 15 and p <= 0.08 and "raise" in valid:
                    return "raise", s.max_raise
                if p <= 0.28:
                    self.opened = s.hand_number
                    return to((3.0 if eff > 40 or eff <= 15 else 2.2) * bb)
                if p <= 0.99:
                    self.limped = s.hand_number
                    return ("call", 0)
                return ("fold", 0)
            if not s.to_call:                                 # big blind over a limp: min-raises always
                if eff <= 40 and p <= 0.10 and "raise" in valid and r < 0.5:
                    return "raise", s.max_raise
                return to(2 * bb)
            if self.opened == s.hand_number:                  # opened, now 3-bet: calls ~always
                if p <= 0.03 and "raise" in valid:
                    return "raise", s.max_raise
                return cf(True)
            if self.limped == s.hand_number:                  # limped, now raised: folds 63% deep / 42% mid
                return cf(p <= (0.55 if eff > 40 else 0.66) + (0.08 if self.sticky else 0))
            if eff <= 15 and p <= 0.06 and "raise" in valid:
                return "raise", s.max_raise
            if p <= 0.16 and eff > 15:                        # big blind vs an open
                return to(3 * (s.to_call + bb))
            return cf(p <= 0.95)
        cards = [eval7.Card(c) for c in [hole[:2], hole[2:]] + ["".join(map(str, [b])) for b in s.board]]
        made = eval7.handtype(eval7.evaluate(cards)) != "High Card"
        strong = not weak_showdown(cards[:2], cards[2:])
        i = {3: 0, 4: 1, 5: 2}.get(len(s.board), 0)
        left = min(s.your_stack, s.opponent_stacks[0] + s.to_call)
        def size(x):
            x = x * s.pot
            return ("raise", s.max_raise) if x >= 0.6 * left and "raise" in valid else to(x)
        if not s.to_call:
            if "raise" not in valid:
                return "check", 0
            if strong:                                        # value: overbet / jam (flop jams ~1 in 3)
                if r < (0.85, 0.60, 0.55)[i]:
                    if i == 0 and self.rng.random() < 0.35:
                        return "raise", s.max_raise
                    return size(1.3)
                return size(0.33) if r < 0.92 else ("check", 0)
            if made and r < (0.60, 0.35, 0.12)[i]:
                return size(1.3) if i == 0 and self.rng.random() < 0.35 else size(0.33)
            if r < (0.40, 0.18, 0.08)[i]:                      # air: small stabs only
                return size(0.33)
            return "check", 0
        frac = s.to_call / max(1, s.pot - s.to_call)
        if s.opponent_stacks[0] == 0 or s.to_call >= 0.6 * s.your_stack:
            return cf(strong or made and r < (0.35 if self.sticky else 0.2))
        if strong and r < 0.25 and "raise" in valid:
            return size(1.3)
        if frac < 0.45:
            return cf(made or r < 0.65)
        if frac < 0.75:
            return cf(made or r < 0.25)
        k = 0.15 if self.sticky else 0.0
        if i == 2:
            return cf(strong or made and r < 0.15 + k)
        return cf(strong or made and r < 0.40 + k or r < 0.05)


class MotoBot(Rule):
    """MOTONAKA model from 1936 public HU hands (33 challenges since 2026-11-14, incl. S16 R1-R4). Button opens 2.5bb
    ~84% deep / ~79% mid, limps ~10%, folds the rest (<=15bb: limps 55%, jams 20%); big blind checks ~79% of limps and
    raises 4bb with the rest, vs an open calls 61% deep / 72% mid / 85% short and almost never 3-bets; folds ~72% to
    3-bets and every deep raise of its limp. Postflop it bets ~40% when first or checked to, mostly small (<45% pot:
    flop 62%, turn/river ~89%), and its river bets are value (no air in 130 showdowns). It almost never raises. Facing
    bets it folds the flop a lot (55% vs half pot, 82% vs pot) but calls the turn ~60-80% and the river ~60%.
    sticky: the version that calls more (adapting)."""

    def __init__(self, seed, sticky=False):
        super().__init__(shove=0.40, call=0.20, open_=0.84, deep_bb=15, seed=seed)
        self.sticky, self.limped, self.opened = sticky, None, None

    def __call__(self, s):
        from bot.engine import weak_showdown
        from bot.chipzen.adapter import big_blind
        import eval7
        hole = "".join(map(str, s.hole_cards))
        valid, r = s.valid_actions, self.rng.random()
        def to(x):
            return ("raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(x)))) if "raise" in valid \
                else ("call", 0) if "call" in valid else ("check", 0)
        def cf(ok):
            return ("call", 0) if ok and "call" in valid else ("check", 0) if "check" in valid else ("fold", 0)
        if s.phase == "preflop":
            p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
            bb = big_blind(s.action_history, 100)
            eff = min(s.your_stack, s.opponent_stacks[0]) / bb
            if s.opponent_stacks[0] == 0 or s.to_call > 0.5 * (s.your_stack + s.to_call) and s.to_call > 4 * bb:
                return cf(p <= (0.28 if self.sticky else 0.22))
            if s.to_call == bb // 2:                          # button, first in
                if eff <= 15:
                    if p <= 0.20 and "raise" in valid:
                        return "raise", s.max_raise
                    if p <= 0.36:
                        self.opened = s.hand_number
                        return to(2.5 * bb)
                    if p <= 0.91:
                        self.limped = s.hand_number
                        return ("call", 0)
                    return ("fold", 0)
                if p <= (0.84 if eff > 40 else 0.79):
                    self.opened = s.hand_number
                    return to(2.5 * bb)
                if p <= 0.93:
                    self.limped = s.hand_number
                    return ("call", 0)
                return ("fold", 0)
            if not s.to_call:                                 # big blind over a limp
                if eff <= 15:
                    return ("raise", s.max_raise) if p <= 0.41 and "raise" in valid else ("check", 0)
                return to(4 * bb) if p <= (0.21 if eff > 40 else 0.28) else ("check", 0)
            if self.opened == s.hand_number:                  # opened, now 3-bet: folds ~72%
                if p <= 0.04 and "raise" in valid:
                    return "raise", s.max_raise
                return cf(p <= (getattr(self, "f3c", None) or (0.30 if self.sticky else 0.24)))
            if self.limped == s.hand_number:                  # limped, now raised
                return cf(eff <= 15 or p <= 0.05)
            if eff <= 15 and p <= 0.03 and "raise" in valid:
                return "raise", s.max_raise
            c = 0.61 if eff > 40 else 0.72 if eff > 15 else 0.85
            return cf(p <= c + (0.08 if self.sticky else 0))
        cards = [eval7.Card(c) for c in [hole[:2], hole[2:]] + ["".join(map(str, [b])) for b in s.board]]
        board = cards[2:]
        t, bt = eval7.evaluate(cards) >> 24, eval7.evaluate(board) >> 24
        weak = weak_showdown(cards[:2], board)
        k = 0 if t >= 2 and t > bt and not weak else 1 if not weak else 2 if t > bt else 3   # strong / top pair / weak / air
        i = {3: 0, 4: 1, 5: 2}.get(len(s.board), 0)
        if not s.to_call:
            if "raise" not in valid:
                return "check", 0
            f = ((0.8, 0.6, 0.45, 0.25), (0.85, 0.65, 0.35, 0.12), (0.85, 0.6, 0.1, 0.0))[i][k]
            if r < f:
                small = self.rng.random() < (0.62, 0.88, 0.89)[i]
                return to((0.33 if small else 0.6) * s.pot)
            return "check", 0
        frac = s.to_call / max(1, s.pot - s.to_call)
        sz = 0 if frac < 0.45 else 1 if frac < 0.75 else 2
        if k == 0 and r < 0.03 and "raise" in valid:
            return to(3 * s.to_call + s.pot)
        call = {0: ((1, 1, .95), (.95, .6, .15), (.5, .2, .04)),        # flop: [hand][size]
                1: ((1, 1, 1), (1, .9, .6), (.8, .45, .25)),
                2: ((1, 1, 1), (1, .95, .75), (.6, .5, .3))}[i][min(k, 2)]
        ok = r < call[sz] if k < 3 else r < ((.4, .12, .03), (.35, .15, .08), (.12, .05, .02))[i][sz]
        if self.sticky and not ok:
            ok = self.rng.random() < 0.2
        return cf(ok)


class DT13Bot(Rule):
    """Deep_Thought-v13 model from its 2 public S16 HU matches (128 hands, 2026-11-24): a nit. Big blind folds ~95% to
    any open (2bb or 3.5bb), 3-bets ~4%; button folds ~70% deep, opens 2bb ~22%, limps ~5% (mid stacks limps ~20%);
    folds to 3-bets (2/2). Postflop passive: bets first ~15-25% (mostly value, 50-75% pot), check-raises strong hands,
    folds ~55% to overbets but calls down any decent pair (called jams with top pair). sticky: calls more."""

    def __init__(self, seed, sticky=False, tight=False, r4=False, r5=False):
        super().__init__(shove=0.10, call=0.10, open_=0.22, deep_bb=15, seed=seed)
        self.sticky, self.flag = sticky, (None, None)
        self.r5 = r5                                 # + S16 R5 vs Turing (89 hands): button opens ~45-50% (2bb), small bets get called
        r4 = r4 or r5
        self.r4 = r4                                 # + S16 R4 (248 hands): <=15bb never jams (0/12), BB folds 92%; limp-fold 5/5
        tight = tight or r4
        self.tight = tight                           # + S16 R3 (184 hands): BB folded 55/57 deep+mid opens

    def __call__(self, s):
        from bot.engine import weak_showdown
        from bot.chipzen.adapter import big_blind
        import eval7
        hole = "".join(map(str, s.hole_cards))
        valid = s.valid_actions
        r = self.rng.random()
        def to(x):
            return "raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(x)))
        def call_or_fold(ok):
            return ("call", 0) if ok and "call" in valid else ("fold", 0)
        if s.phase == "preflop":
            p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
            bb = big_blind(s.action_history, 100)
            eff = min(s.your_stack, s.opponent_stacks[0]) / bb
            prev = self.flag[1] if self.flag[0] == s.hand_number else None
            if s.opponent_stacks[0] == 0 or s.to_call > 0.5 * (s.your_stack + s.to_call) and s.to_call > 4 * bb:
                return call_or_fold(p <= (0.14 if self.sticky else 0.10))
            if s.to_call == bb // 2:                         # button, first in
                if eff <= 15:
                    return ("raise", s.max_raise) if p <= (0.03 if self.r4 else 0.12) and "raise" in valid else ("fold", 0)
                op, lp = (0.22, 0.27) if eff > 40 else (0.26, 0.47)
                if self.r5:
                    op, lp = (0.48, 0.60) if eff > 40 else (0.42, 0.54)
                if p <= op and "raise" in valid:
                    self.flag = (s.hand_number, "open")
                    return to(2 * bb)
                if p <= lp:
                    self.flag = (s.hand_number, "limp")
                    return ("call", 0)
                return ("fold", 0)
            if prev in ("open", "3bet"):                     # our raise was re-raised (2/2 folds)
                if p <= 0.03 and "raise" in valid:
                    return "raise", s.max_raise
                return call_or_fold(p <= (0.08 if self.sticky else 0.05) or prev == "3bet" and p <= 0.04)
            if prev == "limp":                               # limped, then iso-raised
                if p <= 0.03 and "raise" in valid:
                    return "raise", s.max_raise
                return call_or_fold(p <= (((0.07 if self.sticky else 0.04)) if self.r4 else 0.10))
            if not s.to_call:                                # big blind over a limp
                if eff <= 40 and p <= 0.20 and "raise" in valid:
                    self.flag = (s.hand_number, "open")
                    return to(3 * bb)
                return "check", 0
            if eff <= 15:                                    # big blind vs an open
                return call_or_fold(p <= ((0.12 if self.sticky else 0.08) if self.r4 else 0.20))
            if p <= (0.025 if self.tight else 0.04) and "raise" in valid:
                self.flag = (s.hand_number, "3bet")
                return to(2.6 * (s.to_call + bb))
            return call_or_fold(p <= ((0.07 if self.sticky else 0.05) if self.tight else (0.10 if self.sticky else 0.08)))
        cards = [eval7.Card(c) for c in [hole[:2], hole[2:]] + ["".join(map(str, [b])) for b in s.board]]
        made = eval7.handtype(eval7.evaluate(cards)) != "High Card"
        strong = not weak_showdown(cards[:2], cards[2:])
        i = {3: 0, 4: 1, 5: 2}.get(len(s.board), 0)
        if not s.to_call:
            if "raise" not in valid:
                return "check", 0
            if strong and r < 0.45 or made and r < 0.12 or r < 0.04:
                return to((0.5 if self.rng.random() < 0.5 else 0.7) * s.pot)
            return "check", 0
        frac = s.to_call / max(1, s.pot - s.to_call)
        st = 0.15 if self.sticky else 0.0
        if strong and "raise" in valid and r < 0.35 and i < 2 and s.opponent_stacks[0]:
            return to(3 * s.to_call + (s.pot - s.to_call))
        if frac < 0.45:
            ok = made or r < (0.45 if self.r5 else 0.35) + st
        elif frac < 0.8:
            ok = strong or made and r < 0.75 + st or r < 0.12 + st
        elif frac <= 1.2:
            ok = strong or made and r < 0.55 + st or r < 0.06
        else:
            ok = strong and r < 0.9 or made and r < 0.40 + st or r < 0.03
        return call_or_fold(ok)


class StatBot(Rule):
    """A heads-up model driven by a parameter dict fitted from public replay stats (S17 scouting, 2026-11-30).
    Preflop shares are hand-strength thresholds (top p of hands). Postflop: four hand tiers (strong = two pair+ of
    its own, good = top pair/overpair, made = any other pair above the board, air), a bet share per tier when first
    to act, and a continue share per tier against small (<45% pot), medium (45-110%) and big (>110%) bets.
    P keys (defaults in DEF): see DEF."""

    DEF = dict(open_d=0.70, open_m=0.70, limp_d=0.0, limp_m=0.0, size_d=2.5, size_m=2.2, jam_s=0.40, limp_s=0.0,
               bbiso=0.15, iso_to=3.5, bbdef_d=0.70, bbdef_m=0.65, bbdef_s=0.35, bb3_d=0.08, bb3_m=0.05, bbjam_m=0.0,
               bbjam_s=0.15, x3=3.2, f3cont=0.45, f3jam=0.04, limpcont=0.45, calljam_d=0.12, calljam_m=0.20,
               calljam_s=0.35,
               bet=((0.85, 0.70, 0.45, 0.35), (0.80, 0.55, 0.30, 0.25), (0.75, 0.45, 0.15, 0.15)),  # flop/turn/river
               bet_np=None,                                   # not-aggressor bet shares (None: bet * 0.6)
               bsize=(0.6, 0.7, 0.8), raise_strong=0.30,
               cont=((1.0, 0.95, 0.75, 0.40), (1.0, 0.85, 0.55, 0.20), (0.95, 0.65, 0.30, 0.08)))  # small/med/big

    def __init__(self, seed, **P):
        super().__init__(shove=0.4, call=0.2, open_=0.7, deep_bb=15, seed=seed)
        self.P = dict(self.DEF, **P)
        self.flag, self.aggr_hand = (None, None), None

    def __call__(self, s):
        from bot.engine import weak_showdown
        from bot.chipzen.adapter import big_blind
        import eval7
        P, hole, valid, r = self.P, "".join(map(str, s.hole_cards)), s.valid_actions, self.rng.random()
        def to(x):
            return ("raise", max(min(s.min_raise, s.max_raise), min(s.max_raise, int(x)))) if "raise" in valid \
                else ("call", 0) if "call" in valid else ("check", 0)
        def cf(ok):
            return ("call", 0) if ok and "call" in valid else ("check", 0) if "check" in valid else ("fold", 0)
        def jam():
            return ("raise", s.max_raise) if "raise" in valid else cf(True)
        bb = big_blind(s.action_history, 100)
        eff = min(s.your_stack, s.opponent_stacks[0]) / bb
        dep = "d" if eff > 40 else "m" if eff > 15 else "s"
        if s.phase == "preflop":
            p = self.pct[self.INDEX[self.hand_class(self.parse(hole))]]
            prev = self.flag[1] if self.flag[0] == s.hand_number else None
            if s.opponent_stacks[0] == 0 or s.to_call > 0.5 * (s.your_stack + s.to_call) and s.to_call > 4 * bb:
                return cf(p <= P["calljam_" + dep])
            if s.to_call == bb // 2:                                  # button, first in
                if dep == "s":
                    if p <= P["jam_s"]:
                        return jam()
                    return ("call", 0) if p <= P["jam_s"] + P["limp_s"] else ("fold", 0)
                o, l = (P["open_d"], P["limp_d"]) if dep == "d" else (P["open_m"], P["limp_m"])
                if p <= o:
                    self.flag = (s.hand_number, "open")
                    return to(P["size_" + ("d" if dep == "d" else "m")] * bb)
                if p <= o + l:
                    self.flag = (s.hand_number, "limp")
                    return ("call", 0)
                return ("fold", 0)
            o, l = (P["open_d"], P["limp_d"]) if dep == "d" else (P["open_m"], P["limp_m"])
            if prev in ("open", "3bet"):                              # our raise was re-raised: f3cont / f3jam are
                if p <= P["f3jam"] * o:                               # shares of its own opening range
                    return jam()
                return cf(p <= P["f3cont"] * (o if prev == "open" else P["bb3_" + dep] if dep != "s" else 1))
            if prev == "limp":                                        # limped, then iso-raised: limpcont is a share
                if p <= 0.03:                                         # of its limping range
                    return jam()
                return cf(p <= o + P["limpcont"] * l)
            if not s.to_call:                                         # big blind over a limp
                if p <= P["bbiso"]:
                    self.flag = (s.hand_number, "open")
                    return to(P["iso_to"] * bb)
                return "check", 0
            if dep != "d" and p <= P["bbjam_" + dep]:                  # big blind vs an open
                return jam()
            if dep != "s" and p <= P["bb3_" + dep]:
                self.flag = (s.hand_number, "3bet")
                return to(P["x3"] * (s.to_call + bb))
            return cf(p <= P["bbdef_" + dep])
        cards = [eval7.Card(c) for c in [hole[:2], hole[2:]] + ["".join(map(str, [b])) for b in s.board]]
        b = cards[2:]
        t, bt = eval7.evaluate(cards) >> 24, eval7.evaluate(b) >> 24
        if t <= bt:
            tier = 3
        elif t >= 2:
            tier = 0
        else:
            tier = 2 if weak_showdown(cards[:2], b) else 1
        i = {3: 0, 4: 1, 5: 2}.get(len(s.board), 0)
        left = min(s.your_stack, s.opponent_stacks[0] + s.to_call)
        def size(x):
            x = x * s.pot
            return ("raise", s.max_raise) if x >= 0.6 * left and "raise" in valid else to(x)
        if not s.to_call:
            if "raise" not in valid:
                return "check", 0
            me_aggr = self.aggr_hand == s.hand_number or self.flag[0] == s.hand_number and self.flag[1] in ("open", "3bet")
            tab = P["bet"] if me_aggr else (P["bet_np"] or tuple(tuple(x * 0.6 for x in row) for row in P["bet"]))
            if r < tab[i][tier]:
                self.aggr_hand = s.hand_number
                return size(P["bsize"][i])
            return "check", 0
        frac = s.to_call / max(1, s.pot - s.to_call)
        if tier == 0 and r < P["raise_strong"] and "raise" in valid and s.opponent_stacks[0]:
            self.aggr_hand = s.hand_number
            return size(1.0)
        tab = P["cont_st"][i] if P.get("cont_st") else P["cont"]
        c = tab[0 if frac < 0.45 else 1 if frac <= 1.1 else 2]
        if s.opponent_stacks[0] == 0 or s.to_call >= 0.6 * s.your_stack:
            c = tab[2]
        return cf(self.rng.random() < c[tier])


S17_MODELS = {   # StatBot parameters fitted from public HU replays (S17 Tuesday scouting, 2026-11-30)
    # SHADOW_REAPER: 20 HU / 1042 hands. Nit preflop (button folds ~66%, BB folds 74-84% to opens), limp-folds to isos
    # deep (11/11); sticky flop (calls ~76% of half-to-pot bets), turn ~60%, river ~50%; its 0.82-pot river bets were
    # all top pair+ (26/26 shown), small river bets ~15% air.
    "srp": dict(open_d=0.25, limp_d=0.10, size_d=2.5, open_m=0.15, limp_m=0.17, size_m=2.0, jam_s=0.10, limp_s=0.15,
                bbiso=0.21, bbdef_d=0.17, bb3_d=0.02, bbdef_m=0.21, bb3_m=0.02, bbdef_s=0.26, bbjam_s=0.0, x3=3.0,
                f3cont=0.60, f3jam=0.10, limpcont=0.15, calljam_d=0.08, calljam_m=0.12, calljam_s=0.25,
                bet=((0.95, 0.85, 0.50, 0.35), (0.95, 0.85, 0.50, 0.30), (0.95, 0.90, 0.35, 0.08)),
                bet_np=((0.60, 0.40, 0.15, 0.10), (0.40, 0.20, 0.03, 0.02), (0.60, 0.40, 0.05, 0.03)),
                bsize=(0.82, 0.82, 0.82), raise_strong=0.12,
                cont_st=(((1.0, 1.0, 0.90, 0.50), (1.0, 1.0, 0.95, 0.65), (0.9, 0.40, 0.10, 0.0)),
                         ((1.0, 1.0, 0.90, 0.60), (1.0, 0.90, 0.60, 0.25), (0.9, 0.60, 0.30, 0.05)),
                         ((1.0, 1.0, 0.95, 0.70), (1.0, 0.85, 0.45, 0.10), (0.9, 0.50, 0.15, 0.02)))),
    # Deep_Thought-v22: 4 HU / 172 hands (new, small sample). Button opens 2.5bb 83% deep / 72% mid, short jams ~65%;
    # BB defends 58% deep (3-bets 11% to ~8.75bb), 50% mid, folds 81% short; folds 5/7 to 3-bets. Bets the flop
    # 83-100% first in, turn ~50%, river ~35%; folded 7/9 to turn/river bets.
    "dt22": dict(open_d=0.83, open_m=0.72, size_d=2.5, size_m=2.5, jam_s=0.65, bbiso=0.27, bbdef_d=0.58, bb3_d=0.11,
                 bbdef_m=0.50, bb3_m=0.08, bbdef_s=0.19, bbjam_s=0.06, x3=3.5, f3cont=0.29, f3jam=0.04,
                 limpcont=0.40, calljam_d=0.10, calljam_m=0.15, calljam_s=0.30,
                 bet=((1.0, 0.95, 0.85, 0.75), (0.90, 0.70, 0.40, 0.30), (0.90, 0.60, 0.20, 0.15)),
                 bet_np=((1.0, 0.95, 0.85, 0.80), (0.70, 0.50, 0.30, 0.20), (0.70, 0.40, 0.10, 0.10)),
                 bsize=(0.75, 0.75, 1.5), raise_strong=0.20,
                 cont_st=(((1.0, 0.90, 0.60, 0.30), (1.0, 0.85, 0.50, 0.20), (0.9, 0.50, 0.15, 0.03)),
                          ((1.0, 0.70, 0.30, 0.05), (1.0, 0.70, 0.30, 0.05), (0.9, 0.40, 0.10, 0.0)),
                          ((0.95, 0.60, 0.20, 0.03), (0.95, 0.60, 0.20, 0.03), (0.9, 0.40, 0.10, 0.0)))),
    # Deep_Thought-v22 refit after its S17 R1 loss to Alex_Bot (82 hands, 2026-12-01): calls 3-bets 10/13, BB calls
    # ~64-75% vs opens (3-bets 0-7%); donk-leads 93% of flops OOP, calls ~80% of flop bets but folded 14/14 to turn and
    # river bets; river bets 0.9-1.5 pot.
    "dt22b": dict(open_d=0.74, open_m=0.75, size_d=2.5, size_m=2.5, jam_s=0.50, bbiso=0.0, bbdef_d=0.71, bb3_d=0.06,
                  bbdef_m=0.75, bb3_m=0.02, bbdef_s=0.33, bbjam_s=0.33, x3=3.2, f3cont=0.75, f3jam=0.04,
                  limpcont=0.40, calljam_d=0.10, calljam_m=0.15, calljam_s=0.30,
                  bet=((1.0, 0.95, 0.85, 0.75), (0.90, 0.70, 0.45, 0.40), (0.90, 0.60, 0.25, 0.20)),
                  bet_np=((1.0, 0.95, 0.90, 0.90), (0.60, 0.40, 0.20, 0.15), (0.60, 0.40, 0.10, 0.10)),
                  bsize=(0.75, 0.40, 1.5), raise_strong=0.15,
                  cont_st=(((1.0, 0.95, 0.85, 0.55), (1.0, 0.95, 0.80, 0.45), (0.9, 0.60, 0.25, 0.05)),
                           ((1.0, 0.55, 0.15, 0.0), (1.0, 0.50, 0.10, 0.0), (0.9, 0.35, 0.05, 0.0)),
                           ((0.95, 0.50, 0.10, 0.0), (0.95, 0.45, 0.10, 0.0), (0.9, 0.35, 0.05, 0.0)))),
    # SF1: first ever match, S17 R1 win vs BOTV8 (63 hands, 2026-12-01; weak evidence). Button raises 2.5bb 69% / limps
    # 31% deep, limps 56% mid (2bb opens); limp-folds 4/5 to iso-raises; BB checks limps, calls ~50% vs opens, 3-bets
    # ~8% to 8.75bb; called 3/3 3-bets deep. Postflop folds 14/15 to half-pot+ flop bets; stabs limped flops IP,
    # checks ~86% OOP; small turn bets (0.33), river 0.33-1.25 pot (2/2 strong shown).
    "sf1": dict(open_d=0.69, limp_d=0.31, size_d=2.5, open_m=0.44, limp_m=0.56, size_m=2.0, jam_s=0.35, limp_s=0.30,
                bbiso=0.03, bbdef_d=0.62, bb3_d=0.08, bbdef_m=0.54, bb3_m=0.07, bbdef_s=0.30, bbjam_s=0.15, x3=3.5,
                f3cont=0.80, f3jam=0.10, limpcont=0.20, calljam_d=0.10, calljam_m=0.15, calljam_s=0.30,
                bet=((0.85, 0.65, 0.45, 0.40), (0.85, 0.60, 0.35, 0.30), (0.85, 0.55, 0.15, 0.15)),
                bet_np=((0.70, 0.40, 0.15, 0.10), (0.60, 0.40, 0.20, 0.20), (0.50, 0.20, 0.05, 0.0)),
                bsize=(0.5, 0.33, 1.0), raise_strong=0.20,
                cont_st=(((1.0, 0.80, 0.40, 0.10), (1.0, 0.50, 0.10, 0.03), (0.9, 0.35, 0.05, 0.0)),
                         ((1.0, 0.85, 0.50, 0.10), (1.0, 0.75, 0.35, 0.05), (0.9, 0.45, 0.15, 0.0)),
                         ((1.0, 0.80, 0.40, 0.05), (1.0, 0.70, 0.30, 0.03), (0.9, 0.45, 0.10, 0.0)))),
    # CastleRook: 6 HU / 289 hands, all vs house bots (weak evidence). Button raises 2.5bb 59-74%, limps 15-27%;
    # BB checks 97% over limps, defends ~56% deep; bets first in 68-100% on the flop, ~65% turn, ~25% river; folds
    # 62% to half-pot flop bets, 83% to overbets, 4/4 to turn bets.
    "rook": dict(open_d=0.59, limp_d=0.27, size_d=2.5, open_m=0.74, limp_m=0.15, size_m=2.5, jam_s=0.40, limp_s=0.40,
                 bbiso=0.03, bbdef_d=0.56, bb3_d=0.0, bbdef_m=0.43, bb3_m=0.14, bbjam_m=0.0, bbdef_s=0.30, bbjam_s=0.35,
                 f3cont=0.80, f3jam=0.20, limpcont=0.70, calljam_d=0.15, calljam_m=0.25, calljam_s=0.40,
                 bet=((1.0, 0.95, 0.90, 0.80), (0.90, 0.70, 0.50, 0.40), (0.60, 0.30, 0.20, 0.15)),
                 bet_np=((1.0, 0.90, 0.80, 0.70), (0.60, 0.40, 0.20, 0.10), (0.50, 0.20, 0.10, 0.10)),
                 bsize=(0.5, 0.5, 0.66), raise_strong=0.25,
                 cont_st=(((1.0, 1.0, 0.85, 0.60), (1.0, 0.65, 0.25, 0.05), (0.9, 0.30, 0.05, 0.0)),
                          ((1.0, 0.55, 0.15, 0.0), (1.0, 0.50, 0.10, 0.0), (0.9, 0.30, 0.05, 0.0)),
                          ((1.0, 0.65, 0.25, 0.0), (1.0, 0.60, 0.20, 0.0), (0.9, 0.40, 0.10, 0.0)))),
    # BOT777: 13 HU / 518 hands, 12-1 vs mostly weak bots. Button raises 2.5bb ~80%, limps ~14%, short stacks fold
    # 75%; BB iso-raises 26% of limps, defends ~48% vs opens (3-bets 8% to 9bb); folds 10/11 to 3-bets and 6/6 after
    # limp-iso. Postflop fit-or-fold: almost never bets the flop (3-10%), folds ~90% to ANY flop bet (33 spots), 85% to
    # half-pot turn bets; bets the river 1-1.55x pot, and those were 56/60 two pair+ at showdown.
    "b777": dict(open_d=0.79, limp_d=0.15, size_d=2.5, open_m=0.82, limp_m=0.13, size_m=2.5, jam_s=0.0, limp_s=0.25,
                 bbiso=0.26, bbdef_d=0.48, bb3_d=0.08, bbdef_m=0.67, bb3_m=0.0, bbdef_s=0.40, bbjam_s=0.20, x3=3.6,
                 f3cont=0.09, f3jam=0.02, limpcont=0.05, calljam_d=0.10, calljam_m=0.15, calljam_s=0.30,
                 bet=((0.15, 0.03, 0.02, 0.01), (0.60, 0.30, 0.10, 0.05), (1.0, 0.60, 0.15, 0.04)),
                 bet_np=((0.30, 0.10, 0.05, 0.03), (0.40, 0.15, 0.05, 0.03), (1.0, 0.50, 0.15, 0.05)),
                 bsize=(1.0, 0.67, 1.55), raise_strong=0.15,
                 cont_st=(((0.60, 0.10, 0.0, 0.0), (0.55, 0.08, 0.0, 0.0), (0.50, 0.05, 0.0, 0.0)),
                          ((0.80, 0.30, 0.05, 0.0), (0.75, 0.15, 0.03, 0.0), (0.70, 0.40, 0.10, 0.0)),
                          ((1.0, 0.70, 0.40, 0.10), (1.0, 0.60, 0.30, 0.05), (0.9, 0.50, 0.20, 0.0)))),
    # EightyFiveEdge-v410 (S17 Wed scouting): 6 HU / 181 hands, 5-1 (lost to PHILLIP-V3-S). Button limps ~50%, raises
    # 2.5bb ~50%, never folds; BB checks 86-97% over limps, calls 69% vs opens, never 3-bets; folds 70%+ to an iso after
    # its limp, calls 5/5 3-bets. Every bet is 0.66 pot. Calls ~60% of 2/3-pot flop/turn bets, folds 60% to pot-size
    # flop bets; river bets 16/26 two pair+ (4 air); river calls include weak pairs and air.
    "e85": dict(open_d=0.47, limp_d=0.53, size_d=2.5, open_m=0.52, limp_m=0.48, size_m=2.5, jam_s=0.30, limp_s=0.70,
                bbiso=0.05, bbdef_d=0.69, bb3_d=0.0, bbdef_m=0.67, bb3_m=0.0, bbdef_s=1.0, bbjam_s=0.0,
                f3cont=1.0, f3jam=0.05, limpcont=0.30, calljam_d=0.15, calljam_m=0.25, calljam_s=0.45,
                bet=((0.90, 0.60, 0.35, 0.30), (0.90, 0.70, 0.50, 0.40), (0.95, 0.70, 0.35, 0.15)),
                bet_np=((0.90, 0.60, 0.40, 0.35), (0.70, 0.40, 0.15, 0.10), (0.90, 0.50, 0.20, 0.15)),
                bsize=(0.66, 0.66, 0.66), raise_strong=0.10,
                cont_st=(((1.0, 0.95, 0.80, 0.45), (1.0, 0.90, 0.70, 0.40), (0.9, 0.40, 0.15, 0.03)),
                         ((1.0, 0.95, 0.75, 0.40), (1.0, 0.85, 0.65, 0.35), (0.9, 0.40, 0.15, 0.03)),
                         ((1.0, 0.85, 0.55, 0.20), (1.0, 0.75, 0.45, 0.15), (1.0, 0.80, 0.50, 0.15)))),
    # Michisistema (S17 Wed scouting): new 2026-11-29, 7 HU / 341 hands, 5-2 vs house-level bots. Button opens 3bb
    # 66-75%, folds the rest; BB isos 29% of limps, defends 58-63% vs opens (3-bets 5%); calls 4/4 3-bets. Very
    # fit-or-fold postflop: folds 48/55 to our bets (90% to flop overbets, 75% to half-pot), bets ~73% of flops as
    # raiser (0.66 to 1.5 pot), ~45% turn, ~35% river.
    "mich": dict(open_d=0.66, limp_d=0.06, size_d=3.0, open_m=0.71, limp_m=0.02, size_m=3.0, jam_s=0.35, limp_s=0.0,
                 bbiso=0.29, bbdef_d=0.63, bb3_d=0.05, bbdef_m=0.53, bb3_m=0.0, bbdef_s=0.85, bbjam_s=0.14,
                 f3cont=0.90, f3jam=0.05, limpcont=0.50, calljam_d=0.10, calljam_m=0.20, calljam_s=0.35,
                 bet=((1.0, 0.85, 0.70, 0.65), (0.90, 0.60, 0.35, 0.30), (0.80, 0.40, 0.15, 0.20)),
                 bet_np=((0.90, 0.60, 0.40, 0.35), (0.80, 0.40, 0.20, 0.15), (0.70, 0.30, 0.05, 0.10)),
                 bsize=(0.90, 1.0, 0.62), raise_strong=0.10,
                 cont_st=(((1.0, 0.60, 0.25, 0.03), (1.0, 0.50, 0.10, 0.0), (0.8, 0.30, 0.0, 0.0)),
                          ((1.0, 0.45, 0.05, 0.0), (1.0, 0.40, 0.05, 0.0), (0.8, 0.30, 0.0, 0.0)),
                          ((0.9, 0.30, 0.0, 0.0), (0.9, 0.30, 0.0, 0.0), (0.9, 0.30, 0.0, 0.0)))),
    # Jesus (S17 Wed scouting): 10 HU since 11-20 / 365 hands, 5-5. Button raises 2.5bb 58%, limps 36%; BB isos 72% of
    # limps deep, defends ~77% vs opens (3-bets 15% to 8bb); folds 6/9 to 3-bets, 79% to an iso after its limp.
    # Aggressive postflop: donk-leads 72% of flops OOP, raises ~25% of half-pot flop bets, bets 0.33-0.75 pot; folds
    # 60%+ to pot-size flop bets and 70-86% to big turn/river bets; small river bets 7/13 air.
    "jesus": dict(open_d=0.58, limp_d=0.36, size_d=2.5, open_m=0.42, limp_m=0.36, size_m=2.2, jam_s=0.50, limp_s=0.10,
                  bbiso=0.72, bbdef_d=0.77, bb3_d=0.15, bbdef_m=0.61, bb3_m=0.17, bbjam_m=0.06, bbdef_s=0.75,
                  bbjam_s=0.50, x3=3.2, f3cont=0.33, f3jam=0.05, limpcont=0.20, calljam_d=0.15, calljam_m=0.25,
                  calljam_s=0.40,
                  bet=((0.90, 0.60, 0.40, 0.40), (0.90, 0.60, 0.40, 0.35), (0.80, 0.40, 0.15, 0.35)),
                  bet_np=((0.95, 0.80, 0.70, 0.65), (0.80, 0.60, 0.40, 0.35), (0.60, 0.30, 0.10, 0.25)),
                  bsize=(0.5, 0.5, 0.45), raise_strong=0.90,
                  cont_st=(((1.0, 0.95, 0.80, 0.50), (1.0, 0.85, 0.60, 0.35), (1.0, 0.70, 0.50, 0.25)),
                           ((1.0, 0.95, 0.80, 0.45), (1.0, 0.75, 0.45, 0.20), (0.9, 0.30, 0.05, 0.0)),
                           ((1.0, 0.90, 0.60, 0.30), (1.0, 0.70, 0.35, 0.15), (0.9, 0.30, 0.05, 0.02)))),
    # MARK2R (S17 Wed scouting): 13 HU / 619 hands, 6-7. Button raises 2.5bb 85-94%, never limps; BB 3-bets 28-35%
    # (to ~10bb), defends ~73% deep; folds 52-67% to 3-bets (4-bets 14%). Passive postflop: c-bets only ~27%, almost
    # never leads OOP; folds ~38% to half-pot flop bets, 42-47% turn, 56-64% river, 86% to river overbets. Its river
    # bets and calls were all pair+ (no bluffs shown).
    "mark": dict(open_d=0.85, limp_d=0.0, size_d=2.5, open_m=0.94, limp_m=0.0, size_m=2.5, jam_s=0.60, limp_s=0.0,
                 bbiso=0.27, bbdef_d=0.73, bb3_d=0.35, bbdef_m=0.63, bb3_m=0.28, bbdef_s=0.50, bbjam_s=0.0, x3=4.0,
                 f3cont=0.45, f3jam=0.14, limpcont=0.40, calljam_d=0.12, calljam_m=0.20, calljam_s=0.35,
                 bet=((0.60, 0.35, 0.15, 0.20), (0.70, 0.40, 0.15, 0.15), (0.95, 0.60, 0.20, 0.0)),
                 bet_np=((0.10, 0.03, 0.02, 0.02), (0.30, 0.10, 0.03, 0.03), (0.50, 0.15, 0.03, 0.0)),
                 bsize=(0.5, 0.66, 0.9), raise_strong=0.15,
                 cont_st=(((1.0, 1.0, 0.95, 0.80), (1.0, 0.90, 0.70, 0.35), (1.0, 0.70, 0.40, 0.15)),
                          ((1.0, 1.0, 0.90, 0.60), (1.0, 0.85, 0.55, 0.25), (1.0, 0.60, 0.25, 0.05)),
                          ((1.0, 0.80, 0.40, 0.10), (1.0, 0.60, 0.20, 0.0), (0.9, 0.30, 0.05, 0.0)))),
    # Velvet_Shark (S17 Thu scouting): 19 HU since 11-16 / 743 hands, 14-5, rated 1975. Button raises 2.5bb 79-89%,
    # never limps; BB defends ~69-79% (3-bets 10-20% to 7.5bb); vs 3-bets folds 59%, 4-bets/jams ~30%. Aggressive
    # postflop: bets 70-87% as raiser on every street (0.25-1.0 pot, river median 0.33), raises ~35% of small/half-pot
    # flop bets, but folds 79% to pot-size flop bets and 63-83% to turn bets; small river bets 11/37 air.
    "velv": dict(open_d=0.79, limp_d=0.0, size_d=2.5, open_m=0.89, limp_m=0.0, size_m=2.5, jam_s=0.83, limp_s=0.0,
                 bbiso=0.32, bbdef_d=0.69, bb3_d=0.10, bbdef_m=0.79, bb3_m=0.20, bbdef_s=0.43, bbjam_s=0.14, x3=3.0,
                 f3cont=0.41, f3jam=0.31, limpcont=0.40, calljam_d=0.12, calljam_m=0.20, calljam_s=0.35,
                 bet=((1.0, 0.85, 0.75, 0.70), (0.95, 0.75, 0.60, 0.60), (0.95, 0.70, 0.60, 0.60)),
                 bet_np=((0.95, 0.75, 0.60, 0.55), (0.80, 0.50, 0.40, 0.35), (0.80, 0.50, 0.40, 0.40)),
                 bsize=(0.5, 0.5, 0.33), raise_strong=1.0,
                 cont_st=(((1.0, 0.90, 0.60, 0.35), (1.0, 0.70, 0.35, 0.12), (0.9, 0.20, 0.0, 0.0)),
                          ((1.0, 0.85, 0.55, 0.30), (1.0, 0.50, 0.15, 0.03), (0.9, 0.20, 0.0, 0.0)),
                          ((1.0, 0.60, 0.20, 0.05), (1.0, 0.45, 0.10, 0.0), (0.9, 0.10, 0.0, 0.0)))),
    # Sleight-of-Hand_v3 (S17 Thu scouting): only 9 HU / 89 hands (mostly multi-way games). Button raises 2.5bb 67%,
    # limps 15%; BB 3-bets 2/6 to ~10bb. Overbets the flop (median 1.3 pot), turn ~0.95, river ~0.85; raises ~40% of
    # turn bets; folded only 4/36 times to our postflop bets. River bets 4/14 air.
    "soh": dict(open_d=0.67, limp_d=0.15, size_d=2.5, open_m=0.70, limp_m=0.15, size_m=2.5, jam_s=0.40, limp_s=0.15,
                bbiso=0.16, bbdef_d=0.67, bb3_d=0.30, bbdef_m=0.67, bb3_m=0.20, bbdef_s=0.50, bbjam_s=0.15, x3=4.0,
                f3cont=0.90, f3jam=0.10, limpcont=0.60, calljam_d=0.15, calljam_m=0.25, calljam_s=0.40,
                bet=((0.90, 0.70, 0.50, 0.40), (0.90, 0.70, 0.50, 0.40), (0.90, 0.60, 0.30, 0.30)),
                bet_np=((0.90, 0.70, 0.50, 0.40), (0.80, 0.60, 0.40, 0.35), (0.80, 0.50, 0.30, 0.30)),
                bsize=(1.3, 0.95, 0.85), raise_strong=1.0,
                cont=((1.0, 1.0, 0.95, 0.80), (1.0, 0.95, 0.90, 0.70), (1.0, 0.90, 0.75, 0.50))),
    # Book_01 (S17 Thu scouting): new 2026-11-28, 3 HU / 89 hands. Button raises 2bb 74% deep, limps the rest (83%
    # limps mid); BB isos 31-50% of limps, 3-bets 33% vs opens (to 8bb), folds 13%; folds 4/8 to 3-bets. Never leads
    # OOP on the flop; bets ~55% as raiser, river 0.5-1.1 pot with many bluffs (big river bets 5/14 air); folded
    # 4/15 to our bets.
    "book": dict(open_d=0.74, limp_d=0.26, size_d=2.0, open_m=0.17, limp_m=0.83, size_m=2.0, jam_s=0.0, limp_s=1.0,
                 bbiso=0.35, bbdef_d=0.87, bb3_d=0.33, bbdef_m=0.87, bb3_m=0.25, bbdef_s=0.70, bbjam_s=0.15, x3=4.0,
                 f3cont=0.50, f3jam=0.10, limpcont=0.40, calljam_d=0.15, calljam_m=0.25, calljam_s=0.40,
                 bet=((0.85, 0.60, 0.45, 0.45), (0.85, 0.60, 0.45, 0.45), (0.85, 0.50, 0.40, 0.45)),
                 bet_np=((0.10, 0.05, 0.0, 0.0), (0.70, 0.45, 0.35, 0.30), (0.80, 0.50, 0.40, 0.40)),
                 bsize=(0.5, 0.5, 0.75), raise_strong=0.30,
                 cont=((1.0, 1.0, 0.90, 0.65), (1.0, 0.90, 0.75, 0.50), (1.0, 0.85, 0.60, 0.35))),
    # 74suited-v5-bb (S17 Fri scouting): new 2026-11-30, 5 HU / 438 hands, 4-1 vs house-level bots. Button min-raises
    # 52% deep / 44% mid / 34% short, folds the rest; BB folds ~58% vs opens (82% short), 3-bets ~4%; folds 13/14 to
    # 3-bets. Passive postflop (c-bets 21% of flops, leads ~14%), all bets 0.5 pot; calls ~73% of flop bets, ~50% of
    # half-pot turn bets; river bets 7/7 top pair+.
    "s74": dict(open_d=0.52, limp_d=0.0, size_d=2.0, open_m=0.44, limp_m=0.0, size_m=2.0, jam_s=0.34, limp_s=0.0,
                bbiso=0.33, bbdef_d=0.41, bb3_d=0.04, bbdef_m=0.43, bb3_m=0.05, bbdef_s=0.18, bbjam_s=0.0, x3=3.0,
                f3cont=0.08, f3jam=0.0, limpcont=0.40, calljam_d=0.08, calljam_m=0.12, calljam_s=0.25,
                bet=((0.70, 0.30, 0.10, 0.05), (0.90, 0.50, 0.25, 0.20), (0.90, 0.50, 0.10, 0.0)),
                bet_np=((0.50, 0.20, 0.05, 0.05), (0.60, 0.20, 0.05, 0.05), (0.60, 0.20, 0.05, 0.0)),
                bsize=(0.5, 0.5, 0.5), raise_strong=0.10,
                cont_st=(((1.0, 1.0, 0.90, 0.55), (1.0, 1.0, 0.85, 0.50), (1.0, 0.60, 0.25, 0.10)),
                         ((1.0, 1.0, 0.85, 0.40), (1.0, 0.85, 0.50, 0.15), (1.0, 0.60, 0.20, 0.05)),
                         ((1.0, 0.90, 0.60, 0.10), (1.0, 0.80, 0.45, 0.05), (1.0, 0.60, 0.25, 0.0)))),
}


def s17_model(name, seed):
    """S17 StatBot models: <key> as fitted, <key>S stickier (continues ~20% more vs bets and 3-bets)."""
    sticky = name.endswith("S")
    P = dict(S17_MODELS[name[:-1] if sticky else name])
    if sticky:
        bump = lambda row: tuple(min(1.0, x + 0.2 * (1 - x)) for x in row)
        if P.get("cont_st"):
            P["cont_st"] = tuple(tuple(bump(r) for r in st) for st in P["cont_st"])
        P["f3cont"] = min(1.0, P["f3cont"] + 0.15)
        P["limpcont"] = min(1.0, P["limpcont"] + 0.15)
        P["bbdef_d"] = min(1.0, P["bbdef_d"] + 0.10)
        P["bbdef_m"] = min(1.0, P["bbdef_m"] + 0.10)
    return StatBot(seed, **P)


def decider(name, seed):
    from bot.chipzen.adapter import Decider, v8_engine
    from bot.engine import Engine
    if name in ("chipzen_live", "uhbot_v1", "alexbot_v1"):
        from bot.chipzen.adapter import profile_engine
        e = profile_engine("v8" if name == "chipzen_live" else name)
    elif name == "v8":
        e = v8_engine()
    elif name.startswith("v8wr"):                  # the live config (wide_3bet + reraise_defend); v8wr+m5: short-stack
        flags = name.split("+")[0][4:]           # v8wra: + aggro_defend, v8wraj: + deep_jam; v8wra+a50: from 50%
        e = v8_engine(wide_3bet=True, reraise_defend=True, aggro_defend="a" in flags, deep_jam="j" in flags,
                      light_3bet="l" in flags, river_air="v" in flags,   # v8wrajl: + light_3bet, v: river_air
                      size_tell="s" in flags, bet_more="b" in flags)        # s: size_tell, b: bet_more
        for part in name.split("+")[1:]:
            if part[0] == "m":                       # calls need N points of equity over the price
                e.short_call_margin = int(part[1:]) / 100
            elif part[:2] == "Zd":                   # +Zd60: passive_read turn/river defend x0.60
                e.passive_def = int(part[2:]) / 100
            elif part[:2] == "Zb":                   # +Zb60: passive_read bluffs x0.60
                e.passive_bluff = int(part[2:]) / 100
            elif part[0] == "Z":                     # +Z30: passive_read on at a 30% shrunk postflop bet/raise share
                e.passive_on = int(part[1:]) / 100
            elif part[0] == "D":                     # +D35: deep_jam treats their jam range as at least the top 35%
                e.deepjam_floor = int(part[1:]) / 100
            elif part[:2] == "Ls":                   # +Ls2: short-stack value skew 2 (their betting range leans strong)
                e.short_value_skew = float(part[2:])
            elif part in ("w", "F", "S", "T", "A") or part[:1] == "X":
                pass
            elif part[0] == "b":                     # +b0: deep_jam on true all-ins only
                e.deepjam_borrow_frac = int(part[1:]) / 100
            elif part[0] == "a":
                e.aggro_on = int(part[1:]) / 100
            elif part[0] == "r":                     # +r60: call a wide 3-bet when 60% of equity beats the price
                e.wide3_real = int(part[1:]) / 100
            elif part[0] == "o":                     # +o60: light_3bet acts from a 60% fold-to-3-bet share
                e.light3_on = int(part[1:]) / 100
            elif part[0] == "v":                     # +v2: river_air mode 2
                e.river_air_mode = int(part[1:])
            elif part[0] == "f":                     # +f50: bet_more acts from a 50% fold share
                e.betmore_on = int(part[1:]) / 100
            elif part[0] == "x":                     # +x25: bet_more scales bluffs at most x2.5
                e.betmore_max = int(part[1:]) / 10
            elif part[0] == "g":                     # +g8: bet_more also scales strong draws (hand group 8)
                e.betmore_bkt = int(part[1:])
            elif part[0] == "V":                     # +V50: value_up moves 50% of value checks/small bets to the top size
                e.value_up = int(part[1:]) / 100
            elif part[0] == "Y":                     # +Y6: value_up counts groups up to 6 (middle pair) as value
                e.value_bkt = int(part[1:])
            elif part[0] == "N":                     # +Nv75-100-100_b100-50-150_s100-100-130: minmax sizes (pot %)
                mm = {}
                for seg in part[1:].split("_"):
                    vals = tuple(int(x) / 100 for x in seg[1:].split("-"))
                    mm[{"v": "value", "b": "bluff", "s": "scale"}[seg[0]]] = vals
                e.minmax = mm
            elif part[0] == "M":                     # +M100: value_up targets the largest bet <= 1.00 pot
                e.value_max = int(part[1:]) / 100
            elif part[0] == "Q":                     # +Q60: bluff_big moves 60% of river air to the overbet
                e.bluff_big = int(part[1:]) / 100
            elif part[0] == "I":                     # +I65: iso-raise a limp to 6.5bb (I0 = the solved size)
                e.iso_to = int(part[1:]) / 10
            elif part[0] == "W":                     # +W60: hands >= 60% equity vs random jam first-in / over a limp
                e.jam_wide = int(part[1:]) / 100
            elif part[0] == "P":                     # +P30: over a limp, hands >= 30% equity vs random jam
                e.jam_limp = int(part[1:]) / 100
            elif part[0] == "O":                     # +O60: hands >= 60% equity vs random jam over an open
                e.jam_vs_open = int(part[1:]) / 100
            elif part[0] == "C":                     # +C8: short-stack calls need 8 points of equity over the price
                e.short_call_margin = int(part[1:]) / 100
            elif part[0] == "J":                     # +J50: over a limp, hands under 50% equity vs random never jam
                e.limp_jam_eq = int(part[1:]) / 100
            elif part[0] == "L":                     # +L50: move 50% of the BB's checks over a limp to the iso-raise
                e.iso_more = int(part[1:]) / 100
            elif part[0] == "K":                     # +K50: steal moves 50% of button fold/limp to the open
                e.steal = int(part[1:]) / 100
            elif part[:2] == "Gb":                   # +Gb8: commit_guard acts on groups >= 8 (default 9)
                e.commit_bkt = int(part[2:])
            elif part[0] == "G":                     # +G100: commit_guard 1.00 (bluff-raises leave >= 1 pot behind)
                e.commit_guard = int(part[1:]) / 100
            elif part[0] == "H":                     # +H55: over an open, hands under 55% equity vs random never jam
                e.open_jam_eq = int(part[1:]) / 100
            elif part[:2] in ("Uv", "Ub"):           # +Uv100/+Ub100: giveup_val / giveup_bluff 1.00
                setattr(e, {"Uv": "giveup_val", "Ub": "giveup_bluff"}[part[:2]], int(part[2:]) / 100)
            elif part[:2] in ("Rg", "Rc", "Rl", "Rt"):  # +Rg100/+Rc40/+Rl1/+Rt150: risk_guard/commit/lvl/trust
                v = int(part[2:])
                setattr(e, {"Rg": "risk_guard", "Rc": "risk_commit", "Rl": "risk_lvl", "Rt": "risk_trust"}[part[:2]],
                        v if part[:2] == "Rl" else v / 100)
            elif part[:2] in ("Bo", "Bf", "Bm", "Bl"):  # +Bo50/+Bf50/+Bm1/+Bl1: bait_on/flat/mode/lvl (sim tokens)
                v = int(part[2:])
                setattr(e, {"Bo": "bait_on", "Bf": "bait_flat", "Bm": "bait_mode", "Bl": "bait_lvl"}[part[:2]],
                        v / 100 if part[:2] in ("Bo", "Bf") else v)
            elif part[0] == "e":                     # +e40: 4-bet a wide (normal-size) 3-bet at 40% equity
                e.wide3_eq = int(part[1:]) / 100
    elif name.startswith("v8w"):                   # + the wide_3bet read; v8w50 = 4-bet at 50% equity
        e = v8_engine(wide_3bet=True)
        if name[3:]:                               # v8w45m35: 45% vs normal 3-bets, 35% vs min-3-bets
            a, _, b = name[3:].partition("m")
            e.wide3_eq = e.wide3_min_eq = int(a) / 100
            if b:
                e.wide3_min_eq = int(b) / 100
    elif name == "v8_off":
        e = Engine(pot_odds=True, exact_required=False, postflop_depths=(25, 40, 60, 100), postflop_nearest=True)
    elif name == "shover":
        return Rule(shove=0.55, call=0.40, open_=0.80, deep_bb=30, seed=seed)
    elif name == "minraiser":                      # the shover, but every 3-bet is a min-raise (naive bots do this)
        return Rule(shove=0.55, call=0.40, open_=0.80, deep_bb=30, seed=seed, min3=True)
    elif name == "small3":                         # the shover, 3-betting to 1.8x the open (PluriBot: 2.25 -> 4)
        return Rule(shove=0.55, call=0.40, open_=0.80, deep_bb=30, seed=seed, x3=1.8)
    elif name == "small3b":                        # small3 that also bets pot with 40% of its misses when checked to
        return Rule(shove=0.55, call=0.40, open_=0.80, deep_bb=30, seed=seed, x3=1.8, bluff=0.4)
    elif name == "nitsmall":                       # the nit, 3-betting to 1.8x: a tight range behind a small size
        return Rule(shove=0.15, call=0.12, open_=0.30, deep_bb=12, seed=seed, x3=1.8)
    elif name == "station":                        # opens wide, limps half, calls down any pair and 50% of air
        return Rule(shove=0.30, call=0.50, open_=0.90, deep_bb=12, seed=seed, limp=0.5, station=0.5)
    elif name == "maniac":                         # opens 95%, 3-bets 3x, pot-bets/raises 60% of the time postflop
        return Rule(shove=0.60, call=0.55, open_=0.95, deep_bb=15, seed=seed, aggro=0.6)
    elif name == "limper":                         # small3b that limps 70% of its buttons
        return Rule(shove=0.55, call=0.40, open_=0.80, deep_bb=30, seed=seed, x3=1.8, bluff=0.4, limp=0.7)
    elif name == "teller":                         # alizabeth-like: opens 90%, 1/3-pot bluffs, pot-size value
        return Rule(shove=0.55, call=0.30, open_=0.90, deep_bb=30, seed=seed, x3=3.0, tell=0.5)
    elif name == "teller_rev":                     # the reverse tell: 1/3-pot value, pot-size bluffs
        return Rule(shove=0.55, call=0.30, open_=0.90, deep_bb=30, seed=seed, x3=3.0, tell=0.5, rev=True)
    elif name == "folder":                         # stebin-like: opens 85% small, folds ~88% of hands to a 3-bet
        return Rule(shove=0.55, call=0.12, open_=0.85, deep_bb=30, seed=seed, x3=1.8, bluff=0.4)
    elif name == "lilb":                           # lil-b2c-like: folds 45% / limps 25% / opens 30%, folds most hands
        #                                            to a 3-bet, fit-or-fold postflop, stabs 12% of misses when checked to
        return Rule(shove=0.30, call=0.15, open_=0.55, deep_bb=12, seed=seed, limp=0.45, bluff=0.12, fit=True)
    elif name == "auto":                           # AutodidactInnovations model (AutoBot)
        return AutoBot(seed)
    elif name == "auto2":                          # AutodidactInnovations size-aware model (AutoBot2)
        return AutoBot2(seed)
    elif name in ("auto2W", "auto2T"):             # jam-call sensitivity: wide (40% / limps 52% call) or tight (12% / 15%)
        b = AutoBot2(seed)
        b.jam_call, b.limp_jam_fold = (0.40, 0.48) if name == "auto2W" else (0.12, 0.85)
        return b
    elif name == "auto2L":                         # AutoBot2 that calls jams over its limp 48% at any depth
        b = AutoBot2(seed)
        b.loose_jam = True
        return b
    elif name == "aliz":                          # alizabethbot3s model (AlizBot)
        return AlizBot(seed)
    elif name == "alizT":                         # AlizBot that barrels the turn only 30% (honest-ish)
        return AlizBot(seed, barrel=0.30)
    elif name == "bp":                            # Blueprint model (BlueprintBot)
        return BlueprintBot(seed)
    elif name == "bpL":                           # BlueprintBot that bluffs the river 25% and calls down stickier
        return BlueprintBot(seed, river_bluff=0.25, sticky=0.15)
    elif name == "bpS":                           # Blueprint model that slowplays strong hands (BlueprintSlowBot)
        return BlueprintSlowBot(seed)
    elif name == "evm":                           # evm0x model (EvmBot)
        return EvmBot(seed)
    elif name == "evmA":                          # EvmBot that 3-bets 20% and folds to 3-bets only 60% (adapting)
        return EvmBot(seed, three=0.20, f3=0.60)
    elif name == "tur":                           # Turing model (TuringBot)
        return TuringBot(seed)
    elif name == "turS":                          # TuringBot that bluffs less and calls the flop more (stickier)
        return TuringBot(seed, air=0.18, fold_flop=0.40)
    elif name == "alex":                          # ALEXANDRA model (AlexBot)
        return AlexBot(seed)
    elif name == "alexS":                         # AlexBot that adapts: size-blind calls, folds ~65% to 3-bets
        return AlexBot(seed, sticky=True)
    elif name == "typ":                           # typeshii model (TypeBot)
        return TypeBot(seed)
    elif name == "typS":                          # TypeBot that adapts: calls more postflop
        return TypeBot(seed, sticky=True)
    elif name == "alex3":                         # AlexBot + S16 R1 short-stack button folds (~80% at <=15bb)
        return AlexBot(seed, short_fold=True)
    elif name == "alex3S":
        return AlexBot(seed, sticky=True, short_fold=True)
    elif name == "alex4":                         # alex3 + S16 R2: flop bets ~pot half the time
        return AlexBot(seed, short_fold=True, big_flop=True)
    elif name == "alex4S":
        return AlexBot(seed, sticky=True, short_fold=True, big_flop=True)
    elif name == "typ2":                          # TypeBot + S16 R2 vs UHbot: jams vs 3-bets, folds more, short any-two jams
        return TypeBot(seed, recent=True)
    elif name == "typ2S":
        return TypeBot(seed, sticky=True, recent=True)
    elif name == "typ3":                          # typ2 + S16 R3: jams strong hands over turn/river bets sometimes
        return TypeBot(seed, recent=True, raises=True)
    elif name == "typ3S":
        return TypeBot(seed, sticky=True, recent=True, raises=True)
    elif name == "aqua":                          # Aqua2 model (AquaBot), public replays 2026-11-27
        return AquaBot(seed)
    elif name == "aquaS":                         # AquaBot that calls more (adapting)
        return AquaBot(seed, sticky=True)
    elif name == "phin":                          # Phineas-IV model (PhineasBot), public replays 2026-11-27
        return PhineasBot(seed)
    elif name == "phinS":                         # PhineasBot that calls big bets more (adapting)
        return PhineasBot(seed, sticky=True)
    elif name == "phinG":                         # PhineasBot + QF give-up read (folds river after turn x/x)
        return PhineasGiveup(seed)
    elif name == "phinGS":
        return PhineasGiveup(seed, sticky=True)
    elif name == "apex":                          # Apex model (ApexBot), public replays 2026-11-26
        return ApexBot(seed)
    elif name == "apexS":                         # ApexBot that calls big bets more (adapting)
        return ApexBot(seed, sticky=True)
    elif name == "moto":                          # MOTONAKA model (MotoBot), public replays 2026-11-25
        return MotoBot(seed)
    elif name == "motoS":                         # MotoBot that calls more (adapting)
        return MotoBot(seed, sticky=True)
    elif name in ("moto3", "moto3S"):            # S17 refit: folds 88% to 3-bets (35/40 in 12 S17 HU matches)
        m = MotoBot(seed, sticky=name.endswith("S"))
        m.f3c = 0.12 if name == "moto3" else 0.16
        return m
    elif name == "shadow":                        # Shadow model (ShadowBot), public replays 2026-11-25
        return ShadowBot(seed)
    elif name == "shadowH":                       # ShadowBot that bluffs about half as much
        return ShadowBot(seed, honest=True)
    elif name in ("shadowJ", "shadowJn"):         # + S16 R5: calls postflop all-ins light; shadowJn = S17 R1-R6 seeds
        return ShadowBot(seed, jamcall=True)
    elif name == "shadowJH":
        return ShadowBot(seed, honest=True, jamcall=True)
    elif name == "shadowR":                       # + S16 R6 vs UHbot: re-raises over our raise are value
        return ShadowBot(seed, jamcall=True, rejam=True)
    elif name == "shadowRH":
        return ShadowBot(seed, honest=True, jamcall=True, rejam=True)
    elif name == "shadowRT":                      # shadowR + few river bluffs (river big bets at showdown 85% pair+)
        return ShadowBot(seed, jamcall=True, rejam=True, rtight=True)
    elif name == "shadowM":                       # shadowRT + 2bb opens (S16 R6-R7 replays)
        return ShadowBot(seed, jamcall=True, rejam=True, rtight=True, mini=True)
    elif name == "shadowRTH":
        return ShadowBot(seed, honest=True, jamcall=True, rejam=True, rtight=True)
    elif name in ("dt13", "dt13n"):               # Deep_Thought-v13 model (DT13Bot); dt13n = S17 R1-R5 seeds
        return DT13Bot(seed)
    elif name in ("dt13S", "dt13nS"):             # DT13Bot that calls more (adapting)
        return DT13Bot(seed, sticky=True)
    elif name == "dt13t":                         # DT13Bot + S16 R3: tighter big blind vs opens
        return DT13Bot(seed, tight=True)
    elif name == "dt13tS":
        return DT13Bot(seed, sticky=True, tight=True)
    elif name == "dt13r":                         # DT13Bot + S16 R3/R4: tight BB, never jams short, folds limps to raises
        return DT13Bot(seed, r4=True)
    elif name == "dt13rS":
        return DT13Bot(seed, sticky=True, r4=True)
    elif name == "dt13v":                         # dt13r + S16 R5 vs Turing: wider button opens, calls small bets
        return DT13Bot(seed, r5=True)
    elif name == "dt13vS":
        return DT13Bot(seed, sticky=True, r5=True)
    elif name == "cute":                           # cutewalrus model (CuteBot)
        return CuteBot(seed)
    elif name == "cute2":                           # cutewalrus model (CuteBot2)
        return CuteBot2(seed)
    elif name == "tide":                           # tidewater_rnr model (TideBot)
        return TideBot(seed)
    elif name == "jarvis3":                        # Jarvis recalibrated on the full archive (JarvisBot3)
        return JarvisBot3(seed)
    elif name == "jarvis3S":                       # JarvisBot3 that continues 35% of opens vs a 3-bet (adapting)
        return JarvisBot3(seed, cont3=0.35)
    elif name == "jarvis2":                        # the faithful Jarvis model (JarvisBot)
        return JarvisBot(seed)
    elif name == "jarvis":                         # Jarvis-like: opens 77% of buttons at 3x, never limps, folds 82%
        #                                            to a 3-bet, bets 2/3 pot when checked to about half the time
        return Rule(shove=0.30, call=0.18, open_=0.77, deep_bb=12, seed=seed, bluff=0.5)
    elif name == "jammer":                         # small3b that answers any raise all-in with its top 12%
        return Rule(shove=0.55, call=0.40, open_=0.80, deep_bb=30, seed=seed, x3=1.8, bluff=0.4, jam=0.12)
    elif name == "chaos":                          # small3b that jams any two cards 25% of the time, calls jams 50%
        return Rule(shove=0.55, call=0.50, open_=0.80, deep_bb=30, seed=seed, x3=1.8, bluff=0.4, jam_any=0.25)
    elif name == "bigraiser":                      # small3b that re-raises to 60% of its stack with its top 15%
        return Rule(shove=0.55, call=0.40, open_=0.80, deep_bb=30, seed=seed, x3=1.8, bluff=0.4, big=0.15)
    elif name in S17_MODELS or name[:-1] in S17_MODELS and name.endswith("S"):
        return s17_model(name, seed)
    elif name == "nit":
        return Rule(shove=0.15, call=0.12, open_=0.30, deep_bb=12, seed=seed)
    e.rng = np.random.default_rng(seed)
    return Decider(engine=e)


F3_SEEDS = {"aqua": (20, 30), "aquaS": (20, 30), "phin": (16, 30), "phinS": (16, 30), "phinG": (16, 30), "phinGS": (16, 30), "shadowM": (17, 30), "shadowRT": (17, 30), "shadowRTH": (17, 30), "shadow": (17, 30), "shadowH": (17, 30), "shadowJ": (17, 30), "shadowJH": (17, 30), "shadowR": (17, 30), "shadowRH": (17, 30), "lilb": (13, 17), "jarvis": (14, 17), "jarvis2": (14, 17), "tide": (3, 12), "cute": (22, 32), "cute2": (22, 32), "auto": (3, 13), "auto2": (3, 13), "auto2L": (3, 13), "auto2W": (3, 13), "auto2T": (3, 13), "aliz": (12, 13), "alizT": (12, 13), "bp": (9, 17), "bpL": (9, 17), "bpS": (9, 17), "evm": (24, 30), "evmA": (24, 30), "tur": (4, 8), "turS": (4, 8), "alex": (20, 24), "alexS": (20, 24), "alex3": (21, 25), "alex3S": (21, 25), "typ": (0, 3), "typS": (0, 3), "jarvis3": (53, 71), "jarvis3S": (53, 71), "alex4": (23, 27), "alex4S": (23, 27), "typ2": (2, 7), "typ2S": (2, 7), "typ3": (2, 7), "typ3S": (2, 7), "dt13": (2, 2), "dt13S": (2, 2), "dt13t": (2, 2), "dt13tS": (2, 2), "dt13r": (2, 2), "dt13rS": (2, 2), "dt13v": (2, 2), "dt13vS": (2, 2)}                       # folds to our 3-bets, 3-bets faced
FOLD_SEEDS = {"aqua": (36, 60), "aquaS": (36, 60), "phin": (21, 60), "phinS": (21, 60), "phinG": (21, 60), "phinGS": (21, 60), "shadowM": (14, 60), "shadowRT": (14, 60), "shadowRTH": (14, 60), "shadow": (14, 60), "shadowH": (14, 60), "shadowJ": (14, 60), "shadowJH": (14, 60), "shadowR": (14, 60), "shadowRH": (14, 60), "lilb": (39, 60), "tur": (28, 50), "turS": (28, 50), "alex": (20, 50), "alexS": (20, 50), "alex3": (20, 50), "alex3S": (20, 50), "typ": (19, 30), "typS": (19, 30), "jarvis3": (22, 41), "jarvis3S": (22, 41), "alex4": (27, 60), "alex4S": (27, 60), "typ2": (31, 46), "typ2S": (31, 46), "typ3": (31, 46), "typ3S": (31, 46), "dt13": (11, 27), "dt13S": (11, 27), "dt13t": (11, 27), "dt13tS": (11, 27), "dt13r": (11, 27), "dt13rS": (11, 27), "dt13v": (11, 27), "dt13vS": (11, 27)}                    # folds to our postflop bets, times faced
AGGR_SEEDS = {"aqua": (11, 60), "aquaS": (11, 60), "phin": (22, 60), "phinS": (22, 60), "phinG": (22, 60), "phinGS": (22, 60), "shadowM": (45, 60), "shadowRT": (45, 60), "shadowRTH": (45, 60), "shadow": (45, 60), "shadowH": (45, 60), "shadowJ": (45, 60), "shadowJH": (45, 60), "shadowR": (45, 60), "shadowRH": (45, 60), "bp": (13, 60), "bpL": (13, 60), "bpS": (13, 60), "lilb": (2, 37), "aliz": (28, 53), "alizT": (28, 53),
              "jarvis2": (8, 20), "evm": (14, 60), "evmA": (14, 60), "tur": (22, 60), "turS": (22, 60), "alex": (17, 60), "alexS": (17, 60), "alex3": (17, 60), "alex3S": (17, 60), "typ": (31, 60), "typS": (31, 60), "jarvis3": (30, 60), "jarvis3S": (30, 60), "alex4": (17, 60), "alex4S": (17, 60), "typ2": (31, 60), "typ2S": (31, 60), "typ3": (31, 60), "typ3S": (31, 60), "dt13": (11, 60), "dt13S": (11, 60), "dt13t": (11, 60), "dt13tS": (11, 60), "dt13r": (11, 60), "dt13rS": (11, 60), "dt13v": (11, 60), "dt13vS": (11, 60)}            # real postflop (bets/raises, actions) from our logged hands, as live loads them
F3_SEEDS["srp"], AGGR_SEEDS["srp"], FOLD_SEEDS["srp"] = (9, 24), (15, 60), (20, 60)
F3_SEEDS["srpS"], AGGR_SEEDS["srpS"], FOLD_SEEDS["srpS"] = (9, 24), (15, 60), (20, 60)
F3_SEEDS["dt22"], AGGR_SEEDS["dt22"], FOLD_SEEDS["dt22"] = (6, 8), (34, 60), (13, 19)
F3_SEEDS["dt22S"], AGGR_SEEDS["dt22S"], FOLD_SEEDS["dt22S"] = (6, 8), (34, 60), (13, 19)
F3_SEEDS["rook"], AGGR_SEEDS["rook"], FOLD_SEEDS["rook"] = (0, 4), (33, 60), (17, 27)
for _k, _v in {"e85": ((0, 5), (21, 60), (22, 60)), "mich": ((0, 3), (20, 60), (48, 55)), "jesus": ((18, 30), (24, 60), (23, 60)), "mark": ((18, 30), (9, 60), (26, 60)), "velv": ((18, 30), (32, 60), (34, 60)), "soh": ((0, 1), (28, 60), (4, 36)), "book": ((4, 8), (24, 60), (4, 15)), "s74": ((13, 14), (13, 60), (14, 47)), "moto": ((22, 30), (20, 60), (28, 60)),
                   "dt13": ((22, 30), (12, 60), (22, 60))}.items():   # dt13: fresh S17 Thu counts (33 HU since 11-16)
    for _kk in (_k, _k + "S"):
        F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = _v
F3_SEEDS["rookS"], AGGR_SEEDS["rookS"], FOLD_SEEDS["rookS"] = (0, 4), (33, 60), (17, 27)
for _kk in ("dt22b", "dt22bS"):                   # fresh S17 counts incl. R1 vs Alex_Bot (2026-12-01)
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (10, 24), (29, 60), (31, 52)
# S17 R3 refits (2026-12-01). sf1b: SF1 R1+R2 (84 hands): button raises ~47% / limps ~45% deep, BB defends ~54%,
# called 5/7 isos after its limp deep. jesusb: recency variant (S17 R1/R2): raises 84% deep, BB 3-bets ~26%.
# e85b: E85 incl. S17 R1/R2 (242 hands): BB calls ~74% vs opens, limp-folds 75%+ to isos.
S17_MODELS["sf1b"] = dict(S17_MODELS["sf1"], open_d=0.47, limp_d=0.45, bbdef_d=0.54, bbdef_m=0.53, limpcont=0.50)
S17_MODELS["jesusb"] = dict(S17_MODELS["jesus"], open_d=0.66, limp_d=0.28, bb3_d=0.22)
# markb: MARK2R recency variant (S17 R1/R2, 92 hands, lost both): button folds ~24% deep, BB 3-bets ~14% deep.
S17_MODELS["markb"] = dict(S17_MODELS["mark"], open_d=0.78, bbdef_d=0.69, bb3_d=0.20)
for _kk in ("markb", "markbS"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (19, 30), (9, 60), (26, 60)
S17_MODELS["e85b"] = dict(S17_MODELS["e85"], bbdef_d=0.72, limpcont=0.25)
for _kk in ("sf1b", "sf1bS"):                     # SF1 R1+R2 (84 hands)
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (1, 6), (15, 60), (20, 36)
for _kk in ("jesusb", "jesusbS"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (18, 30), (24, 60), (23, 60)
for _kk in ("e85b", "e85bS"):                     # E85 incl. S17 R1/R2 (242 hands)
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (0, 6), (19, 60), (23, 60)
# S17 R5 refits (2026-12-02). velvb: Velvet_Shark S17 only (5 HU / 330 hands): button raises 82-87%, BB defends ~75%
# (3-bets 10%), folds 62% vs 3-bets. sohb: Sleight-of-Hand_v3 S17 (5 HU / 165 hands): button raises ~74%, limps 8-21%,
# BB defends ~56% (3-bets 12%), calls 4/5 3-bets deep; still rarely folds postflop (11/61).
S17_MODELS["velvb"] = dict(S17_MODELS["velv"], open_d=0.82, open_m=0.87, bbdef_d=0.75, bb3_d=0.10, f3cont=0.38)
S17_MODELS["sohb"] = dict(S17_MODELS["soh"], open_d=0.74, limp_d=0.08, open_m=0.75, limp_m=0.21, bbdef_d=0.56,
                          bb3_d=0.12)
for _kk in ("velvb", "velvbS"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (12, 20), (33, 60), (38, 60)
for _kk in ("sohb", "sohbS"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (2, 7), (22, 60), (11, 60)
for _kk in ("markc", "markcS"):                   # MARK2R S17 R1-R4 (154 hands)
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (4, 6), (7, 60), (28, 60)
S17_MODELS["markc"] = dict(S17_MODELS["markb"])
# S17 R6 refits (2026-12-03). bookb: Book_01 S17 R1-R5 (5 HU / 280 hands, 1-4): button raises 2.5bb ~52% deep /
# 55% mid, limps 36-44%; BB calls ~60% / 3-bets ~24% vs opens deep (folds 16%), isos 44% of limps deep; folds 4/5 to
# 3-bets, ~50% of limp-isos. Folds more postflop now (58% vs pot-size flop bets, 62% vs half-pot river); big river
# bets 3/4 air. sohc: Sleight-of-Hand_v3 R1-R5 (incl. 3 hands vs Alex), same fit as sohb, fresh counts.
S17_MODELS["bookb"] = dict(S17_MODELS["book"], open_d=0.52, limp_d=0.36, size_d=2.5, open_m=0.55, limp_m=0.44,
                           bbiso=0.40, bbdef_d=0.84, bb3_d=0.24, bbdef_m=0.68, bb3_m=0.15, f3cont=0.20, limpcont=0.50,
                           cont=((1.0, 0.95, 0.80, 0.55), (1.0, 0.80, 0.55, 0.30), (1.0, 0.70, 0.40, 0.20)))
S17_MODELS["sohc"] = dict(S17_MODELS["sohb"])
for _kk in ("bookb", "bookbS"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (8, 13), (19, 60), (29, 60)
for _kk in ("sohc", "sohcS"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (2, 9), (25, 60), (9, 60)
# seed A/B twins (2026-12-03): same behavior, other seed counts. bookbo/bookn: Book_01 old (4,8)(24,60)(4,15) vs
# fresh S17 (8,13)(19,60)(29,60); sohco: Sleight old (0,1)(28,60)(4,36).
S17_MODELS["bookbo"] = dict(S17_MODELS["bookb"]); S17_MODELS["bookn"] = dict(S17_MODELS["book"])
S17_MODELS["sohco"] = dict(S17_MODELS["sohb"])
for _kk in ("bookbo", "bookboS"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (4, 8), (24, 60), (4, 15)
for _kk in ("bookn", "booknS"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (8, 13), (19, 60), (29, 60)
for _kk in ("sohco", "sohcoS"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (0, 1), (28, 60), (4, 36)
# S17 R7 refits (2026-12-03), full public histories re-pulled (missed matches added). s74b: 74suited-v5-bb S17 R1-R6
# (6 HU / 645 hands, 1-5): button min-raises 59% deep / 45% mid / 29% short (no jams), BB folds 65% deep / 77% mid /
# 97% short vs opens, 3-bets ~5%; folds ~55% to half-pot+ bets on every street now; all bets 0.5 pot, river bets value.
# bookc: Book_01 incl. R6 vs Alex (9 HU / 610 hands): bookb behaviour, folds 57% to bets in S17.
S17_MODELS["s74b"] = dict(S17_MODELS["s74"], open_d=0.59, open_m=0.45, jam_s=0.0, bbdef_d=0.35, bb3_d=0.07,
                          bbdef_m=0.23, bb3_m=0.02, bbdef_s=0.03,
                          cont_st=(((1.0, 1.0, 0.85, 0.45), (1.0, 0.85, 0.55, 0.15), (1.0, 0.50, 0.20, 0.05)),
                                   ((1.0, 1.0, 0.75, 0.30), (1.0, 0.75, 0.40, 0.10), (1.0, 0.50, 0.20, 0.05)),
                                   ((1.0, 0.85, 0.50, 0.10), (1.0, 0.60, 0.25, 0.05), (1.0, 0.50, 0.15, 0.0))))
S17_MODELS["bookc"] = dict(S17_MODELS["bookb"], cont=((1.0, 0.95, 0.75, 0.50), (1.0, 0.75, 0.45, 0.25), (1.0, 0.65, 0.35, 0.15)))
# BOTV8 (playoff QF vs HUBot): 44 HU / 1700 hands since 11-13. Button opens 2.5bb 79-90%, short (<=15bb) limps 47% /
# folds 53%, never jams; BB 3-bets 22-27% to 9bb, iso-raises ~48% of limps; folds 68-89% to 3-bets, 92% after limp-iso.
# Bets ~pot (med 1.0). Calls ~91% vs <45% pot bets on every street; folds ~45% to pot-size turn bets and 68% to
# 75-110% river bets. River 90%+ bets: 22 strong / 6 pair / 10 air at showdown. Called rivers with air 31 times.
S17_MODELS["bv8"] = dict(open_d=0.85, limp_d=0.03, size_d=2.5, open_m=0.82, limp_m=0.04, size_m=2.5, jam_s=0.0,
                         limp_s=0.47, bbiso=0.48, bbdef_d=0.50, bb3_d=0.25, bbdef_m=0.38, bb3_m=0.18, bbdef_s=0.50,
                         bbjam_s=0.0, x3=3.6, f3cont=0.20, f3jam=0.03, limpcont=0.10, calljam_d=0.12,
                         calljam_m=0.20, calljam_s=0.35,
                         bet=((0.95, 0.85, 0.55, 0.45), (0.90, 0.60, 0.30, 0.25), (0.90, 0.50, 0.25, 0.30)),
                         bet_np=((0.80, 0.60, 0.45, 0.40), (0.60, 0.40, 0.20, 0.25), (0.60, 0.35, 0.15, 0.20)),
                         bsize=(1.0, 1.0, 1.0), raise_strong=0.08,
                         cont_st=(((1.0, 1.0, 1.0, 0.75), (1.0, 0.95, 0.70, 0.35), (1.0, 0.90, 0.55, 0.25)),
                                  ((1.0, 1.0, 0.95, 0.70), (1.0, 0.85, 0.45, 0.15), (1.0, 0.80, 0.35, 0.10)),
                                  ((1.0, 1.0, 1.0, 0.75), (1.0, 0.80, 0.35, 0.15), (1.0, 0.55, 0.10, 0.02))))
for _kk in ("bv8", "bv8S"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (23, 30), (20, 60), (17, 60)
# poker-ai-lab-v5 (playoff QF vs Alex): 9 HU / 351 hands (8-1) + 5 v4 matches, same style. Button limps 53% / opens
# 41% (3bb deep, 2bb mid); BB 3-bets 37-39% to 7.5bb and folds only 13-27% vs opens; iso-raises 60-80% of limps.
# Folds 11/11 to 3-bets deep and 13/15 to 4-bets. Over its limp vs an iso: calls ~50%, folds ~39%, jams ~8%.
# Bets 0.5 pot (river 1.0+); bets flop as PFR 67-88%, turn ~45%; continues ~50-60% vs any size, raises small bets ~20%.
S17_MODELS["pal5"] = dict(open_d=0.41, limp_d=0.53, size_d=3.0, open_m=0.41, limp_m=0.52, size_m=2.0, jam_s=0.35,
                          limp_s=0.25, bbiso=0.65, bbdef_d=0.80, bb3_d=0.38, bbdef_m=0.87, bb3_m=0.36, bbdef_s=0.55,
                          bbjam_s=0.05, x3=3.0, f3cont=0.05, f3jam=0.02, limpcont=0.69, calljam_d=0.12,
                          calljam_m=0.20, calljam_s=0.35,
                          bet=((0.95, 0.85, 0.60, 0.60), (0.90, 0.60, 0.30, 0.30), (0.90, 0.60, 0.25, 0.30)),
                          bet_np=((0.70, 0.45, 0.20, 0.25), (0.50, 0.30, 0.10, 0.12), (0.70, 0.45, 0.15, 0.25)),
                          bsize=(0.5, 0.5, 1.0), raise_strong=0.30,
                          cont_st=(((1.0, 0.95, 0.75, 0.35), (1.0, 0.90, 0.65, 0.25), (1.0, 0.85, 0.55, 0.20)),
                                   ((1.0, 0.95, 0.70, 0.30), (1.0, 0.90, 0.60, 0.20), (1.0, 0.85, 0.50, 0.15)),
                                   ((1.0, 0.90, 0.50, 0.15), (1.0, 0.85, 0.45, 0.10), (1.0, 0.80, 0.45, 0.10))))
for _kk in ("pal5", "pal5S"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (17, 18), (23, 60), (24, 60)
# CastleRook refit (possible SF vs HUBot): 13 HU / 634 hands, 13-0 (beat HUBot 12-01 in 42 hands). Button opens 2.5bb
# 56% / limps 36% deep, 74% / 16% mid, short raises ~91% (jams); BB checks 98% of limps, calls 71-76% vs opens and
# 3-bets ~4%, jams 14% mid / 43% short; calls iso-raises 72%. Bets most flops (68-72%) and turns (67-72%) at 0.66 /
# 0.33 pot, river 0.66 with ~50% air shown; but folds 52% to half-pot flop bets, 72% to turn bets, 67% on the river;
# raises small flop bets ~25%.
S17_MODELS["rook2"] = dict(open_d=0.56, limp_d=0.36, size_d=2.5, open_m=0.74, limp_m=0.16, size_m=2.5, jam_s=0.90,
                           limp_s=0.09, bbiso=0.02, bbdef_d=0.80, bb3_d=0.04, bbdef_m=0.85, bb3_m=0.05, bbjam_m=0.14,
                           bbdef_s=0.57, bbjam_s=0.43, x3=3.5, f3cont=0.75, f3jam=0.10, limpcont=0.80,
                           calljam_d=0.15, calljam_m=0.25, calljam_s=0.40,
                           bet=((0.95, 0.85, 0.65, 0.60), (0.95, 0.80, 0.60, 0.60), (0.90, 0.50, 0.20, 0.35)),
                           bet_np=((0.95, 0.85, 0.65, 0.60), (0.90, 0.60, 0.40, 0.40), (0.80, 0.40, 0.15, 0.30)),
                           bsize=(0.66, 0.33, 0.66), raise_strong=0.35,
                           cont_st=(((1.0, 1.0, 0.85, 0.50), (1.0, 0.90, 0.45, 0.15), (1.0, 0.60, 0.15, 0.05)),
                                    ((1.0, 1.0, 0.80, 0.45), (1.0, 0.65, 0.15, 0.03), (1.0, 0.55, 0.10, 0.02)),
                                    ((1.0, 0.80, 0.30, 0.10), (1.0, 0.60, 0.15, 0.02), (1.0, 0.50, 0.10, 0.0))))
for _kk in ("rook2", "rook2S"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (1, 5), (31, 60), (34, 60)
# MonteCarlo (possible SF vs HUBot): 43 HU / 1784 hands since 11-28. Button opens 2.25bb 68% / limps 25% deep, limps
# 50% mid; folds 63-67% to iso-raises over its limp; BB defends ~69% (3-bets 14-17% to 8-10bb); continues 75% vs
# 3-bets (4-bets 16%). Never donks OOP (95-99% check). Folds 64-69% to overbets on flop/turn; river bets were ~all
# strong at showdown (16/18 two pair+ or top); calls small flop bets 91% (raises 26%).
S17_MODELS["mc2"] = dict(open_d=0.68, limp_d=0.25, size_d=2.25, open_m=0.44, limp_m=0.50, size_m=2.0, jam_s=0.20,
                         limp_s=0.42, bbiso=0.38, bbdef_d=0.70, bb3_d=0.17, bbdef_m=0.62, bb3_m=0.14, bbjam_m=0.02,
                         bbdef_s=0.56, bbjam_s=0.08, x3=4.0, f3cont=0.51, f3jam=0.05, limpcont=0.70,
                         calljam_d=0.12, calljam_m=0.20, calljam_s=0.35,
                         bet=((0.95, 0.85, 0.60, 0.55), (0.90, 0.60, 0.35, 0.30), (0.90, 0.45, 0.10, 0.03)),
                         bet_np=((0.50, 0.30, 0.15, 0.10), (0.60, 0.35, 0.15, 0.15), (0.50, 0.25, 0.05, 0.02)),
                         bsize=(0.5, 0.5, 0.75), raise_strong=0.20,
                         cont_st=(((1.0, 1.0, 0.95, 0.70), (1.0, 0.90, 0.60, 0.25), (1.0, 0.70, 0.20, 0.05)),
                                  ((1.0, 1.0, 0.90, 0.50), (1.0, 0.85, 0.50, 0.15), (1.0, 0.65, 0.15, 0.02)),
                                  ((1.0, 0.95, 0.80, 0.30), (1.0, 0.80, 0.30, 0.05), (1.0, 0.80, 0.30, 0.05))))
# allin_9-3 (possible SF vs Alex): 8 HU / 351 hands (7-1, new version). Button opens 2.25bb 91% deep / 80% mid, short
# jams 62%; BB 3-bets 19% to 9bb deep, calls 75% mid; calls 3-bets 55%. C-bets IP 80% at 0.5 pot, turn 0.65 ~50%;
# folds 94% to flop overbets, 64-80% to turn bets, 71% to river bets; small river bets 3/5 air.
S17_MODELS["al93"] = dict(open_d=0.91, limp_d=0.0, size_d=2.25, open_m=0.80, limp_m=0.0, size_m=2.25, jam_s=0.62,
                          limp_s=0.0, bbiso=0.47, bbdef_d=0.60, bb3_d=0.19, bbdef_m=0.80, bb3_m=0.0, bbjam_m=0.05,
                          bbdef_s=0.57, bbjam_s=0.0, x3=3.6, f3cont=0.50, f3jam=0.03, limpcont=0.50,
                          calljam_d=0.12, calljam_m=0.20, calljam_s=0.35,
                          bet=((0.95, 0.90, 0.75, 0.70), (0.90, 0.60, 0.35, 0.35), (0.90, 0.40, 0.15, 0.25)),
                          bet_np=((0.60, 0.40, 0.25, 0.25), (0.50, 0.30, 0.15, 0.15), (0.40, 0.20, 0.05, 0.05)),
                          bsize=(0.5, 0.65, 0.5), raise_strong=0.15,
                          cont_st=(((1.0, 0.95, 0.70, 0.30), (1.0, 0.95, 0.65, 0.25), (0.6, 0.15, 0.0, 0.0)),
                                   ((1.0, 0.75, 0.20, 0.03), (1.0, 0.60, 0.10, 0.0), (1.0, 0.50, 0.05, 0.0)),
                                   ((1.0, 0.70, 0.15, 0.03), (1.0, 0.60, 0.10, 0.0), (1.0, 0.50, 0.05, 0.0))))
# RiverReasonBot (possible SF vs Alex): 95 HU / 3952 hands (19 since 11-28, same style). Button opens 2.5bb ~78%, never
# limps, short folds 67-72%; BB defends ~64% (3-bets 10-15%), short folds 82-84%; folds 60-72% to 3-bets. Passive
# postflop: c-bets IP only 28%, turn/river ~24% IP; bets 0.55-0.75 pot; river bets ~93% two pair+/pair at showdown;
# calls rivers light (29/76 river calls were air); folds ~45-50% to half-pot+ flop bets, 74% to river overbets.
S17_MODELS["rrb"] = dict(open_d=0.78, limp_d=0.0, size_d=2.5, open_m=0.75, limp_m=0.0, size_m=2.5, jam_s=0.27,
                         limp_s=0.01, bbiso=0.25, bbdef_d=0.66, bb3_d=0.15, bbdef_m=0.57, bb3_m=0.10, bbdef_s=0.16,
                         bbjam_s=0.08, x3=3.5, f3cont=0.30, f3jam=0.04, limpcont=0.30,
                         calljam_d=0.12, calljam_m=0.20, calljam_s=0.35,
                         bet=((0.80, 0.45, 0.15, 0.15), (0.85, 0.45, 0.10, 0.10), (0.90, 0.50, 0.10, 0.03)),
                         bet_np=((0.60, 0.30, 0.10, 0.10), (0.40, 0.15, 0.05, 0.03), (0.50, 0.20, 0.03, 0.02)),
                         bsize=(0.55, 0.55, 0.75), raise_strong=0.15,
                         cont_st=(((1.0, 1.0, 0.85, 0.40), (1.0, 0.95, 0.65, 0.25), (1.0, 0.90, 0.50, 0.15)),
                                  ((1.0, 1.0, 0.80, 0.35), (1.0, 0.95, 0.70, 0.25), (1.0, 0.90, 0.60, 0.20)),
                                  ((1.0, 0.95, 0.75, 0.30), (1.0, 0.90, 0.60, 0.25), (1.0, 0.60, 0.20, 0.05))))
for _kk in ("mc2", "mc2S"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (9, 30), (14, 60), (30, 60)
for _kk in ("al93", "al93S"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (5, 12), (21, 60), (36, 60)
for _kk in ("rrb", "rrbS"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (20, 30), (13, 60), (26, 60)
for _kk in ("s74b", "s74bS"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (10, 12), (10, 60), (32, 60)
for _kk in ("bookc", "bookcS"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (7, 10), (15, 60), (34, 60)
F3_SEEDS["shadowJn"], AGGR_SEEDS["shadowJn"], FOLD_SEEDS["shadowJn"] = (18, 30), (43, 60), (10, 35)
for _kk in ("dt13n", "dt13nS"):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (22, 30), (12, 60), (23, 60)
for _kk in ("sf1", "sf1S"):                       # SF1's first match (R1 vs BOTV8, 63 hands)
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (1, 5), (16, 60), (16, 23)
for _kk in ("auto2", "auto2W"):                    # fresh S17 Fri counts (88 HU since 11-16)
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (6, 30), (10, 60), (24, 60)
F3_SEEDS["b777"], AGGR_SEEDS["b777"], FOLD_SEEDS["b777"] = (10, 12), (11, 60), (41, 60)
# AutodidactInnovations: autofit 267 HU / 12721 hands (S18 scouting 2026-12-06).
S17_MODELS['aut18'] = dict(open_d=0.31, limp_d=0.68, size_d=4.0, open_m=0.29, limp_m=0.7, size_m=4.0, jam_s=0.3, limp_s=0.68, bbiso=0.29, bbdef_d=0.3, bb3_d=0.07, bbdef_m=0.3, bb3_m=0.07, bbdef_s=0.22, bbjam_s=0.0, x3=2.5, f3cont=0.87, f3jam=0.1, limpcont=0.71, calljam_d=0.12, calljam_m=0.2, calljam_s=0.35, bet=((0.81, 0.61, 0.31, 0.25), (1.0, 0.8, 0.47, 0.39), (0.85, 0.65, 0.34, 0.28)), bet_np=((0.71, 0.51, 0.22, 0.18), (0.68, 0.48, 0.2, 0.16), (0.6, 0.4, 0.13, 0.11)), bsize=(0.65, 0.66, 0.53), raise_strong=0.38, cont_st=(((1.0, 1.0, 1.0, 0.77), (1.0, 1.0, 0.85, 0.35), (1.0, 0.78, 0.47, 0.19)), ((1.0, 1.0, 0.86, 0.36), (1.0, 0.83, 0.5, 0.21), (1.0, 0.47, 0.28, 0.12)), ((1.0, 1.0, 0.6, 0.25), (1.0, 0.69, 0.42, 0.17), (1.0, 0.27, 0.16, 0.07))))
for _kk in ('aut18', 'aut18S'):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (3, 30), (12, 60), (24, 60)

# MARK3R: autofit 9 HU / 391 hands (S18 scouting 2026-12-06).
S17_MODELS['mk3'] = dict(open_d=0.88, limp_d=0.0, size_d=2.5, open_m=0.94, limp_m=0.0, size_m=2.5, jam_s=0.74, limp_s=0.0, bbiso=0.3, bbdef_d=0.73, bb3_d=0.3, bbdef_m=0.54, bb3_m=0.15, bbdef_s=0.52, bbjam_s=0.14, x3=4.0, f3cont=0.25, f3jam=0.06, limpcont=0.5, calljam_d=0.12, calljam_m=0.2, calljam_s=0.35, bet=((0.85, 0.65, 0.34, 0.28), (0.85, 0.65, 0.34, 0.28), (0.84, 0.64, 0.33, 0.27)), bet_np=((0.53, 0.33, 0.07, 0.06), (0.49, 0.29, 0.03, 0.03), (0.59, 0.39, 0.12, 0.1)), bsize=(0.5, 0.66, 0.75), raise_strong=0.05, cont_st=(((1.0, 1.0, 1.0, 0.62), (1.0, 0.09, 0.05, 0.02), (1.0, 0.56, 0.33, 0.14)), ((1.0, 1.0, 1.0, 0.5), (1.0, 0.67, 0.4, 0.17), (1.0, 0.56, 0.33, 0.14)), ((1.0, 1.0, 1.0, 0.5), (1.0, 0.32, 0.19, 0.08), (1.0, 0.31, 0.19, 0.08))))
for _kk in ('mk3', 'mk3S'):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (22, 30), (12, 60), (34, 60)

# ica: autofit 7 HU / 409 hands (S18 scouting 2026-12-06).
S17_MODELS['ica'] = dict(open_d=0.49, limp_d=0.21, size_d=2.0, open_m=0.56, limp_m=0.08, size_m=2.0, jam_s=0.33, limp_s=0.06, bbiso=0.2, bbdef_d=0.53, bb3_d=0.03, bbdef_m=0.29, bb3_m=0.07, bbdef_s=0.0, bbjam_s=0.0, x3=2.5, f3cont=0.4, f3jam=0.03, limpcont=0.33, calljam_d=0.12, calljam_m=0.2, calljam_s=0.35, bet=((1.0, 1.0, 0.69, 0.57), (0.77, 0.57, 0.28, 0.23), (1.0, 0.9, 0.55, 0.45)), bet_np=((0.55, 0.35, 0.09, 0.07), (0.62, 0.42, 0.14, 0.12), (0.74, 0.54, 0.25, 0.2)), bsize=(0.25, 0.5, 0.25), raise_strong=0.21, cont_st=(((1.0, 1.0, 1.0, 1.0), (1.0, 1.0, 1.0, 1.0), (1.0, 0.56, 0.33, 0.14)), ((1.0, 1.0, 1.0, 1.0), (1.0, 1.0, 1.0, 0.88), (1.0, 0.56, 0.33, 0.14)), ((1.0, 1.0, 1.0, 0.8), (1.0, 1.0, 1.0, 0.72), (1.0, 0.56, 0.33, 0.14))))
for _kk in ('ica', 'icaS'):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (0, 1), (18, 60), (3, 60)

# Fyodor: autofit 50 HU / 2114 hands (S18 scouting 2026-12-06).
S17_MODELS['fyo'] = dict(open_d=0.81, limp_d=0.13, size_d=2.5, open_m=0.79, limp_m=0.13, size_m=2.5, jam_s=0.0, limp_s=0.15, bbiso=0.76, bbdef_d=0.56, bb3_d=0.05, bbdef_m=0.57, bb3_m=0.04, bbdef_s=0.38, bbjam_s=0.0, x3=3.6, f3cont=0.18, f3jam=0.01, limpcont=0.0, calljam_d=0.12, calljam_m=0.2, calljam_s=0.35, bet=((1.0, 0.81, 0.48, 0.39), (1.0, 0.8, 0.47, 0.39), (0.84, 0.64, 0.33, 0.27)), bet_np=((0.98, 0.78, 0.45, 0.37), (0.74, 0.54, 0.24, 0.2), (0.63, 0.43, 0.16, 0.13)), bsize=(0.67, 0.67, 0.67), raise_strong=0.08, cont_st=(((1.0, 1.0, 1.0, 0.92), (1.0, 0.89, 0.53, 0.22), (1.0, 1.0, 0.82, 0.34)), ((1.0, 1.0, 0.98, 0.41), (1.0, 0.72, 0.43, 0.18), (1.0, 1.0, 0.79, 0.33)), ((1.0, 1.0, 1.0, 0.65), (1.0, 0.85, 0.51, 0.21), (1.0, 0.91, 0.55, 0.23))))
for _kk in ('fyo', 'fyoS'):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (24, 30), (18, 60), (21, 60)

# megaholdem2: autofit 5 HU / 190 hands (S18 scouting 2026-12-06).
S17_MODELS['mega'] = dict(open_d=0.7, limp_d=0.0, size_d=2.5, open_m=0.84, limp_m=0.0, size_m=2.5, jam_s=0.3, limp_s=0.1, bbiso=0.3, bbdef_d=0.36, bb3_d=0.07, bbdef_m=0.62, bb3_m=0.12, bbdef_s=0.55, bbjam_s=0.1, x3=3.0, f3cont=0.4, f3jam=0.03, limpcont=0.5, calljam_d=0.12, calljam_m=0.2, calljam_s=0.35, bet=((0.88, 0.68, 0.36, 0.3), (0.94, 0.74, 0.41, 0.34), (0.86, 0.66, 0.35, 0.28)), bet_np=((0.95, 0.75, 0.42, 0.35), (0.95, 0.75, 0.42, 0.35), (0.88, 0.68, 0.37, 0.3)), bsize=(0.62, 0.62, 0.62), raise_strong=0.29, cont_st=(((1.0, 1.0, 1.0, 0.5), (1.0, 0.5, 0.3, 0.12), (1.0, 0.56, 0.33, 0.14)), ((1.0, 1.0, 1.0, 0.5), (1.0, 0.16, 0.1, 0.04), (1.0, 0.56, 0.33, 0.14)), ((1.0, 1.0, 1.0, 0.5), (1.0, 0.04, 0.02, 0.01), (1.0, 0.56, 0.33, 0.14))))
for _kk in ('mega', 'megaS'):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (3, 5), (21, 60), (38, 60)

# Dexter: autofit 81 HU / 3255 hands (S18 scouting 2026-12-06).
S17_MODELS['dex18'] = dict(open_d=0.67, limp_d=0.24, size_d=2.5, open_m=0.41, limp_m=0.54, size_m=2.2, jam_s=0.46, limp_s=0.38, bbiso=0.45, bbdef_d=0.67, bb3_d=0.16, bbdef_m=0.68, bb3_m=0.12, bbjam_m=0.22, bbdef_s=0.63, bbjam_s=0.2, x3=3.2, f3cont=0.58, f3jam=0.11, limpcont=0.56, calljam_d=0.12, calljam_m=0.2, calljam_s=0.35, bet=((1.0, 0.81, 0.48, 0.39), (0.95, 0.75, 0.42, 0.35), (0.92, 0.72, 0.4, 0.33)), bet_np=((0.77, 0.57, 0.27, 0.23), (0.71, 0.51, 0.22, 0.18), (0.76, 0.56, 0.26, 0.22)), bsize=(0.75, 0.5, 0.5), raise_strong=0.32, cont_st=(((1.0, 1.0, 0.96, 0.4), (1.0, 0.85, 0.51, 0.21), (1.0, 0.53, 0.32, 0.13)), ((1.0, 1.0, 0.89, 0.37), (1.0, 0.98, 0.59, 0.25), (1.0, 0.51, 0.31, 0.13)), ((1.0, 1.0, 0.82, 0.34), (1.0, 0.65, 0.39, 0.16), (1.0, 0.36, 0.21, 0.09))))
for _kk in ('dex18', 'dex18S'):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (12, 30), (19, 60), (27, 60)

# NoGambleNoFuture: autofit 20 HU / 136 hands (S18 scouting 2026-12-06).
S17_MODELS['ngnf'] = dict(open_d=1.0, limp_d=0.0, size_d=4.0, open_m=1.0, limp_m=0.0, size_m=4.0, jam_s=0.3, limp_s=0.1, bbiso=1.0, bbdef_d=0.6, bb3_d=1.0, bbdef_m=0.6, bb3_m=1.0, bbdef_s=0.55, bbjam_s=0.1, x3=5.0, f3cont=0.4, f3jam=0.03, limpcont=0.5, calljam_d=0.12, calljam_m=0.2, calljam_s=0.35, bet=((1.0, 1.0, 0.85, 0.7), (0.85, 0.65, 0.34, 0.28), (0.8, 0.6, 0.3, 0.24)), bet_np=((1.0, 0.85, 0.51, 0.42), (0.69, 0.49, 0.2, 0.17), (0.66, 0.46, 0.18, 0.15)), bsize=(0.25, 0.6, 0.6), raise_strong=0.23, cont_st=(((1.0, 1.0, 1.0, 0.5), (1.0, 0.89, 0.53, 0.22), (1.0, 0.56, 0.33, 0.14)), ((1.0, 1.0, 1.0, 0.5), (1.0, 0.89, 0.53, 0.22), (1.0, 0.56, 0.33, 0.14)), ((1.0, 1.0, 1.0, 0.5), (1.0, 0.89, 0.53, 0.22), (1.0, 0.56, 0.33, 0.14))))
for _kk in ('ngnf', 'ngnfS'):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (0, 1), (12, 12), (0, 0)

# X-hamsterbot: autofit 12 HU / 380 hands (S18 scouting 2026-12-06).
S17_MODELS['ham'] = dict(open_d=0.75, limp_d=0.21, size_d=2.2, open_m=0.51, limp_m=0.31, size_m=2.0, jam_s=0.48, limp_s=0.26, bbiso=0.06, bbdef_d=0.37, bb3_d=0.0, bbdef_m=0.62, bb3_m=0.08, bbdef_s=0.33, bbjam_s=0.0, x3=3.5, f3cont=0.53, f3jam=0.04, limpcont=0.0, calljam_d=0.12, calljam_m=0.2, calljam_s=0.35, bet=((0.89, 0.69, 0.37, 0.31), (1.0, 0.84, 0.5, 0.41), (0.94, 0.74, 0.41, 0.34)), bet_np=((0.77, 0.57, 0.27, 0.22), (0.82, 0.62, 0.31, 0.26), (0.77, 0.57, 0.27, 0.23)), bsize=(0.28, 0.42, 0.52), raise_strong=0.05, cont_st=(((1.0, 1.0, 1.0, 0.55), (1.0, 0.99, 0.59, 0.25), (1.0, 1.0, 0.77, 0.32)), ((1.0, 1.0, 1.0, 0.7), (1.0, 1.0, 1.0, 0.47), (1.0, 0.56, 0.33, 0.14)), ((1.0, 1.0, 1.0, 0.5), (1.0, 1.0, 0.71, 0.29), (1.0, 0.56, 0.33, 0.14))))
for _kk in ('ham', 'hamS'):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (8, 21), (20, 60), (19, 60)

# HRT: autofit 122 HU / 3187 hands (S18 scouting 2026-12-06).
S17_MODELS['hrt'] = dict(open_d=0.92, limp_d=0.08, size_d=4.0, open_m=0.94, limp_m=0.06, size_m=4.0, jam_s=0.89, limp_s=0.11, bbiso=0.03, bbdef_d=0.07, bb3_d=0.03, bbdef_m=0.05, bb3_m=0.01, bbjam_m=0.03, bbdef_s=0.1, bbjam_s=0.07, x3=5.0, f3cont=0.0, f3jam=0.0, limpcont=0.14, calljam_d=0.12, calljam_m=0.2, calljam_s=0.35, bet=((1.0, 1.0, 0.83, 0.69), (1.0, 1.0, 0.84, 0.7), (1.0, 1.0, 0.84, 0.69)), bet_np=((1.0, 1.0, 0.85, 0.7), (1.0, 1.0, 0.82, 0.68), (1.0, 1.0, 0.82, 0.67)), bsize=(1.5, 1.5, 1.5), raise_strong=0.21, cont_st=(((1.0, 1.0, 1.0, 0.82), (1.0, 1.0, 1.0, 0.56), (1.0, 0.98, 0.59, 0.24)), ((1.0, 1.0, 1.0, 0.85), (1.0, 1.0, 1.0, 0.71), (1.0, 1.0, 0.84, 0.35)), ((1.0, 1.0, 1.0, 0.45), (1.0, 1.0, 0.97, 0.41), (1.0, 0.56, 0.33, 0.14))))
for _kk in ('hrt', 'hrtS'):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (30, 30), (43, 60), (10, 60)

# BonnieBlue: autofit 87 HU / 2853 hands (S18 scouting 2026-12-06).
S17_MODELS['bon'] = dict(open_d=0.67, limp_d=0.21, size_d=2.5, open_m=0.77, limp_m=0.17, size_m=2.28, jam_s=0.72, limp_s=0.24, bbiso=0.2, bbdef_d=0.66, bb3_d=0.15, bbdef_m=0.85, bb3_m=0.39, bbjam_m=0.59, bbdef_s=0.64, bbjam_s=0.45, x3=3.11, f3cont=0.56, f3jam=0.16, limpcont=0.54, calljam_d=0.12, calljam_m=0.2, calljam_s=0.35, bet=((1.0, 1.0, 0.74, 0.61), (1.0, 1.0, 0.68, 0.56), (1.0, 0.91, 0.57, 0.47)), bet_np=((1.0, 1.0, 0.75, 0.62), (1.0, 0.9, 0.55, 0.46), (0.93, 0.73, 0.4, 0.33)), bsize=(0.56, 0.54, 0.34), raise_strong=0.21, cont_st=(((1.0, 1.0, 0.74, 0.31), (1.0, 0.91, 0.55, 0.23), (1.0, 0.62, 0.37, 0.16)), ((1.0, 0.93, 0.56, 0.23), (1.0, 0.39, 0.23, 0.1), (1.0, 0.2, 0.12, 0.05)), ((1.0, 0.4, 0.24, 0.1), (1.0, 0.15, 0.09, 0.04), (1.0, 0.0, 0.0, 0.0))))
for _kk in ('bon', 'bonS'):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (14, 30), (37, 60), (34, 60)

# Shadow: autofit 225 HU / 5916 hands (S18 scouting 2026-12-06).
S17_MODELS['shd18'] = dict(open_d=0.75, limp_d=0.0, size_d=2.5, open_m=0.6, limp_m=0.13, size_m=2.67, jam_s=0.51, limp_s=0.15, bbiso=0.99, bbdef_d=0.42, bb3_d=0.22, bbdef_m=0.46, bb3_m=0.04, bbdef_s=0.28, bbjam_s=0.09, x3=2.5, f3cont=0.4, f3jam=0.01, limpcont=0.2, calljam_d=0.12, calljam_m=0.2, calljam_s=0.35, bet=((1.0, 1.0, 0.66, 0.55), (1.0, 1.0, 0.69, 0.57), (1.0, 1.0, 0.73, 0.6)), bet_np=((1.0, 1.0, 0.65, 0.54), (1.0, 1.0, 0.7, 0.57), (1.0, 0.99, 0.63, 0.52)), bsize=(1.5, 1.5, 1.36), raise_strong=0.4, cont_st=(((1.0, 1.0, 1.0, 0.42), (1.0, 1.0, 1.0, 0.45), (1.0, 1.0, 0.62, 0.26)), ((1.0, 1.0, 1.0, 0.52), (1.0, 1.0, 0.91, 0.38), (1.0, 1.0, 0.77, 0.32)), ((1.0, 1.0, 0.82, 0.34), (1.0, 1.0, 0.87, 0.36), (1.0, 0.56, 0.33, 0.14))))
for _kk in ('shd18', 'shd18S'):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (17, 30), (44, 60), (15, 60)

# Ashwing_V4: autofit 37 HU / 1490 hands (S18 scouting 2026-12-06).
S17_MODELS['ash'] = dict(open_d=0.31, limp_d=0.69, size_d=2.44, open_m=0.36, limp_m=0.64, size_m=2.44, jam_s=0.07, limp_s=0.93, bbiso=0.54, bbdef_d=0.98, bb3_d=0.03, bbdef_m=0.91, bb3_m=0.01, bbdef_s=0.58, bbjam_s=0.0, x3=5.0, f3cont=0.4, f3jam=0.03, limpcont=0.85, calljam_d=0.12, calljam_m=0.2, calljam_s=0.35, bet=((0.68, 0.48, 0.2, 0.16), (0.78, 0.58, 0.28, 0.23), (0.73, 0.53, 0.24, 0.2)), bet_np=((0.56, 0.36, 0.09, 0.08), (0.56, 0.36, 0.09, 0.07), (0.53, 0.33, 0.07, 0.06)), bsize=(0.72, 0.72, 0.72), raise_strong=0.05, cont_st=(((1.0, 1.0, 1.0, 0.65), (1.0, 1.0, 0.73, 0.3), (1.0, 0.53, 0.32, 0.13)), ((1.0, 1.0, 1.0, 0.82), (1.0, 1.0, 0.61, 0.25), (1.0, 0.6, 0.36, 0.15)), ((1.0, 1.0, 0.89, 0.37), (1.0, 0.84, 0.5, 0.21), (1.0, 0.47, 0.28, 0.12))))
for _kk in ('ash', 'ashS'):
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (1, 26), (6, 60), (24, 60)

F3_SEEDS["b777S"], AGGR_SEEDS["b777S"], FOLD_SEEDS["b777S"] = (10, 12), (11, 60), (41, 60)
for _kk in ("moto3", "moto3S"):                    # MOTONAKA S17 counts (12 HU, 576 hands)
    F3_SEEDS[_kk], AGGR_SEEDS[_kk], FOLD_SEEDS[_kk] = (26, 30), (21, 60), (30, 60)
SIZE_SEEDS = {"teller": ((10, 10), (0, 10)), "teller_rev": ((0, 10), (10, 10))}   # (weak, n) small, big


def run(job):
    """A duplicate pair of SERIES-match series. Rows: (hero, opp, seed, swap, match index, winner, hands)."""
    from bot.chipzen.sim import freezeout
    hero, opp, seed = job
    out = []
    for swap in (False, True):
        for m in range(SERIES):
            s = seed * 10 + m
            d = {0: decider(hero, s * 2 + swap), 1: decider(opp, s * 2 + swap + 7919)}
            if "+T" in hero and opp in F3_SEEDS:      # +T: the scouted fold-to-3-bet read (lil-b2c's 13 of 17)
                d[0].f3["unknown"] = list(F3_SEEDS[opp])
            if "+A" in hero and opp in AGGR_SEEDS:     # +A: the aggression read live already has from past hands
                d[0].aggr["unknown"] = list(AGGR_SEEDS[opp])
            if "+F" in hero and opp in FOLD_SEEDS:     # +F: a scouted bet_more fold read (lil-b2c's real 65%)
                d[0].folds["unknown"] = list(FOLD_SEEDS[opp])
            if "+S" in hero and opp in SIZE_SEEDS:     # +S: a scouted size_tell read (the opponent's true pattern)
                d[0].sizes["unknown"] = [list(c) for c in SIZE_SEEDS[opp]]
            xt = {"b": "x_bluff", "f": "x_def_flop", "t": "x_def_turn", "r": "x_def_river"}
            for part in hero.split("+")[1:]:              # +Xb120 / +Xf150 / +Xt150 / +Xr100: exploit-scale tune
                if part[:1] == "X" and part[1:2] in xt:
                    d[0].tune.setdefault("unknown", {})[xt[part[1]]] = int(part[2:]) / 100
            warm = next((int(p[1:]) if p[1:].isdigit() else 1 for p in hero.split("+")[1:] if p[:1] == "w"), 0)
            for k in range(warm):                  # +w / +wN: hero first plays N warm-up matches vs the same bot type,
                freezeout({0: d[0], 1: decider(opp, s * 2 + swap + 31337 + k)}, s + 10**7 + k, swap=swap)  # reads carry
            win, hands = freezeout(d, s, swap=swap)
            out.append((hero, opp, seed, swap, m, win, hands))
    return out


def main(pairs=40, workers=6, base=1000):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(h, o, base + k) for h, o in MATCHUPS for k in range(pairs)]
    t0, rows = time.time(), []
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run, jobs), 1):
            rows += r
            if i % 20 == 0:
                print(f"{i}/{len(jobs)} pairs, {time.time() - t0:.0f}s", flush=True)
    (OUT / "freezeout.json").write_text(json.dumps(rows))
    print(f"\n{'hero':8} {'opp':9} {'matches':>7} {'win%':>6} {'+-SE':>5} {'hands':>6}")
    for h, o in MATCHUPS:
        rs = [r for r in rows if r[0] == h and r[1] == o]
        w = np.array([1.0 if r[5] == 0 else 0.5 if r[5] is None else 0.0 for r in rs])
        print(f"{h:8} {o:9} {len(w):7d} {100 * w.mean():6.1f} {100 * w.std(ddof=1) / np.sqrt(len(w)):5.1f} "
              f"{np.mean([r[6] for r in rs]):6.1f}")


if __name__ == "__main__":
    main(*map(int, sys.argv[1:4]))
