"""Multiway no-limit hold'em strategy for 3-6 handed tables (Chipzen 6-max sit and go).

Kept apart from the heads-up engine on purpose: the adapter calls MultiwayStrategy only when a table has more than
one opponent, so nothing here can change a heads-up decision.

Preflop: position-based open / isolate / 3-bet / call ranges from the multiway hand ranking (hands.py), with a
push-or-fold mode for short stacks. Postflop: Monte Carlo equity vs every live opponent, each drawn from a range
narrowed by what that opponent did this hand, then pot-odds calls, value bets and a few heads-up semi-bluffs.

Input is a plain view of the table (TableView), so the same code runs on live Chipzen states and in the local
simulator (sim.py). Output is (kind, amount): kind in fold / check / call / raise, amount = raise-to in chips.
"""
import random
from dataclasses import dataclass, field

from bot.multiway import evaluator as ev
from bot.multiway.hands import hand_class, ranking

PHASES = ("preflop", "flop", "turn", "river")
POSTS = ("post_small_blind", "post_big_blind", "post_ante", "post_straddle")
AGGRO = ("raise", "bet", "all_in")


@dataclass
class TableView:
    """What one seat sees when it must act. action_history rows: {seat, action, amount, phase}; for raise/bet/all_in
    amount is the raise-to on that street, for call it is the chips added (Chipzen's convention)."""
    hole: str                      # "AhKd"
    board: str                     # "" or "Ah7c2d..."
    phase: str
    pot: int
    to_call: int
    my_stack: int                  # chips behind
    seat: int
    dealer: int
    min_raise: int
    max_raise: int
    valid: tuple
    history: list
    seats: tuple = ()              # seats dealt into this hand (incl. me); () = unknown
    stacks: dict = field(default_factory=dict)   # seat -> chips behind now (opponents), when known
    bb: int = 0
    names: dict = field(default_factory=dict)    # seat -> bot name, when known (for scouted profiles)


@dataclass
class Params:
    # tuned 2026-12-06 in sim.py vs bots fitted to 148 real 6-max matches (+4 pts win rate on 2 seeds)
    open_pct: tuple = (0.546, 0.52, 0.364, 0.286, 0.221, 0.182)  # by players behind: 0 (SB), 1 (BTN), 2 (CO)..
    open_size: float = 2.3                                   # bb; SB opens to 3
    iso_scale: float = 0.6                                   # iso range = open range * this
    three_bet_value: float = 0.035
    three_bet_bluff: tuple = (0.10, 0.16)                    # percentile band for occasional 3-bet bluffs
    bluff3_freq: float = 0.3
    call_open: float = 0.13
    call_open_bb: float = 0.26
    four_bet: float = 0.02
    call_3bet: float = 0.05
    short_bb: float = 14.0                                   # at or below: push or fold preflop
    push_pct: tuple = (0.60, 0.42, 0.32, 0.25, 0.21, 0.18)   # at 10bb, by players behind
    value_thr: tuple = (0.60, 0.50, 0.42, 0.38)              # equity to bet for value, by opponents 1..4+
    raise_thr: tuple = (0.78, 0.68, 0.60, 0.55)
    call_margin: float = 0.07
    behind_margin: float = 0.035
    bluff_freq: float = 0.6
    bet_frac: float = 0.8
    trials: int = 400
    eq_mode: bool = True           # facing one open: decide by equity vs the opener's range instead of fixed ranges
    eq_3bet: float = 0.56
    eq_call_ip: float = 0.08       # implied-odds credit off the price, in position / out of position
    eq_call_oop: float = 0.03
    exploit_post: bool = True      # scale bluffs / value by the opponent's scouted fold-to-bet rate (heads-up pots)


def _cards(s):
    return [s[i:i + 2] for i in range(0, len(s), 2)]


_NAMES = [r + su for r in ev.RANKS for su in ev.SUITS]                 # int card -> "Ah" (rank * 4 + suit)
_CLASS = [[hand_class(_NAMES[a], _NAMES[b]) if a != b else "" for b in range(52)] for a in range(52)]


class MultiwayStrategy:
    def __init__(self, params=None, seed=None, profiles=None):
        """profiles: {bot name: rates} from field.py (open, three, call_open, limp, ...), used to size each
        opponent's range; unknown bots get the default ranges."""
        self.p = params or Params()
        self.profiles = profiles or {}
        self.rng = random.Random(seed)
        self.rank = ranking()
        self.last = {}

    # ---------------------------------------------------------------- reading the hand
    def _read(self, v):
        h = v.history
        bb = v.bb or max([int(a.get("amount") or 0) for a in h if a.get("action") == "post_big_blind"] or [0]) \
            or max(1, 2 * max([int(a.get("amount") or 0) for a in h if a.get("action") == "post_small_blind"] or [1]))
        bb_seat = next((a["seat"] for a in h if a.get("action") == "post_big_blind"), None)
        sb_seat = next((a["seat"] for a in h if a.get("action") == "post_small_blind"), None)
        seen = {a["seat"] for a in h} | {v.seat}
        dealt = set(v.seats) | seen if v.seats else seen
        folded = {a["seat"] for a in h if a.get("action") == "fold"}
        live = [s for s in dealt if s not in folded]
        # per-opponent preflop / postflop behaviour, for range narrowing
        info = {s: {"pf_raises": 0, "pf_call": False, "pf_limp": False, "post_aggr": 0} for s in dealt}
        pf_raises = 0
        for a in h:
            s, kind, ph = a["seat"], a.get("action"), a.get("phase", "preflop")
            if s not in info or kind in POSTS:
                continue
            if ph == "preflop":
                if kind in AGGRO:
                    pf_raises += 1
                    info[s]["pf_raises"] += 1
                elif kind == "call":
                    info[s]["pf_limp" if pf_raises == 0 else "pf_call"] = True
            elif kind in AGGRO:
                info[s]["post_aggr"] += 1
        return bb, bb_seat, sb_seat, dealt, live, info

    @staticmethod
    def _order(seat, first_after, n=64):
        return (seat - first_after - 1) % n

    def _opp_range(self, st, prof=None):
        """Top share of hands this opponent holds, from its preflop line (and its scouted rates when known)."""
        g = (lambda k, d, lo, hi: min(hi, max(lo, prof.get(k) if prof and prof.get(k) is not None else d)))
        if st["pf_raises"] >= 3:
            return g("four", 0.025, 0.015, 0.2)
        if st["pf_raises"] == 2:
            return g("three", 0.06, 0.03, 0.35)
        if st["pf_raises"] == 1:
            return g("open", 0.2, 0.08, 0.8)
        if st["pf_call"]:
            return min(0.85, g("open", 0.2, 0.08, 0.8) + g("call_open", 0.12, 0.05, 0.6)) if prof else 0.32
        if st["pf_limp"]:
            return min(0.9, g("open", 0.2, 0.0, 0.8) + g("limp", 0.35, 0.05, 0.8)) if prof else 0.55
        return 1.0

    def _prof(self, v, seat):
        return self.profiles.get(v.names.get(seat)) if v.names else None

    # ---------------------------------------------------------------- equity
    def equity(self, hole, board, opps, trials=None):
        """opps: list of (top_pct, post_aggr). Share of the pot hero wins (ties split)."""
        trials = trials or self.p.trials
        H = ev.cards(hole)
        B = ev.cards(board)
        dead = set(H) | set(B)
        deck = [c for c in range(52) if c not in dead]
        need = 5 - len(B)
        rank, cls = self.rank, _CLASS
        win = 0.0
        sample = self.rng.sample
        for _ in range(trials):
            pool = deck[:]
            hands = []
            for pct, aggr in opps:
                got = None
                for _try in range(40):
                    i, j = sample(range(len(pool)), 2)
                    c1, c2 = pool[i], pool[j]
                    if rank[cls[c1][c2]] <= pct and (not aggr or not B or self._fits_aggr(c1, c2, B, aggr)):
                        got = (i, j)
                        break
                if got is None:
                    got = tuple(sample(range(len(pool)), 2))
                i, j = sorted(got, reverse=True)
                c1, c2 = pool.pop(i), pool.pop(j)
                hands.append((c1, c2))
            board_full = B + (sample(pool, need) if need else [])
            mine = ev.evaluate(H + board_full)
            best, ties = -1, 0
            for c1, c2 in hands:
                val = ev.evaluate([c1, c2] + board_full)
                if val > best:
                    best, ties = val, 1
                elif val == best:
                    ties += 1
            if mine > best:
                win += 1
            elif mine == best:
                win += 1 / (ties + 1)
        return win / max(trials, 1)

    def _fits_aggr(self, c1, c2, B, aggr):
        """An opponent who bet/raised postflop mostly holds a pair or better, or a strong draw (85%)."""
        if self.rng.random() < 0.15 / aggr:
            return True
        cat = ev.evaluate([c1, c2] + B) >> 20
        if cat >= 2:
            return True
        if cat == 1:
            if aggr < 2:
                return True
            # two barrels / raises: weak pairs are less likely; keep pairs at or near the top board card
            ranks = [c >> 2 for c in B]
            mine = [c1 >> 2, c2 >> 2]
            pair = max((r for r in set(mine + ranks) if (mine + ranks).count(r) >= 2), default=-1)
            return pair >= max(ranks) - 1
        suits = [c & 3 for c in [c1, c2] + B]
        if len(B) < 5:
            for su in range(4):
                if suits.count(su) >= 4 and (c1 & 3 == su or c2 & 3 == su):
                    return True
        return False

    # ---------------------------------------------------------------- actions
    def _raise(self, v, to):
        to = int(round(to))
        if "raise" not in v.valid and "all_in" not in v.valid:
            return ("call", 0) if "call" in v.valid else ("check", 0)
        lo, hi = min(v.min_raise, v.max_raise), v.max_raise
        to = max(lo, min(hi, to))
        if to >= 0.8 * hi:
            to = hi
        return "raise", to

    def _jam(self, v):
        return self._raise(v, v.max_raise)

    def _call(self, v):
        if v.to_call <= 0 and "check" in v.valid:
            return "check", 0
        return ("call", 0) if "call" in v.valid else ("check", 0) if "check" in v.valid else ("fold", 0)

    def _fold(self, v):
        return ("check", 0) if "check" in v.valid else ("fold", 0)

    # ---------------------------------------------------------------- main
    def decide(self, v):
        bb, bb_seat, sb_seat, dealt, live, info = self._read(v)
        opps = [s for s in live if s != v.seat]
        if not opps:
            return self._call(v)
        if v.phase == "preflop":
            out = self._preflop(v, bb, bb_seat, sb_seat, dealt, live, info)
        else:
            out = self._postflop(v, bb, opps, info, live)
        return out

    def _eff_bb(self, v, opps, bb):
        mine = v.my_stack + self._put_in_street(v, v.seat)
        if v.stacks:
            others = [v.stacks.get(s, 0) + self._put_in_street(v, s) for s in opps]
            big = max(others) if others else mine
        else:
            big = mine
        return min(mine, big) / bb

    @staticmethod
    def _put_in_street(v, seat):
        street_in = 0
        for a in v.history:
            if a.get("phase", "preflop") != v.phase or a["seat"] != seat:
                continue
            k, amt = a.get("action"), int(a.get("amount") or 0)
            if k in POSTS or k == "call":
                street_in += amt
            elif k in AGGRO:
                street_in = amt
        return street_in

    def _preflop(self, v, bb, bb_seat, sb_seat, dealt, live, info):
        p = self.p
        c = _cards(v.hole)
        pct = self.rank[hand_class(c[0], c[1])]
        acts = [a for a in v.history if a.get("phase", "preflop") == "preflop" and a.get("action") not in POSTS]
        raises = [a for a in acts if a.get("action") in AGGRO]
        limpers = {a["seat"] for a in acts if a.get("action") == "call"} if not raises else set()
        n_raises = len(raises)
        cur = max([int(a.get("amount") or 0) for a in raises] or [bb])
        opps = [s for s in live if s != v.seat]
        eff = self._eff_bb(v, opps, bb)
        # players still to act behind me this round (preflop order starts left of the big blind)
        first = bb_seat if bb_seat is not None else v.dealer
        acted = {a["seat"] for a in acts}
        my_o = self._order(v.seat, first)
        behind = [s for s in dealt if s != v.seat and s not in acted and self._order(s, first) > my_o
                  and s in live]
        n_behind = len(behind) if v.seat != bb_seat else 0
        if v.seat == bb_seat:
            n_behind = 0
        elif v.seat == sb_seat:
            n_behind = 1 if bb_seat in live else 0
        ib = min(n_behind, len(p.open_pct) - 1)
        price = v.to_call / max(1, v.pot + v.to_call)
        self.last = {"pct": pct, "eff": round(eff, 1), "raises": n_raises, "behind": n_behind}

        # facing a big bet relative to my stack: an equity decision
        if n_raises and v.to_call >= 0.35 * (v.my_stack + v.to_call):
            rng = [(self._opp_range(info[a["seat"]], self._prof(v, a["seat"])), 0) for a in raises[-1:]]
            others = [s for s in live if s != v.seat and s != raises[-1]["seat"] and info[s]["pf_call"]]
            rng += [(0.3, 0) for _ in others]
            eq = self.equity(v.hole, "", rng, trials=250)
            self.last["eq"] = round(eq, 3)
            return self._call(v) if eq >= price + 0.02 else self._fold(v)

        if eff <= p.short_bb:                                           # push or fold
            if n_raises == 0:
                rng = p.push_pct[ib] * (10.0 / max(eff, 3.0)) ** 0.7
                if limpers:
                    rng *= 0.7
                if v.seat == bb_seat and not limpers:
                    return self._call(v)
                return self._jam(v) if pct <= min(rng, 1.0) else self._fold(v)
            # facing a raise while short: jam over it or fold
            opener = raises[-1]["seat"]
            rr = self._opp_range(info[opener], self._prof(v, opener)) * (1.5 if cur <= 3 * bb else 1.0)
            eq = self.equity(v.hole, "", [(min(rr, 1.0), 0)], trials=250)
            pot_if = v.pot + v.my_stack + self._put_in_street(v, v.seat)
            need = (v.my_stack) / max(1, pot_if + v.my_stack)
            self.last["eq"] = round(eq, 3)
            return self._jam(v) if eq >= need + 0.03 else self._fold(v)

        if n_raises == 0:
            if v.seat == bb_seat:
                if pct <= 0.10 or (pct <= 0.2 and len(limpers) <= 1 and self.rng.random() < 0.3):
                    return self._raise(v, (4 + len(limpers)) * bb)
                return self._call(v)
            if limpers:
                if pct <= p.open_pct[ib] * p.iso_scale:
                    return self._raise(v, (3 + len(limpers)) * bb)
                if pct <= 0.45 and v.to_call <= bb and ("s" in hand_class(c[0], c[1])[2:] or c[0][0] == c[1][0]):
                    return self._call(v)
                return self._fold(v)
            if pct <= p.open_pct[ib]:
                return self._raise(v, (3.0 if v.seat == sb_seat else p.open_size) * bb)
            return self._fold(v)

        ip = v.seat not in (sb_seat, bb_seat)
        if n_raises == 1:
            opener = raises[-1]["seat"]
            callers = sum(1 for s in live if s != v.seat and info[s]["pf_call"])
            if p.eq_mode:
                rng = [(self._opp_range(info[opener], self._prof(v, opener)), 0)]
                rng += [(self._opp_range(info[s], self._prof(v, s)), 0) for s in live
                        if s != v.seat and info[s]["pf_call"]]
                eq = self.equity(v.hole, "", rng, trials=250)
                self.last["eq"] = round(eq, 3)
                if eq >= p.eq_3bet - 0.06 * callers and n_behind <= 2:
                    return self._raise(v, cur * (3.0 if ip else 3.8) + cur * callers)
                credit = p.eq_call_ip if ip or v.seat == bb_seat else p.eq_call_oop
                if eff < 30:
                    credit *= 0.5
                return self._call(v) if eq >= price - credit and eq >= 0.9 / (len(rng) + 1) else self._fold(v)
            if pct <= p.three_bet_value or (ip and p.three_bet_bluff[0] <= pct <= p.three_bet_bluff[1]
                                            and callers == 0 and self.rng.random() < p.bluff3_freq):
                mult = 3.0 if ip else 3.8
                return self._raise(v, cur * mult + cur * callers)
            limit = p.call_open_bb if v.seat == bb_seat else p.call_open + (0.04 if ip else 0)
            limit *= min(1.0, (2.5 * bb) / max(cur, bb)) ** 0.5
            if eff < 30:
                limit *= 0.8
            limit += 0.03 * callers
            if pct <= limit:
                return self._call(v)
            return self._fold(v)

        if pct <= p.four_bet:
            return self._jam(v) if eff <= 60 else self._raise(v, cur * 2.3)
        if pct <= p.call_3bet and eff >= 40 and price <= 0.35:
            return self._call(v)
        return self._fold(v)

    def _postflop(self, v, bb, opps, info, live):
        p = self.p
        rng = [(self._opp_range(info[s], self._prof(v, s)), info[s]["post_aggr"]) for s in opps]
        eq = self.equity(v.hole, v.board, rng)
        n = len(opps)
        k = min(n, 4) - 1
        price = v.to_call / max(1, v.pot + v.to_call)
        # in position = last to act postflop among live players
        my_o = self._order(v.seat, v.dealer)
        last = all(self._order(s, v.dealer) < my_o for s in opps)
        street = PHASES.index(v.phase)
        stack_now = v.my_stack
        self.last = {"eq": round(eq, 3), "n": n, "price": round(price, 3), "ip": last}
        if v.to_call > 0:
            # opponents still to act after me can still raise: ask for more
            margin = p.call_margin + p.behind_margin * max(0, n - 1)
            if eq >= p.raise_thr[k] and eq >= price + 0.25:
                to = v.to_call * 3 + self._put_in_street(v, v.seat) + v.pot * 0.25
                if to >= 0.45 * (stack_now + self._put_in_street(v, v.seat)):
                    return self._jam(v)
                return self._raise(v, to)
            if v.to_call >= stack_now and eq >= price + 0.02:
                return self._call(v)
            return self._call(v) if eq >= price + margin else self._fold(v)
        # nobody has bet
        if eq >= p.value_thr[k]:
            frac = p.bet_frac if not (street == 3 and eq >= 0.8) else 0.75
            bet = max(bb, v.pot * frac)
            if bet >= 0.6 * stack_now:
                return self._jam(v)
            return self._raise(v, bet)
        freq, lo = p.bluff_freq, 0.30
        if p.exploit_post and n == 1:
            fb = (self._prof(v, opps[0]) or {}).get("fold_bet")
            if fb is not None:
                freq = min(0.9, p.bluff_freq * fb / 0.5)
                lo = 0.0 if fb >= 0.8 else 0.30
        if n == 1 and street < 3 and (last or freq >= 0.6) and lo <= eq < p.value_thr[0] and self.rng.random() < freq:
            return self._raise(v, max(bb, v.pot * 0.5))
        return self._fold(v)        # check when free
