"""Local 6-max no-limit hold'em sit and go, for training and testing the multiway strategy.

Matches the Chipzen Daily 6-Max format seen in replays: 10000 chips, blinds 50/100 rising every 20 hands, winner
takes all, at most 200 hands (then the chip leader wins). Action history follows Chipzen's convention: raise rows
carry the raise-to amount on that street, call rows the chips added.

usage: python -m bot.multiway.sim [sngs] [seed]
"""
import random
import sys

import eval7

from bot.multiway.hands import hand_class, ranking
from bot.multiway.strategy import MultiwayStrategy, Params, TableView

BLINDS = [(50, 100), (75, 150), (100, 200), (150, 300), (200, 400), (300, 600), (400, 800), (600, 1200),
          (800, 1600), (1000, 2000), (1500, 3000), (2000, 4000)]
LEVEL_HANDS = 20
START = 10000
MAX_HANDS = 200
DECK = [r + s for r in "23456789TJQKA" for s in "cdhs"]


class Agent:
    name = "agent"

    def act(self, v):
        raise NotImplementedError


class Folder(Agent):
    """What the heads-up bot does at a 6-max table today: check when free, else fold."""
    name = "folder"

    def act(self, v):
        return ("check", 0) if "check" in v.valid else ("fold", 0)


class Multiway(Agent):
    def __init__(self, params=None, seed=None, name="multiway", profiles=None):
        self.s = MultiwayStrategy(params, seed, profiles)
        self.name = name

    def act(self, v):
        return self.s.decide(v)


def _strength(hole, board):
    """0 air, 1 draw, 2 weak pair, 3 top pair / overpair, 4 two pair or better."""
    cards = [eval7.Card(hole[i:i + 2]) for i in (0, 2)] + [eval7.Card(board[i:i + 2]) for i in range(0, len(board), 2)]
    t = eval7.handtype(eval7.evaluate(cards))
    if t not in ("High Card", "Pair"):
        return 4
    br = sorted(("23456789TJQKA".index(board[i]) for i in range(0, len(board), 2)), reverse=True)
    hr = ["23456789TJQKA".index(hole[0]), "23456789TJQKA".index(hole[2])]
    if t == "Pair":
        if hr[0] == hr[1]:
            return 3 if hr[0] > br[0] else 2
        return 3 if br[0] in hr else 2
    suits = [hole[1], hole[3]] + [board[i + 1] for i in range(0, len(board), 2)]
    if len(board) < 10 and max(suits.count(s) for s in "cdhs") >= 4:
        return 1
    ranks = sorted(set(hr + br))
    for lo in range(0, 13):
        if sum(1 for r in range(lo, lo + 5) if r in ranks) >= 4 and len(board) < 10:
            return 1
    return 0


class Archetype(Agent):
    """A rule bot: preflop ranges by percentile, postflop by made-hand strength."""

    def __init__(self, name, open_pct, limp_pct, three_pct, call_pct, jam_pct, bet_thr, call_thr, bluff, seed=None):
        self.name = name
        self.open_pct, self.limp_pct, self.three_pct = open_pct, limp_pct, three_pct
        self.call_pct, self.jam_pct = call_pct, jam_pct
        self.bet_thr, self.call_thr, self.bluff = bet_thr, call_thr, bluff
        self.rng = random.Random(seed)
        self.rank = ranking()

    def _raise(self, v, to):
        if "raise" not in v.valid:
            return ("call", 0) if "call" in v.valid else ("check", 0)
        to = max(v.min_raise, min(v.max_raise, int(to)))
        return "raise", to

    def act(self, v):
        free = "check" in v.valid
        pct = self.rank[hand_class(v.hole[:2], v.hole[2:])]
        bb = v.bb
        if v.phase == "preflop":
            raises = [a for a in v.history if a.get("phase") == "preflop" and a["action"] in ("raise", "all_in")]
            stack_bb = (v.my_stack + v.to_call) / bb
            if self.jam_pct and pct <= self.jam_pct * (1.0 if raises else 1.4):
                return self._raise(v, v.max_raise)
            if not raises:
                if pct <= self.open_pct:
                    return self._raise(v, 2.5 * bb if stack_bb > 15 else v.max_raise)
                if pct <= self.limp_pct:
                    return ("call", 0) if not free else ("check", 0)
                return ("check", 0) if free else ("fold", 0)
            big = v.to_call > 0.3 * (v.my_stack + v.to_call)
            if pct <= self.three_pct:
                return self._raise(v, v.max_raise if big or len(raises) >= 2 else v.to_call * 3 + v.pot * 0.5)
            lim = self.call_pct * (0.35 if big else 1.0) * (0.5 if len(raises) >= 2 else 1.0)
            if pct <= lim:
                return "call", 0
            return ("check", 0) if free else ("fold", 0)
        st = _strength(v.hole, v.board)
        if v.to_call == 0:
            if st >= self.bet_thr or (st <= 1 and self.rng.random() < self.bluff):
                return self._raise(v, max(bb, v.pot * 0.6))
            return "check", 0
        if st >= 4 and self.rng.random() < 0.5:
            return self._raise(v, v.to_call * 3 + v.pot * 0.3)
        price = v.to_call / max(1, v.pot + v.to_call)
        need = self.call_thr + (1 if price > 0.4 else 0)
        if st >= need:
            return "call", 0
        return "fold", 0


def archetypes(seed=0):
    r = seed
    return {
        "nit": lambda: Archetype("nit", 0.10, 0.0, 0.03, 0.08, 0.0, 3, 3, 0.05, r),
        "tag": lambda: Archetype("tag", 0.20, 0.0, 0.05, 0.14, 0.0, 3, 2, 0.15, r),
        "lag": lambda: Archetype("lag", 0.35, 0.0, 0.10, 0.25, 0.0, 2, 2, 0.35, r),
        "station": lambda: Archetype("station", 0.08, 0.55, 0.03, 0.45, 0.0, 3, 1, 0.05, r),
        "maniac": lambda: Archetype("maniac", 0.55, 0.0, 0.25, 0.40, 0.0, 1, 1, 0.5, r),
        "jammer": lambda: Archetype("jammer", 0.12, 0.0, 0.0, 0.05, 0.12, 3, 2, 0.1, r),
    }


def fitted_field(path, seed=0):
    """{bot name: factory} for rule bots fitted to real 6-max replays (field.py's field_fit.json), with weights."""
    import json
    from pathlib import Path
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out, weights = {}, {}
    for name, d in data.items():
        f = d["fit"]
        out[name] = (lambda name=name, f=f: Archetype(name, f["open_pct"], f["limp_pct"], f["three_pct"],
                                                       f["call_pct"], f["jam_pct"], f["bet_thr"], f["call_thr"],
                                                       f["bluff"], seed))
        weights[name] = d["rates"]["hands"]
    return out, weights


def profiles(path):
    import json
    from pathlib import Path
    return {n: d["rates"] for n, d in json.loads(Path(path).read_text(encoding="utf-8")).items()}


class Table:
    def __init__(self, agents, rng, start=START):
        self.agents = agents
        self.n = len(agents)
        self.stacks = [start] * self.n
        self.rng = rng
        self.dealer = rng.randrange(self.n)
        self.hand_no = 0
        self.out_order = []

    def live(self):
        return [i for i in range(self.n) if self.stacks[i] > 0]

    def _next(self, seat, pool):
        for k in range(1, self.n + 1):
            s = (seat + k) % self.n
            if s in pool:
                return s
        return seat

    def play_hand(self):
        seats = self.live()
        self.hand_no += 1
        sb_amt, bb_amt = BLINDS[min((self.hand_no - 1) // LEVEL_HANDS, len(BLINDS) - 1)]
        self.dealer = self._next(self.dealer, seats)
        if len(seats) == 2:
            sb, bb = self.dealer, self._next(self.dealer, seats)
        else:
            sb = self._next(self.dealer, seats)
            bb = self._next(sb, seats)
        deck = DECK[:]
        self.rng.shuffle(deck)
        hole = {s: deck.pop() + deck.pop() for s in seats}
        board_all = "".join(deck.pop() for _ in range(5))
        start_stacks = dict((s, self.stacks[s]) for s in seats)
        contrib = {s: 0 for s in seats}
        folded, allin = set(), set()
        hist = []

        def put(s, amt):
            amt = min(amt, self.stacks[s])
            self.stacks[s] -= amt
            contrib[s] += amt
            if self.stacks[s] == 0:
                allin.add(s)
            return amt

        street_in = {s: 0 for s in seats}
        a = put(sb, sb_amt)
        street_in[sb] = a
        hist.append({"seat": sb, "action": "post_small_blind", "amount": a, "phase": "preflop"})
        a = put(bb, bb_amt)
        street_in[bb] = a
        hist.append({"seat": bb, "action": "post_big_blind", "amount": a, "phase": "preflop"})

        for street, phase in enumerate(("preflop", "flop", "turn", "river")):
            board = board_all[:{0: 0, 1: 6, 2: 8, 3: 10}[street]]
            if street > 0:
                street_in = {s: 0 for s in seats}
            in_hand = [s for s in seats if s not in folded]
            if len(in_hand) <= 1:
                break
            can_act = [s for s in in_hand if s not in allin]
            if not can_act or (len(can_act) == 1 and street_in[can_act[0]] >= max(street_in.values())):
                continue
            cur = max(street_in.values())
            last_raise = bb_amt
            first = self._next(bb, seats) if street == 0 else self._next(self.dealer, seats)
            order = []
            s = first
            for _ in range(len(seats)):
                order.append(s)
                s = self._next(s, seats)
            to_act = [s for s in order if s not in folded and s not in allin]
            acted = set()
            i = 0
            while to_act:
                s = to_act.pop(0)
                if s in folded or s in allin:
                    continue
                live_now = [x for x in seats if x not in folded]
                if len(live_now) <= 1:
                    break
                to_call = cur - street_in[s]
                if to_call <= 0 and s in acted:
                    continue
                min_r = min(cur + max(last_raise, bb_amt), street_in[s] + self.stacks[s])
                max_r = street_in[s] + self.stacks[s]
                valid = ["fold", "check"] if to_call <= 0 else ["fold", "call"]
                others_can_act = any(x not in allin and x != s for x in live_now)
                if max_r > cur and others_can_act:
                    valid.append("raise")
                v = TableView(hole=hole[s], board=board, phase=phase, pot=sum(contrib.values()),
                              to_call=min(to_call, self.stacks[s]), my_stack=self.stacks[s], seat=s,
                              dealer=self.dealer, min_raise=min_r, max_raise=max_r, valid=tuple(valid),
                              history=list(hist), seats=tuple(seats),
                              stacks={x: self.stacks[x] for x in seats if x != s}, bb=bb_amt,
                              names={x: self.agents[x].name for x in seats})
                try:
                    kind, amt = self.agents[s].act(v)
                except Exception:
                    kind, amt = ("check", 0) if "check" in valid else ("fold", 0)
                acted.add(s)
                if kind == "raise" and "raise" in valid:
                    to = max(min_r, min(max_r, int(amt)))
                    add = put(s, to - street_in[s])
                    street_in[s] += add
                    if street_in[s] - cur >= last_raise:
                        last_raise = street_in[s] - cur
                    cur = max(cur, street_in[s])
                    hist.append({"seat": s, "action": "raise", "amount": street_in[s], "phase": phase})
                    idx = order.index(s)
                    to_act = [x for x in order[idx + 1:] + order[:idx] if x not in folded and x not in allin]
                elif kind in ("call", "raise") and to_call > 0:
                    add = put(s, to_call)
                    street_in[s] += add
                    hist.append({"seat": s, "action": "call", "amount": add, "phase": phase})
                elif to_call <= 0:
                    hist.append({"seat": s, "action": "check", "amount": 0, "phase": phase})
                else:
                    folded.add(s)
                    hist.append({"seat": s, "action": "fold", "amount": 0, "phase": phase})
            if len([x for x in seats if x not in folded]) <= 1:
                break
        # showdown with side pots
        in_hand = [s for s in seats if s not in folded]
        if len(in_hand) == 1:
            self.stacks[in_hand[0]] += sum(contrib.values())
        else:
            B = [eval7.Card(board_all[i:i + 2]) for i in range(0, 10, 2)]
            val = {s: eval7.evaluate([eval7.Card(hole[s][:2]), eval7.Card(hole[s][2:])] + B) for s in in_hand}
            levels = sorted(set(contrib[s] for s in in_hand))
            prev, paid, last_win = 0, 0, in_hand
            for lv in levels:
                pot = sum(min(contrib[x], lv) - min(contrib[x], prev) for x in seats)
                elig = [s for s in in_hand if contrib[s] >= lv]
                best = max(val[s] for s in elig)
                win = [s for s in elig if val[s] == best]
                for k, s in enumerate(win):
                    self.stacks[s] += pot // len(win) + (1 if k < pot % len(win) else 0)
                paid += pot
                prev, last_win = lv, win
            left = sum(contrib.values()) - paid          # dead money above every live contribution
            if left > 0:
                self.stacks[last_win[0]] += left
        for s in seats:
            if start_stacks[s] > 0 and self.stacks[s] == 0:
                self.out_order.append(s)

    def run(self):
        while len(self.live()) > 1 and self.hand_no < MAX_HANDS:
            self.play_hand()
        return max(range(self.n), key=lambda s: self.stacks[s])


def run_sngs(hero_factory, field_names, sngs=200, seed=1, n_seats=6, arch=None, weights=None):
    """Hero win rate over sngs sit and gos (winner takes all), each with a random field from field_names
    (weighted by weights when given). The same seed gives the same fields, seats and cards: paired comparisons."""
    rng = random.Random(seed)
    arch = arch or archetypes(seed)
    wins = 0
    chips = 0
    wts = [weights.get(n, 1) for n in field_names] if weights else None
    for g in range(sngs):
        names = rng.choices(field_names, weights=wts, k=n_seats - 1)
        agents = []
        for nm in names:
            agents.append(arch[nm]() if nm in arch else nm())
        hero_seat = rng.randrange(n_seats)
        agents.insert(hero_seat, hero_factory())
        t = Table(agents, random.Random(rng.random()))
        w = t.run()
        wins += w == hero_seat
        chips += t.stacks[hero_seat]
    return wins / sngs, chips / sngs


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    field = ["nit", "tag", "lag", "station", "maniac", "jammer"]
    for name, fac in (("folder", Folder), ("multiway", lambda: Multiway(seed=seed)), ("tag", archetypes()["tag"]),
                      ("station", archetypes()["station"]), ("jammer", archetypes()["jammer"])):
        w, c = run_sngs(fac, field, n, seed)
        print(f"{name:10s} win {w:.3f} (1/6 = 0.167)  mean chips {c:.0f}")
