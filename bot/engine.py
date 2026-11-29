"""Exact-card decision engine with an explicit legacy research mode.

Default serving requires a promoted, sufficiently updated literal-card policy.
Uncovered states withhold an action and enter the persistent exact training
queue. No board textures, hand groups, deep-stack borrowing, or legacy rule
adjustments run in this mode. ``exact_required=False`` opts research benchmarks
into historical approximations, with separately counted fallback reasons.

All amounts are big blinds; ``to`` is the total committed on this street.
"""
import json
import math
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import eval7
import numpy as np

from bot import potodds
from bot.depth import BlendedNodes, bracket_depths
from preflop import fullgame as fg
from preflop.cards import HANDS, INDEX
from preflop.flopgame import texture as flop_texture
from preflop.rivergame import river_texture
from preflop.turngame import turn_texture

ROOT = Path(__file__).resolve().parents[1]
COVERAGE_PATH = ROOT / "output/pokernow/coverage.sqlite"
POLICY = ROOT / "output" / "match" / "policy"
POLICY_FINE = ROOT / "output" / "match" / "policy_fine"     # experiment 30: finer turn / river sizes
POTS = ("srp", "3bet", "limp", "iso", "srp_alt")
FLOPS = ROOT / "output" / "match" / "flops"
STACK = 100.0
EPS = 1e-6
RANK_CHARS = "23456789TJQKA"              # eval7 rank index order
SUIT_CHARS = "cdhs"                        # eval7 suit index order
MICRO_BB = 6.0                             # micro_pushfold: push/fold Nash at or below this effective stack
JAM_FRACTION = 0.6                         # a preflop raise to >= 60% of the stack is treated as all-in
# Experiment 35: the whole-hand model's 12 hand groups make the BB fold too much on the turn and river
# (bluff-catchers share a group with air). Against TexasSolver on the same spots (scripts/bb_turn_compare.py)
# the BB folded ~10-15 points too often to turn bets and ~5-7 points to river bets, and led the river too
# rarely after the turn checked through. These corrections move part of the fold (or check) to call (or lead),
# only for hands with a pair or better (a live draw on the turn, overcards against small bets); air folds.
DEFEND_KEEP = {1: 0.7, 2: 0.85}            # street -> share of a model fold kept (turn, river), for those hands
MONSTER_TILT = 0.75                       # experiment 43: share of a nut-hand decision moved to max value / trap
STRICT_PRIOR = 0.0                        # experiment 42: strictness before any data on the opponent (trained)
RIVER_SHIFT = (0.6, 0.3)                  # experiment 40: (1/3 -> 3/4, 1/2 -> pot) share of the model's river bets
POT_ODDS_MAX_BB = 30.0                    # experiment 50: the pot-odds calling check only up to this effective stack
SHORT_BB, SHORT_SPR = 12.0, 1.2           # experiment 40: postflop short-stack mode thresholds (behind, at street start)
SHORT_JAM = 0.55                          # equity vs the opponent's range needed to put the stack in unprompted
# Experiment 45 (scripts/trap_study.py, TexasSolver on 32 flops): how often strong hands slow-play, by board
# texture and class: (flop: just call a bet instead of raising, turn: BB checks instead of leading, turn: BTN checks
# back). None: no solver data there (TRAP_CLASS, the class average, fills in). The flop BTN never checks them back.
TRAP = {
    ("dry", "set"): (0.08, 0.13, 0.0), ("dry", "two pair"): (0.5, 0.44, 0.2),
    ("monotone", "flush"): (0.03, 0.1, 0.1), ("monotone", "full house+"): (None, 0.12, 0.0),
    ("monotone", "set"): (0.0, 0.04, 0.02), ("monotone", "straight"): (0.74, 0.11, 0.16),
    ("monotone", "two pair"): (0.63, 0.39, 0.18), ("paired", "flush"): (None, 0.56, 0.0),
    ("paired", "full house+"): (0.11, 0.45, 0.22), ("paired", "straight"): (None, 0.56, 0.0),
    ("paired", "trips"): (0.7, 0.2, 0.0), ("wet", "set"): (0.02, 0.19, 0.0),
    ("wet", "straight"): (0.23, 0.13, 0.12), ("wet", "two pair"): (0.51, 0.49, 0.22),
}
TRAP_CLASS = {"flush": (0.03, 0.15, 0.1), "full house+": (0.11, 0.44, 0.22), "set": (0.04, 0.12, 0.01),
              "straight": (0.4, 0.14, 0.13), "trips": (0.7, 0.2, 0.0), "two pair": (0.55, 0.45, 0.2)}
TRAP_BET_PRIOR = 0.45      # a typical bet rate when checked to; more than this traps more, less traps less
TRAP_NUTS_AGGRESSION = 1.3  # the nuts only check (to raise) against an aggression read at least this high
RIVER_LEAD = 0.5                           # extra share of a model river check turned into a lead (value hands)
SOLVED_OPEN = 3.0                          # default open of the solved flops (index.json records the real one)


@dataclass
class Act:
    player: str                            # "btn" or "bb"
    kind: str                              # "fold", "check", "call", "bet", "raise"
    to: float = 0.0                        # bet / raise: the player's total on this street afterwards


@dataclass
class Decision:
    action: str                            # fold / check / call / bet / raise
    to: float                              # total on this street (0 for fold / check)
    probs: dict                            # label -> probability of every option at this node
    node: str
    source: str                            # preflop / solver / model / rule
    label: str = ""                        # the chosen option's label in `probs`
    notes: list = field(default_factory=list)
    shove_read: bool = False               # experiment 46: decided by this opponent's observed shoves
    diagnostics: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- cards

def parse_cards(s):
    """'AhKd' or 'Ah Kd' or ['Ah', 'Kd'] -> list of eval7.Card."""
    if isinstance(s, str):
        s = s.replace(" ", "")
        s = [s[k:k + 2] for k in range(0, len(s), 2)]
    return [c if isinstance(c, eval7.Card) else eval7.Card(c) for c in s]


def card_str(c):
    return RANK_CHARS[c.rank] + SUIT_CHARS[c.suit]


def hand_class(hole):
    a, b = sorted(hole, key=lambda c: -c.rank)
    if a.rank == b.rank:
        return RANK_CHARS[a.rank] * 2
    return RANK_CHARS[a.rank] + RANK_CHARS[b.rank] + ("s" if a.suit == b.suit else "o")


# ----------------------------------------------------------------------------- betting state

class State:
    """Replays the history: pot, stacks, who is in for what on the current street."""

    def __init__(self, history, stack=STACK):
        self.stack = stack
        self.history = [list(h) for h in history] + [[] for _ in range(4 - len(history))]
        self.street = max(k for k in range(4) if k == 0 or self.history[k] or self._closed(k - 1))
        self.total = {"btn": 0.0, "bb": 0.0}       # chips in before the current street
        self.street_start = []                     # (pot, behind) at the start of each street
        for s in range(self.street + 1):
            behind = stack - max(self.total.values())
            self.street_start.append((sum(self.total.values()), behind))
            inp = self._street_in(s)
            if s < self.street:
                for p in inp:
                    self.total[p] += inp[p]
        self.inp = self._street_in(self.street)

    def _street_in(self, s):
        inp = {"btn": 0.5, "bb": 1.0} if s == 0 else {"btn": 0.0, "bb": 0.0}
        for a in self.history[s]:
            if a.kind in ("bet", "raise"):
                inp[a.player] = a.to
            elif a.kind == "call":
                other = "bb" if a.player == "btn" else "btn"
                inp[a.player] = min(inp[other], self.stack - self.total[a.player])
        return inp

    def _closed(self, s):
        acts = self.history[s]
        if not acts:
            return False
        last = acts[-1]
        if last.kind == "call":
            return not (s == 0 and len(acts) == 1)    # a preflop limp leaves the BB its option
        if last.kind == "check":
            return s == 0 or (len(acts) >= 2)          # BB checks the limp / both check
        return False

    def pot(self):
        return sum(self.total.values()) + sum(self.inp.values())

    def facing(self, hero):
        other = "bb" if hero == "btn" else "btn"
        return max(0.0, self.inp[other] - self.inp[hero])

    def left(self, player):
        """Chips the player still has behind."""
        return self.stack - self.total[player] - self.inp[player]


def _aggressor(acts):
    last = None
    for a in acts:
        if a.kind in ("bet", "raise"):
            last = a.player
    return {None: 0, "btn": 1, "bb": 2}[last]


def _nearest(x, options, log=True):
    f = (lambda v: math.log(max(v, 1e-9))) if log else (lambda v: v)
    return min(range(len(options)), key=lambda k: abs(f(x) - f(options[k])))


def size_weights(x, sizes, translate=True):
    """Map a bet of x (fraction of the pot) onto the trained sizes: [(size index, weight)].

    translate=True uses the pseudo-harmonic mapping (Ganzfried & Sandholm 2013): a bet between trained
    sizes A < x < B is treated as A with probability (B - x)(1 + A) / ((B - A)(1 + x)), else B, and the
    two nodes' strategies are blended with those weights. Bets outside the trained range use the end size.
    translate=False snaps to the nearest size (on a log scale).
    """
    if not translate:
        return [(_nearest(x, sizes), 1.0)]
    order = sorted(range(len(sizes)), key=lambda k: sizes[k])
    if x <= sizes[order[0]] + 1e-9:
        return [(order[0], 1.0)]
    if x >= sizes[order[-1]] - 1e-9:
        return [(order[-1], 1.0)]
    hi = next(n for n, k in enumerate(order) if sizes[k] >= x - 1e-9)
    a, b = order[hi - 1], order[hi]
    A, B = sizes[a], sizes[b]
    if abs(B - x) < 1e-9:
        return [(b, 1.0)]
    w = (B - x) * (1 + A) / ((B - A) * (1 + x))
    return [(a, w), (b, 1 - w)]


# ----------------------------------------------------------------------------- the engine


def _skew_to_value(rng, board, k):
    """Opt-in (Engine.short_value_skew): reweight a (c1, c2, w) range by each combo's strength rank on the current
    board raised to k, so a bettor's range leans toward the hands that are already strong."""
    import eval7
    b = list(board)
    vals = [eval7.evaluate([c1, c2] + b) for c1, c2, _ in rng]
    if len(vals) < 2:
        return rng
    order = np.argsort(np.argsort(vals))
    rank = (order + 1) / len(vals)
    return [(c1, c2, w * float(r) ** k) for (c1, c2, w), r in zip(rng, rank)]

class Engine:
    def __init__(self, policy_dir=None, flops_dir=FLOPS, use_solver_flops=True, translate=True, seed=None,
                 defend_keep=None, river_lead=None, pot_odds=False, exact_policy_path=None,
                 exact_candidate=False, exact_min_updates=1000, exact_required=True, coverage_path=True,
                 postflop_depths=None, policy_overrides=None, postflop_nearest=False,
                 micro_pushfold=False, wide_3bet=False, reraise_defend=False, aggro_defend=False,
                 deep_jam=False, light_3bet=False, river_air=False, size_tell=False, bet_more=False):
        """policy_dir: postflop policies (default: experiment 30's finer sizes when all are trained, else
        experiment 26's). translate: blend neighbouring sizes when facing an untrained bet size.
        defend_keep / river_lead: experiment 35's BB corrections (default DEFEND_KEEP / RIVER_LEAD)."""
        self.exact_required = exact_required
        self.coverage_path = COVERAGE_PATH if coverage_path is True and exact_required else (
            Path(coverage_path) if coverage_path not in (None, False, True) else None)
        self.coverage_counts = {}
        self.defend_keep = dict(DEFEND_KEEP if defend_keep is None else defend_keep)
        self.river_shift = RIVER_SHIFT
        self.adapted, self.lam, self.exploit = {}, 0.0, {"bluff": 1.0, "defend": 1.0}
        self.pot_odds = pot_odds              # experiment 39: equity vs the opponent's range against the price
        self.pot_odds_max_bb = POT_ODDS_MAX_BB   # experiment 50: it lost to held-out bots at 100bb
        self.read_evidence = {}
        self.opp_profile = None               # the opponent's profile (bot/opponent.py), set by the adapter
        self.size_value = None                # experiment 39: bluff-share scale by the opponent's bet size
        self.bluff_model = None               # experiment 41: learned P(bluff) for the opponent's bets
        self.strict = STRICT_PRIOR            # experiment 42: trust in value-heavy priors, set from opponent data
        self.river_lead = RIVER_LEAD if river_lead is None else river_lead
        self.river_jam = True                 # experiment 47 (switchable for comparisons)
        self.off = set()                      # experiment 50: adjustment stages switched off (scripts/ablation.py)
        # Experiment 49: low-SPR mode. "legacy" (experiment 40: jam with SHORT_JAM equity, else check; call by price) stays
        # the default: the range-vs-range EV model ("ev", bot/lowspr.py) lost to it in short-stack self-play (mean
        # +5.9 vs +10.5 bb/100 over 10/20/35bb and six opponents; it over-bluffs players who call wider than price).
        self.low_spr = "legacy"
        self.depth_blend = True               # experiment 49: blend solved depths (False: nearest depth, as before)
        self.depth_ranges = True              # experiment 49: opponent preflop ranges at the effective stack
        self.short_bb, self.short_spr = SHORT_BB, SHORT_SPR   # when postflop play switches to low-SPR mode
        if policy_dir is None:
            policy_dir = POLICY_FINE if all((POLICY_FINE / f"{p}.npz").exists() for p in POTS) else POLICY
        self.pre = {} if exact_required else json.load(open(POLICY / "preflop.json"))
        self.policy_dir, self.flops_dir = Path(policy_dir), Path(flops_dir)
        self.use_solver_flops = not exact_required and use_solver_flops and (Path(flops_dir) / "index.json").exists()
        meta = json.load(open(Path(flops_dir) / "index.json")) if self.use_solver_flops else {}
        self.index = meta.get("classes", {})
        self.solved_open = float(meta.get("open", SOLVED_OPEN))
        self.translate = translate
        self._pots, self._flops, self._opts = {}, {}, {}
        self.postflop_depths = tuple(sorted(set(postflop_depths or ()) - {STACK}))
        # postflop_nearest: play the depth model nearest the effective stack (log scale) instead of blending the two
        # around it. Nearest beat the blend on four fresh seeds (2026-11-08): the blend lost at 70 and 90bb, where it
        # mixes the 60 and 100bb models, and nearest plays exactly v7 from 77.5bb up. postflop_depth_max: above it
        # the 100bb models play alone (kept for experiments).
        self.postflop_depth_max = None
        self.postflop_depth_nearest = postflop_nearest
        # micro_pushfold: below MICRO_BB (the smallest solved preflop tree) play heads-up push/fold Nash preflop
        self.micro_pushfold = micro_pushfold
        # wide_3bet (Chipzen, 2026-11-14): read the opponent's 3-bets vs our button opens as their observed share
        # (opp_3bet = (3-bets, opens faced), set by the adapter) instead of the solver's tight range; min-3-bets start
        # wide. Against a wide 3-bettor: 4-bet the hands that beat their range, call on realised equity, else fold.
        self.wide_3bet = wide_3bet
        # reraise_defend (Chipzen, 2026-11-14): after we bet or raise a postflop street and get raised, decide the
        # call by pot odds vs the raiser's range at any depth (the pot-odds check is otherwise off above
        # POT_ODDS_MAX_BB). Raise-then-fold at a ~22% price gave up the biggest pots, live and in the sim.
        self.reraise_defend = reraise_defend
        # aggro_defend (Chipzen, 2026-11-15): opp_aggr = (postflop bets/raises, postflop actions) for this opponent,
        # set by the adapter. Their shrunk share is used as how often they bet in the pot-odds range, and once it
        # reaches aggro_on the pot-odds check decides calls at any depth (v8 folded too much vs a maniac).
        self.aggro_defend = aggro_defend
        self.opp_aggr = (0, 0)
        self.aggro_on = AGGRO_ON
        # deep_jam (Chipzen, 2026-11-15): facing a preflop all-in deeper than DEEPJAM_MIN_BB, the 60/100bb trees have no
        # all-in node and borrow the 25bb one, which called a 100bb 4-bet jam with 97s/KTo/A7o. Instead call only with
        # equity vs their jam range: the top share given by opp_jams = (deep preflop jams, deep preflop actions).
        self.deep_jam = deep_jam
        self.opp_jams = (0, 0)
        self.deepjam_floor = 0.0      # opt-in: treat their deep jam range as at least this top share (0 = off)
        self.deepjam_borrow_frac = DEEPJAM_BORROW_FRAC   # 0: only true all-ins (the f59703f behaviour)
        self.opp_3bet = (0, 0)
        # light_3bet (Chipzen, 2026-11-16): opp_f3 = (folds to our 3-bets, our 3-bets they faced), set by the adapter.
        # In the big blind vs an open, once their shrunk fold share reaches light3_on, 3-bet instead of folding or
        # calling when that is worth more (scout: stebin-bot-here folded 6 of 7 3-bets).
        self.light_3bet = light_3bet
        self.opp_f3 = (0, 0)
        self.light3_on = LIGHT3_ON
        # steal (Chipzen, 2026-11-18, opt-in per opponent via a scout "tune"): on the button first in, move this share
        # of the fold and limp mass to the open, against a big blind that folds most hands to an open. 0 = off.
        self.steal = 0.0
        # Opt-in BB-vs-limp exploits (per-opponent tunes): iso_to = iso-raise size in bb (0 = the solved size),
        # iso_more = share of the BB's check over a limp moved to the iso-raise. 0 = off.
        self.iso_to, self.iso_more = 0.0, 0.0
        # limp_jam_eq: over a limp, hands below this equity vs a random hand stop jamming (the jam share checks).
        self.limp_jam_eq = 0.0
        # jam_wide / jam_vs_open: hands at or above this equity vs random always jam first-in on the button or over a
        # limp (jam_wide), or over an open (jam_vs_open). For must-win-fast matches (the hands-per-win tiebreak). 0 = off.
        self.jam_wide, self.jam_vs_open = 0.0, 0.0
        self.jam_limp = 0.0                   # its own threshold over a limp (0 = use jam_wide)
        # value_up (Chipzen, 2026-11-19, opt-in per opponent via a scout "tune"): vs a calling station, when checked to or
        # first to act with group <= value_bkt (default top pair, T+ kicker), move this share of the check and smaller
        # bets to the largest trained bet. 0 = off.
        self.value_up, self.value_bkt = 0.0, 4
        # value_max / bluff_big (Chipzen, 2026-11-19): per-opponent sizing reads. value_max caps value_up's target at
        # the largest bet <= value_max pots (0 = no cap); bluff_big moves that share of river air (hand group 8+)
        # checks and smaller bets to the largest bet when it is at least BLUFF_BIG_MIN pots. Both off by default.
        self.value_max, self.bluff_big = 0.0, 0.0
        # minmax (Chipzen, 2026-11-19): per-opponent sizing when we can bet first. {"value": (flop, turn, river) pot
        # fractions for value hands (group <= value_bkt; all their check / bet mass moves there), "bluff": sizes for
        # bluffs (groups 9+, river 8+), "scale": bluff frequency multipliers}. A size of 0 leaves that street alone;
        # sizes off the trained menu are allowed. None = off.
        self.minmax = None
        # river_air (Chipzen, 2026-11-17): on the river, facing a bet or raise with only high card (a board pair
        # does not count), move the call mass to fold. The pot-odds range gave 8-high 24% equity vs a river raise on
        # QJTK2 (Season 15 R1 vs MonteCarlo, -32bb). Mode 1: only after our own river bet was raised; mode 2: also
        # any river bet when our high card is below a king.
        self.river_air = river_air
        # size_tell (Chipzen, 2026-11-17): opp_sizes = ((weak, n) after small river bets, (weak, n) after big ones), from
        # this opponent's showdowns, set by the adapter. When their weak-hand share differs by bet size, the pot-odds
        # range scales their bluffs by it on the river (alizabethbot3s: 1/3-pot river bets were air or a weak pair,
        # 0.6-pot+ bets value). Balanced sizing gives a scale near 1, and then nothing changes.
        self.size_tell = size_tell
        self.opp_sizes = ((0, 0), (0, 0))
        # bet_more (Chipzen, 2026-11-18): opp_fold = (folds to our postflop bets/raises, times they faced one), set by
        # the adapter. Once their shrunk fold share reaches betmore_on, scale our bluff share (draws / overcards / air
        # when we can bet first) by fold share / BETMORE_BASE, up to BETMORE_MAX (scout: lil-b2c folds 62-72%).
        self.bet_more = bet_more
        self.opp_fold = (0, 0)
        self.betmore_on, self.betmore_max, self.betmore_bkt = BETMORE_ON, BETMORE_MAX, BETMORE_MIN_BKT
        self.size_act = SIZE_ACT
        self.river_air_mode = RIVER_AIR_MODE
        self.wide3_eq, self.wide3_min_eq = WIDE3_4BET_EQ, WIDE3_MIN_4BET_EQ
        self.wide3_min_ratio = WIDE3_MIN_RATIO
        self.wide3_real = WIDE3_REAL
        self.short_value_skew = 0.0           # short-stack mode facing a bet: weight their range toward hands that are
        #                                       already strong on this board (weight x rank**skew; 0 = as before)
        # passive_read (opt-in, 0 = off): an opponent whose shrunk postflop bet/raise share is at most passive_on (over
        # PASSIVE_MIN_N actions) bets late mostly for value and calls down: turn/river defend x passive_def, bluffs x passive_bluff.
        self.passive_on, self.passive_def, self.passive_bluff = 0.0, 0.6, 0.6
        self.short_call_margin = 0.0          # short-stack mode: call only with equity >= price + this (0 = as before)
        # commit_guard (opt-in, 0 = off; Chipzen 2026-11-25, HUBot R4 vs typeshii): facing a postflop bet with group >=
        # commit_bkt (9 = gutshot/backdoor or worse), a raise that would leave less than commit_guard x the pot behind
        # (if called) is a bluff that commits us; it folds instead, so we never bluff-raise into a call-off spot.
        self.commit_guard, self.commit_bkt = 0.0, 9
        # bait (opt-in, 0 = off) vs bots that bet and raise almost everything: with a strong hand on the flop or turn,
        # first to act move bait_on of the check/bet mass to the smallest bet (bait_mode 0) or of the bet mass to a
        # check (bait_mode 1); facing a bet move bait_flat of the raise mass to a call. bait_lvl 1 also counts top
        # pair / overpair as strong (else two pair+, see strong_class). The river and short stacks keep the default.
        self.bait_on, self.bait_flat, self.bait_mode, self.bait_lvl = 0.0, 0.0, 0, 0
        # open_jam_eq (opt-in, 0 = off): in the big blind vs an open, hands below this equity vs a random hand stop
        # jamming (the jam share calls). Cuts the solved tree's 25-40bb jam bluffs vs bots that rarely fold to 3-bets.
        self.open_jam_eq = 0.0
        # risk_guard (opt-in, 0 = off; 2026-11-27, past losses stacking off with middle pair): postflop, deep enough to
        # be out of short-stack mode, a bet, raise or call that would put our total in at risk_commit or more of the
        # effective stack, with one pair or less (risk_lvl 0: middle pair or worse, plus high card; 1: also top pair
        # with a kicker under ten and underpairs; 2: every one-pair hand), moves risk_guard of its mass down a step:
        # a bet or raise to the check or call, a call to the fold. Flop and turn flush draws and open-ended straight
        # draws are left alone. A read that this bot over-bluffs this street (defend scale >= risk_trust) skips it.
        self.risk_guard, self.risk_commit, self.risk_lvl, self.risk_trust = 0.0, 0.4, 0, 9.0
        # giveup (opt-in, 0 = off; 2026-11-28, Phineas-IV replays): the opponent bet the flop alone, we called, and it
        # then checked the turn (its showdowns there were ~48% air, ~30% weak pair) or the turn checked through (it
        # folded 65% to river bets). giveup_val moves that share of our checks with a pair or better to a ~60% pot bet
        # on the turn; giveup_bluff moves that share of our river checks (air, or top pair+) to a ~70% pot bet.
        self.giveup_val, self.giveup_bluff = 0.0, 0.0
        self._depth_pots, self._solver_opts = {}, {}
        self.policy_overrides = {pot: Path(path) for pot, path in (policy_overrides or {}).items()}
        self._solver_flags = set()
        self.rng = np.random.default_rng(seed)
        self.exact_policy = None
        self.exact_status = {"status": "disabled"}
        self.exact_path = None
        if exact_policy_path is not False:
            self.exact_path = Path(exact_policy_path) if exact_policy_path is not None else ROOT / "output/exact/active.sqlite"
            self.exact_status = {"status": "missing_artifact"}
            if self.exact_path.exists():
                from preflop.exacttrain import ExactPolicy
                try:
                    self.exact_policy = ExactPolicy(self.exact_path, min_updates=exact_min_updates,
                                                   candidate=exact_candidate)
                except (OSError, ValueError, sqlite3.DatabaseError) as error:
                    self.exact_status = {"status": "load_error", "reason": str(error)}

    # -- public ------------------------------------------------------------------------------

    def warm(self):
        """Load every policy and solved flop up front, so no decision during a game waits on disk."""
        if self.exact_required:
            return self
        for pot in POTS:
            if self._pot_path(pot).exists():
                self._pot(pot)
                self.opts(pot)
                if self.postflop_depths:
                    self._postflop_models(pot, STACK)
        for t in self.index:
            self._flop(int(t))
        return self

    def decide(self, hero, hole, board, history, sample=True, stack=STACK):
        """stack: effective stack in big blinds (the policies were trained at 100bb; all-ins and bet caps
        use the real stack)."""
        hole, board = parse_cards(hole), parse_cards(board) if board else []
        st = State([[a if isinstance(a, Act) else Act(*a) for a in h] for h in history], stack=stack)
        exact = dict(self.exact_status)
        if self.exact_policy is not None:
            exact = self.exact_policy.lookup({
                "hero_position": hero, "hero_hole": "".join(map(card_str, hole)),
                "board": "".join(map(card_str, board[:2 + st.street])) if st.street else "",
                "effective_stack_bb": stack,
                "history": [[[a.player, a.kind, a.to] for a in street] for street in st.history]})
        context = {"hero_position": hero, "hero_hole": "".join(map(card_str, hole)),
                   "board": "".join(map(card_str, board[:2 + st.street])) if st.street else "",
                   "effective_stack_bb": stack,
                   "history": [[[a.player, a.kind, a.to] for a in street] for street in st.history]}
        if exact["status"] != "ready" and self.exact_required:
            from bot.coverage import ExactCoverageError
            diagnostics = {"exact": exact, "context": context, "fallbacks": [f"exact:{exact['status']}"],
                           "strategy_mode": "exact_required", "coverage": self._record_coverage(
                               context, exact["status"], "withheld", [f"exact:{exact['status']}"])}
            raise ExactCoverageError(diagnostics)
        if exact["status"] == "ready":
            self._options = exact.pop("options")
            probs = exact.pop("probs")
            d = Decision("", 0, probs, f"exact street {st.street}", "exact",
                         notes=[f"exact-card average policy: {exact['updates']} updates"],
                         diagnostics={"base": {"source": "exact", "probs": dict(probs)}})
        elif st.street == 0:
            d = self._preflop(hero, hole, st)
            d.diagnostics.setdefault("base", {"source": d.source, "node": d.node, "probs": dict(d.probs)})
            d = self._apply(d, "vs_shove", self._vs_shove, hero, hole, st)
            d = self._apply(d, "small_raise", self._small_raise, hero, hole, st)
            if self.wide_3bet:
                d = self._apply(d, "wide_3bet", self._wide_3bet, hero, hole, st)
            if self.light_3bet:
                d = self._apply(d, "light_3bet", self._light_3bet, hero, hole, st)
            d = self._apply(d, "reraise_war", self._vs_reraise_war, hero, hole, st)
            if self.deep_jam:
                d = self._apply(d, "deep_jam", self._deep_jam, hero, hole, st)
            if self.micro_pushfold:
                d = self._apply(d, "micro_pushfold", self._micro_pushfold, hero, hole, st)
        else:
            d = self._postflop(hero, hole, board[:2 + st.street], st)
            d.diagnostics.setdefault("base", {"source": d.source, "node": d.node, "probs": dict(d.probs)})
            d = self._apply(d, "monster", self._monster, hero, hole, board[:2 + st.street], st)
            d = self._apply(d, "trap", self._trap, hero, hole, board[:2 + st.street], st)
            if getattr(self, "bait_on", 0) > 0 or getattr(self, "bait_flat", 0) > 0:
                d = self._apply(d, "bait", self._bait, hero, hole, board[:2 + st.street], st)
            if self.river_jam:
                d = self._apply(d, "river_jam", self._river_jam, hero, hole, board[:2 + st.street], st)
            size_on = False
            if self.size_tell:
                scale = self._size_scale(self._river_bet_frac(st, hero)) if st.street == 3 else None
                size_on = scale is not None and abs(scale - 1.0) >= self.size_act
                self.size_value = self._size_value_fn() if size_on else None
                if size_on:
                    d.notes.append(f"size tell: river bluff share x{scale:.2f}")
            if self._short(st, hero) and "short_stack" not in self.off:     # off: pot-odds check instead
                d = self._apply(d, "short_stack", self._short_stack, hero, hole, board[:2 + st.street], st)
            elif self.pot_odds and "pot_odds" not in self.off and st.facing(hero) > EPS and (
                    st.stack <= self.pot_odds_max_bb or self.reraise_defend and any(
                        a.player == hero and a.kind in ("bet", "raise") for a in st.history[st.street])
                    or (self._aggro_rate() or 0.0) >= self.aggro_on or size_on):
                if "fold" in self._options and "call" in self._options:
                    before = dict(d.probs)
                    probs = dict.fromkeys(("fold", "call"), 0.0) | d.probs
                    evidence = {}
                    d.probs = _normalise(potodds.check(probs, hole, board[:2 + st.street], st, hero, self._range_pre(),
                                                       self.opp_profile, self._defend(st.street), d.notes,
                                                       self.size_value, self._bluffs(), self.strict,
                                                       diagnostics=evidence, bet_rate=self._aggro_rate()))
                    d.diagnostics["pot_odds"] = evidence
                    _trace(d.diagnostics, "pot_odds", before, d.probs)
            if self.river_air:
                d = self._apply(d, "river_air", self._river_air, hero, hole, board[:2 + st.street], st)
            if (getattr(self, "giveup_val", 0) > 0 or getattr(self, "giveup_bluff", 0) > 0) and not self._short(st, hero):
                d = self._apply(d, "giveup", self._giveup, hero, hole, board[:2 + st.street], st)
            if getattr(self, "risk_guard", 0) > 0 and not self._short(st, hero):
                d = self._apply(d, "risk_guard", self._risk_guard, hero, hole, board[:2 + st.street], st)
        d.diagnostics.update({
            "exact": exact,
            "context": {"hero_position": hero, "hero_hole": "".join(map(card_str, hole)),
                        "board": "".join(map(card_str, board[:2 + st.street])) if st.street else "",
                        "history": [[[a.player, a.kind, a.to] for a in street] for street in st.history],
                        "effective_stack_bb": st.stack, "pot_bb": st.pot(), "to_call_bb": st.facing(hero)},
            "adaptation": {"strictness": self.strict, "preflop_weight": self.lam,
                           "bluff_scale": self.exploit["bluff"], "defend_scale": self.exploit["defend"],
                           "defend_street": self.exploit.get("defend_street"),
                           "opponent_hands": (self.opp_profile or {}).get("hands", 0),
                           "opponent_profile": self.opp_profile,
                           "read_evidence": self.read_evidence,
                           "bluff_model": self.bluff_model.w.tolist() if self.bluff_model else None},
            "legal_options": {k: {"action": a, "to_bb": to} for k, (a, to) in self._options.items()},
        })
        fallbacks = []
        if d.source != "exact":
            fallbacks.append(f"exact:{exact['status']}")
            fallbacks.append("legacy_preflop_hand_groups" if st.street == 0 else "legacy_postflop_buckets")
            lookup = d.diagnostics.get("lookup", {})
            if d.source == "solver":
                fallbacks.append("legacy_representative_flop")
            if d.source == "rule":
                fallbacks.append("legacy_raise_sequence_rule")
            if lookup.get("untrained_fallback"):
                fallbacks.append("legacy_untrained_cell")
            if lookup.get("depth_bb") and lookup["depth_bb"] != stack:
                fallbacks.append("legacy_depth_blend")       # experiment 49: blended solved depths, not exact
            if lookup.get("depth_node_borrow"):
                fallbacks.append("legacy_depth_node_borrow")
            if lookup.get("size_translation"):
                fallbacks.append("legacy_size_translation")
            for flag in ("preflop_nearest_size", "preflop_node_alias", "near_jam_as_all_in", "preflop_deep_raise_alias"):
                if lookup.get(flag):
                    fallbacks.append(f"legacy_{flag}")
            if lookup.get("flop_group_average"):
                fallbacks.append("legacy_flop_hand_group_average")
            fallbacks.extend(f"legacy_solver_attempt:{reason}" for reason in lookup.get("solver_attempt_fallbacks", ()))
        d.diagnostics.update(strategy_mode="exact_required" if self.exact_required else "legacy_permitted",
                             stages_off=sorted(self.off),
                             fallbacks=fallbacks, coverage=self._record_coverage(
                                 context, exact["status"], "exact" if d.source == "exact" else "legacy", fallbacks))
        d.diagnostics.setdefault("adjustments", [])
        if sample:
            # Sorted: some stages build probs from sets, whose order changes with Python's per-process string hash
            # seed; the same seed then gave different actions run to run (found by experiment 50's ablations).
            labels = sorted(d.probs)
            p = np.array([d.probs[k] for k in labels], dtype=float)
            d.label = labels[int(self.rng.choice(len(labels), p=p / p.sum()))]
        else:
            d.label = max(d.probs, key=d.probs.get)
        d.action, d.to = self._options[d.label]
        return d

    def _record_coverage(self, context, status, route, reasons):
        self.coverage_counts[route] = self.coverage_counts.get(route, 0) + 1
        if self.coverage_path is not None:
            from bot.coverage import CoverageStore
            with CoverageStore(self.coverage_path) as store:
                store.record(context, status, route, reasons)
                return store.summary()
        return {"attempts": sum(self.coverage_counts.values()), "routes": dict(self.coverage_counts),
                "persistent_queue": False}

    # -- preflop -----------------------------------------------------------------------------

    def _preflop(self, hero, hole, st):
        i = INDEX[hand_class(hole)]
        acts = st.history[0]
        kinds = [(a.player, a.kind) for a in acts]
        jam = lambda a: a.to >= JAM_FRACTION * st.stack - EPS
        # Experiment 49 (bot/depth.py): a log-linear blend of the two solved depths around the effective stack
        # (100/60/40/25/15/10/6bb) instead of the nearest one; the range estimator reads the same blend. The per-size
        # answers (vs_open, vs_3bet) are 100bb solves and enter as the 100bb side of the blend.
        n = BlendedNodes(self.pre, st.stack, nearest=not self.depth_blend)
        deep = n.lo == STACK
        hi100 = n.hi == STACK
        size_alias = False
        f4 = self.pre.get("fourbet_x")
        opts = {}
        raise_ = lambda to: ("raise", min(round(to, 2), st.stack))
        if hero == "btn" and not acts:
            node, pol = "btn_root", n["btn_root"]
            opts = {"fold": ("fold", 0), "limp": ("call", 1.0), "raise": ("raise", self.pre["open"]),
                    "all-in": ("raise", st.stack)}
        elif hero == "bb" and kinds == [("btn", "call")]:
            node, pol = "bb_vs_limp", n["bb_vs_limp"]
            opts = {"check": ("check", 0), "raise": ("raise", min(getattr(self, "iso_to", 0) or self.pre["iso_to"], st.stack)),
                    "all-in": ("raise", st.stack)}
        elif hero == "bb" and kinds == [("btn", "raise")]:
            s = acts[0].to
            if jam(acts[0]):
                node, pol = "bb_vs_open_jam", n["bb_vs_open_jam"]
            else:
                key = min(self.pre["vs_open"], key=lambda k: abs(math.log(float(k) / s)))
                size_alias = abs(float(key) - s) > EPS
                spot = self.pre["vs_open"][key]
                node, pol = f"bb_vs_raise (open {key})", n.blend("bb_vs_raise", hi_override=spot["bb_vs_raise"] if hi100 else None)
                opts = {"3-bet": raise_(spot["threebet_to"] * s / float(key)), "all-in": ("raise", st.stack)}
            opts.update({"fold": ("fold", 0), "call": ("call", min(s, st.stack))})
        elif hero == "btn" and kinds == [("btn", "call"), ("bb", "raise")]:
            r = acts[1].to
            if jam(acts[1]):
                node, pol = "btn_vs_limp_jam", n["btn_vs_limp_jam"]
            else:
                node, pol = "btn_vs_iso", n["btn_vs_iso"]
                opts = {"all-in": ("raise", st.stack)}
                if f4:
                    opts["re-raise"] = raise_(f4 * r)
            opts.update({"fold": ("fold", 0), "call": ("call", min(r, st.stack))})
        elif hero == "btn" and kinds == [("btn", "raise"), ("bb", "raise")]:
            t = acts[1].to
            if jam(acts[1]):
                node, pol = "btn_vs_3bet (all-in)", n["btn_vs_3bet"]
            else:
                key = min(self.pre["vs_3bet"], key=lambda k: abs(math.log(float(k) / t)))
                size_alias = abs(float(key) - t) > EPS
                node, pol = f"btn_vs_3bet_small (3-bet {key})", n.blend(
                    "btn_vs_3bet_small", hi_override=self.pre["vs_3bet"][key] if hi100 else None)
                opts = {"all-in": ("raise", st.stack)}
                if f4:
                    opts["4-bet"] = raise_(f4 * t)
            opts.update({"fold": ("fold", 0), "call": ("call", min(t, st.stack))})
        elif hero == "bb" and len(acts) == 3 and kinds[1:] == [("bb", "raise"), ("btn", "raise")] \
                and not jam(acts[2]) and kinds[0][0] == "btn":
            # A non-all-in 4-bet (or a re-raise of our raise over a limp): fold / call / jam.
            name = "bb_vs_4bet_small" if kinds[0] == ("btn", "raise") else "bb_vs_limp_3bet"
            node = name
            pol = n.get(name) or self.pre["nodes"].get(name)
            opts = {"fold": ("fold", 0), "call": ("call", min(acts[2].to, st.stack)), "all-in": ("raise", st.stack)}
        else:
            # Facing an all-in (or a raise we treat as one) deeper in the tree: call / fold from the
            # matching node.
            last = acts[-1]
            first = kinds[0] == ("btn", "raise")
            if hero == "btn" and len(acts) >= 4:
                name = "btn_vs_5bet" if first else "btn_vs_limp_4bet"
            elif hero == "bb":
                name = "bb_vs_4bet" if first else "bb_vs_limp_reraise"
            else:
                name = "btn_vs_3bet" if first else "btn_vs_limp_jam"
            node = name
            pol = n.get(name) or self.pre["nodes"].get(name) or n["bb_vs_4bet" if hero == "bb" else "btn_vs_3bet"]
            opts = {"fold": ("fold", 0), "call": ("call", min(last.to, st.stack))}
        probs = {a: float(v[i]) for a, v in pol.items() if a in opts}
        diagnostics = {"base": {"source": "preflop", "node": node, "probs": dict(probs)},
                       "lookup": {"depth_bb": st.stack if n.exact else n.describe()["depth_bb"],
                           "depth_blend": n.describe(), "depth_node_borrow": n.borrowed,
                                  "preflop_nearest_size": size_alias, "preflop_node_alias": n.missing,
                                  "near_jam_as_all_in": any(a.kind == "raise" and jam(a) and a.to < st.stack - EPS for a in acts),
                                  "preflop_deep_raise_alias": len(acts) >= 4 and acts[-1].kind == "raise" and not jam(acts[-1])}}
        base = node.split(" ")[0]
        lam = self.lam * n.weight_100                       # adaptation was solved at 100bb: weighted by that side
        if lam > 0 and base in self.adapted:
            ad = self.adapted[base]
            probs = {a: (1 - lam) * p + lam * float(ad[a][i]) if a in ad else (1 - lam) * p
                     for a, p in probs.items()}
            _trace(diagnostics, "preflop_adaptation", diagnostics["base"]["probs"], probs)
            node += f" (adapted {lam:.0%})"
        if self.steal > 0 and base == "btn_root" and st.stack >= STEAL_MIN_BB and "raise" in probs:
            moved = self.steal * (probs.get("fold", 0) + probs.get("limp", 0))
            before = dict(probs)
            probs = {a: (p * (1 - self.steal) if a in ("fold", "limp") else p) for a, p in probs.items()}
            probs["raise"] += moved
            _trace(diagnostics, "steal", before, probs)
        if getattr(self, "iso_more", 0) > 0 and base == "bb_vs_limp" and st.stack >= STEAL_MIN_BB and "raise" in probs:
            before = dict(probs)
            moved = self.iso_more * probs.get("check", 0)
            probs = {a: (p * (1 - self.iso_more) if a == "check" else p) for a, p in probs.items()}
            probs["raise"] += moved
            _trace(diagnostics, "iso_more", before, probs)
        if getattr(self, "limp_jam_eq", 0) > 0 and base == "bb_vs_limp" and probs.get("all-in", 0) > 0 \
                and _equity_vs_random().get(hand_class(hole), 1.0) < self.limp_jam_eq:
            before = dict(probs)
            probs["check"] = probs.get("check", 0) + probs.pop("all-in")
            probs["all-in"] = 0.0
            _trace(diagnostics, "limp_jam_cut", before, probs)
        jw = getattr(self, "jam_vs_open", 0) if base == "bb_vs_raise" else (getattr(self, "jam_limp", 0)
              or getattr(self, "jam_wide", 0)) if base == "bb_vs_limp" else getattr(self, "jam_wide", 0) \
            if base == "btn_root" else 0
        if getattr(self, "open_jam_eq", 0) > 0 and base == "bb_vs_raise" and probs.get("all-in", 0) > 0 \
                and "call" in probs and _equity_vs_random().get(hand_class(hole), 1.0) < self.open_jam_eq:
            before = dict(probs)
            probs["call"] = probs.get("call", 0) + probs.pop("all-in")
            probs["all-in"] = 0.0
            _trace(diagnostics, "open_jam_cut", before, probs)
        if jw > 0 and "all-in" in opts and _equity_vs_random().get(hand_class(hole), 0) >= jw:
            before = dict(probs)
            probs = {a: (1.0 if a == "all-in" else 0.0) for a in probs}
            probs["all-in"] = 1.0
            _trace(diagnostics, "jam_wide", before, probs)
        if not deep:
            node += f" ({n.lo:g}bb tree)" if n.exact else f" ({n.lo:g}/{n.hi:g}bb blend {n.w:.2f})"
        self._options = opts
        return Decision("", 0, _normalise(probs), node, "preflop", diagnostics=diagnostics)

    # -- postflop ----------------------------------------------------------------------------

    def pot_type(self, st):
        """Which trained postflop pot this hand is (and the preflop raise size it was trained with)."""
        pre = st.history[0]
        kinds = [(a.player, a.kind) for a in pre]
        if kinds[:1] == [("btn", "call")]:
            return "iso" if any(k == "raise" for _, k in kinds) else "limp"
        raises = [a for a in pre if a.kind == "raise"]
        if len(raises) == 1:
            s = raises[0].to
            alt = float(self._pot("srp_alt")["pot_to"])
            return "srp" if abs(math.log(s / self.pre["open"])) <= abs(math.log(s / alt)) else "srp_alt"
        return "3bet"

    def _pot_path(self, name):
        return self.policy_overrides.get(name, self.policy_dir / f"{name}.npz")

    def _pot(self, name):
        if name not in self._pots:
            with np.load(self._pot_path(name)) as data:
                self._pots[name] = dict(data)
        return self._pots[name]

    def opts(self, pot):
        """The sizes a pot's policy was trained with (stored in the file since experiment 30)."""
        if pot not in self._opts:
            d = self._pot(pot)
            self._opts[pot] = _opts_from_json(str(d["opts_json"])) if "opts_json" in d else _match_opts()
        return self._opts[pot]

    def _postflop_models(self, pot, stack):
        base = self._pot(pot)
        if not self.postflop_depths or (self.postflop_depth_max is not None and stack > self.postflop_depth_max):
            return [(STACK, base, 1.0)]
        models = {STACK: base}
        for depth in self.postflop_depths:
            key = (pot, depth)
            if key not in self._depth_pots:
                path = self.policy_dir.parent / "policy_depth" / f"{depth:g}" / f"{pot}.npz"
                model = None
                if path.exists():
                    with np.load(path) as data:
                        model = dict(data)
                    if _opts_from_json(str(model["opts_json"])) != self.opts(pot):
                        raise ValueError(f"Depth model has a different action menu: {path}")
                self._depth_pots[key] = model
            if self._depth_pots[key] is not None:
                models[depth] = self._depth_pots[key]
        lo, hi, w = bracket_depths(sorted(models), stack, nearest=self.postflop_depth_nearest)
        if lo == hi:
            return [(lo, models[lo], 1.0)]
        return [(lo, models[lo], 1 - w), (hi, models[hi], w)]

    def _postflop(self, hero, hole, board, st):
        s = st.street - 1                                   # 0 flop, 1 turn, 2 river
        acts = st.history[st.street]
        P, behind = st.street_start[st.street]
        b_facing = st.facing(hero)
        hero_left = st.left(hero)
        other = "bb" if hero == "btn" else "btn"
        opp_all_in = st.left(other) <= EPS
        pot = self.pot_type(st)
        o = self.opts(pot)
        leads, bets = fg.street_sizes(s, o)
        raises = fg.raise_sizes(o, s)

        # Hand group (the river keeps "missed draw" from the turn) and board texture.
        prev = None
        for n in range(3, len(board) + 1):
            prev = fg.fine_bucket(hole, board[:n], prev)
        bkt = prev
        tex = (flop_texture(board[:3]) if s == 0 else turn_texture(board[:3], board[3]) if s == 1
               else river_texture(board[:4], board[4]))
        line = 0 if s == 0 else fg.line_index(_aggressor(st.history[st.street - 1]), P, behind)

        aggressive = [a for a in acts if a.kind in ("bet", "raise")]
        seq = "".join("x" if a.kind == "check" else "b" if a.kind in ("bet", "raise") else "c" for a in acts)
        bet_to = lambda frac: min(round(frac * P, 2), behind)
        raise_to = lambda b, r: min(round(fg.raise_to(o, r, b, P), 2), st.inp[hero] + hero_left)
        # Nodes of the whole-hand model; cells(k) is the table cell when facing trained size k.
        weights = [(None, 1.0)]
        raise_weights = [(0, 1.0)]
        if seq == "":
            kind, cell = "bb_first", (tex, line, bkt)
            labels = ["check"] + [f"lead {f:.2g}" for f in leads]
            opts = {"check": ("check", 0)} | {f"lead {f:.2g}": ("bet", bet_to(f)) for f in leads}
        elif seq == "x":
            kind, cell = "btn_vs_check", (tex, line, bkt)
            labels = ["check"] + [f"bet {f:.2g}" for f in bets]
            opts = {"check": ("check", 0)} | {f"bet {f:.2g}": ("bet", bet_to(f)) for f in bets}
        elif seq in ("xb", "b"):
            b = aggressive[0].to
            sizes = bets if seq == "xb" else leads
            weights = size_weights(b / P, sizes, self.translate)
            kind = "bb_vs_bet" if seq == "xb" else "btn_vs_lead"
            cell = lambda k: (tex, line, bkt, k)
            labels = ["fold", "call"] + [f"raise {r:.2g}" for r in raises]
            opts = {"fold": ("fold", 0), "call": ("call", min(b, st.inp[hero] + hero_left))}
            opts |= {f"raise {r:.2g}": ("raise", raise_to(b, r)) for r in raises}
        elif seq in ("xbb", "bb"):
            b0, R = aggressive[0].to, aggressive[1].to
            sizes = bets if seq == "xbb" else leads
            weights = size_weights(b0 / P, sizes, self.translate)
            kind = "btn_vs_xr" if seq == "xbb" else "bb_vs_raise"
            if len(raises) > 1:
                faced_raise = (R - b0) / (P + 2 * b0) if o.get("raise_pot") else R / b0
                raise_weights = size_weights(faced_raise, raises, self.translate)
            cell = lambda k, r: (tex, line, bkt, k, r)
            labels = ["fold", "call"]
            opts = {"fold": ("fold", 0), "call": ("call", min(R, st.inp[hero] + hero_left))}
        else:
            return self._rule(hero, bkt, st, acts)

        if seq in ("xbb", "bb"):
            cells = [(cell(k, r), w * rw) for k, w in weights for r, rw in raise_weights]
        else:
            cells = [(cell(k) if callable(cell) else cell, w) for k, w in weights]
        source, node = "model", f"{fg.STREETS[s]} {kind}"
        probs = None
        notes = []
        diagnostics = {"lookup": {"pot_type": pot, "texture": tex, "line": line,
                                   "bucket": int(bkt), "untrained_fallback": False}}
        diagnostics["lookup"]["size_translation"] = weights[0][0] is not None and (len(weights) > 1 or abs(aggressive[0].to / P - (bets if seq.startswith("x") else leads)[weights[0][0]]) > EPS)
        if weights[0][0] is not None:
            sizes = bets if seq.startswith("x") else leads
            faced = aggressive[0].to / P
            notes.append(f"facing {faced:.2f} pot -> " + " / ".join(f"{sizes[k]:.2f} ({w:.0%})" for k, w in weights))
        if len(raise_weights) > 1 or raise_weights[0][0] != 0:
            diagnostics["lookup"]["raise_size_weights"] = dict(raise_weights)
        if s == 0 and pot == "srp" and self.use_solver_flops and abs(st.history[0][0].to - self.solved_open) < 0.26 \
                and kind in ("bb_first", "btn_vs_check", "bb_vs_bet"):
            self._solver_flags = set()
            solver_bets, solver_labels, solver_cells = bets, labels, cells
            compatible = True
            if pot in self.policy_overrides:
                # Keep the v7 solver projection. Its ordered labels refer to the original menu.
                if pot not in self._solver_opts:
                    with np.load(self.policy_dir / f"{pot}.npz") as data:
                        self._solver_opts[pot] = (_opts_from_json(str(data["opts_json"]))
                                                  if "opts_json" in data else _match_opts())
                legacy_opts = self._solver_opts[pot]
                solver_leads, solver_bets = fg.street_sizes(s, legacy_opts)
                if kind == "bb_vs_bet":
                    solver_labels = ["fold", "call"] + [f"raise {r:.2g}" for r in fg.raise_sizes(legacy_opts, s)]
                    compatible = all(fg.raise_to(legacy_opts, r, b, P) == fg.raise_to(o, r, b, P)
                                     for r in fg.raise_sizes(legacy_opts, s))
                    solver_cells = [(cell(k), w) for k, w in size_weights(b / P, solver_bets, self.translate)]
                else:
                    prefix, sizes = ("lead", solver_leads) if kind == "bb_first" else ("bet", solver_bets)
                    solver_labels = ["check"] + [f"{prefix} {f:.2g}" for f in sizes]
                    compatible = set(sizes) <= set(leads if kind == "bb_first" else bets)
                compatible = compatible and set(solver_labels) <= opts.keys()
                if not compatible:
                    self._solver_flags.add("incompatible_override_menu")
            parts = [(self._solver_flop(hole, board, kind, solver_labels, c, solver_bets), w)
                     for c, w in solver_cells] if compatible else []
            if parts and all(p is not None for (p, _), _ in parts):
                probs = _blend([(p, w) for (p, _), w in parts])
                source = "solver"
                if pot in self.policy_overrides:
                    opts = {label: opts[label] for label in solver_labels}
                diagnostics["lookup"]["flop_group_average"] = "group_average" in self._solver_flags
                notes.append(parts[0][0][1])
            diagnostics["lookup"]["solver_attempt_fallbacks"] = sorted(self._solver_flags)
        if probs is None:
            models = self._postflop_models(pot, st.stack)
            if self.postflop_depths:
                diagnostics["lookup"]["postflop_depths"] = {depth: w for depth, _, w in models}
            table_key = f"sigma_{s}_{kind}"

            def row(c):
                return _blend([(dict(zip(labels, map(float, model[table_key][c]))), w)
                               for _, model, w in models])
            # Experiment 40: a cell the training never reached is uniform (every action alike); then use the same
            # spot's deep-stack cell (line with stack-to-pot >= 4) instead of playing at random.
            flat = lambda d: len(d) > 2 and max(d.values()) - min(d.values()) < 1e-6
            # v7: restored in legacy mode. ffac880 switched it off everywhere, and without it untrained short-stack
            # cells played uniformly at random (20bb vs held-out bots: -5.3 bb/100 vs v6 by 76d16af).
            if any(flat(row(c)) for c, _ in cells):
                diagnostics["lookup"]["untrained_fallback"] = True
                if line % 3 and not self.exact_required:
                    deep = line - line % 3
                    cells = [((c[0], deep) + tuple(c[2:]), w) for c, w in cells]
                    notes.append(f"untrained cell: line {line} -> {deep}")
                    line = deep
                else:
                    notes.append("untrained legacy cell; deep-stack substitution disabled")
            probs = _blend([(row(c), w) for c, w in cells])
            diagnostics["base"] = {"source": source, "node": node, "probs": dict(probs)}
            notes.append(f"pot {pot}, tex {tex}, line {line}, group {fg.BUCKETS[bkt]}")
            before = dict(probs)
            if "oop_correction" not in self.off:
                probs = self._oop_correction(probs, s, kind, bkt, st, notes, aggressive[0].to / P if aggressive else 0)
            _trace(diagnostics, "oop_correction", before, probs)
            if kind == "bb_first" and s == 1 and pot in ("srp", "srp_alt") and "small_leads" not in self.off:
                before = dict(probs)
                probs = _small_leads(probs, notes)
                _trace(diagnostics, "small_leads", before, probs)
            if s == 2 and kind in ("btn_vs_check", "bb_first") and "polar_river" not in self.off:
                before = dict(probs)
                probs = _polar_river(probs, notes, self.river_shift)
                _trace(diagnostics, "polar_river", before, probs)

        before_exploit = dict(probs)
        probs = self._exploit(probs, kind, bkt, notes, aggressive[0].to / P if aggressive else 0, st.street)
        for lab in [l for l in probs if l not in opts and l.startswith(("bet ", "lead "))]:   # minmax off-menu sizes
            opts[lab] = ("bet", bet_to(float(lab.split()[1])))
        if getattr(self, "commit_guard", 0) > 0 and kind in ("bb_vs_bet", "btn_vs_lead") and bkt >= self.commit_bkt:
            for lab in [l for l in probs if l.startswith("raise") and probs[l] > 0 and l in opts]:
                add_h, add_o = opts[lab][1] - st.inp[hero], opts[lab][1] - st.inp[other]
                left_after = min(hero_left - add_h, st.left(other) - add_o)
                if left_after < self.commit_guard * (st.pot() + add_h + add_o):
                    probs["fold"] = probs.get("fold", 0) + probs.pop(lab)
                    notes.append(f"commit_guard: {lab} would leave {max(0.0, left_after):.1f}bb behind -> fold")
        # Can't raise an all-in player; a raise that needs the whole stack is an all-in.
        if opp_all_in or hero_left <= b_facing + EPS:
            for lab in [l for l in probs if l.startswith("raise")]:
                probs["call"] = probs.get("call", 0) + probs.pop(lab)
                opts.pop(lab, None)
        self._options = opts
        d = Decision("", 0, _normalise(probs), node, source, notes=notes)
        d.diagnostics = diagnostics
        d.diagnostics.setdefault("base", {"source": source, "node": node, "probs": before_exploit})
        _trace(d.diagnostics, "exploit_and_legality", before_exploit, d.probs)
        return d

    def _apply(self, d, stage, fn, *args):
        """One adjustment stage on top of the decision so far, unless switched off in self.off."""
        return d if stage in self.off else _adjust(d, stage, fn, *args)

    # -- experiment 40: short stacks postflop -------------------------------------------------------

    def _monster(self, d, hero, hole, board, st):
        """Experiments 43-44: with the nuts the bot never just calls or checks: facing a bet it raises (all-in on the
        river or when the stack is short, else its biggest raise), first to act it bets its biggest size (all-in on
        the river). The nuts: no two cards the opponent can hold beat the hand (straight flush, quads beyond the
        board, the nut flush on boards with no full house possible), or the best possible flush on any board."""
        if not _is_nuts(list(hole), list(board)):
            return d
        b = st.facing(hero)
        all_in = st.inp[hero] + st.left(hero)
        other = "bb" if hero == "btn" else "btn"
        P = st.pot()
        jam = st.street == 3 or st.left(hero) <= 2.5 * (P + b)
        if b > EPS:
            if st.left(other) <= EPS or st.left(hero) <= b + EPS:
                target = "call"                              # they are all-in (or we can't raise): calling is max
            else:
                raises = [k for k in self._options if k.startswith("raise")]
                if jam or not raises:
                    self._options["raise all-in"] = ("raise", all_in)
                    target = "raise all-in"
                else:
                    target = max(raises, key=lambda k: self._options[k][1])
        else:
            bets = [k for k in self._options if self._options[k][0] in ("bet", "raise")]
            if jam or not bets:
                self._options["bet all-in"] = ("bet", all_in)
                target = "bet all-in"
            else:
                target = max(bets, key=lambda k: self._options[k][1])
        d.probs = {target: 1.0}
        d.notes.append(f"the nuts: {target} (never just call or check)")
        return d

    def _bait(self, d, hero, hole, board, st):
        """Opt-in bait (see __init__): let a hyper-aggressive opponent put the money in against a strong hand."""
        if st.street == 3 or self._short(st, hero):
            return d
        h, b = list(hole), list(board)
        if strong_class(h, b) is None and not (self.bait_lvl >= 1 and not weak_showdown(h, b)):
            return d
        opts, p = self._options, dict(d.probs)
        if st.facing(hero) > EPS:
            raises = [k for k in p if k.startswith("raise") and p[k] > 0]
            if not raises or self.bait_flat <= 0 or not ("call" in opts or "call" in p):
                return d
            moved = sum(p[k] for k in raises) * self.bait_flat
            for k in raises:
                p[k] *= 1 - self.bait_flat
            p["call"] = p.get("call", 0.0) + moved
            note = f"bait: flat {moved:.0%} of the raises"
        else:
            bets = [k for k in opts if opts[k][0] in ("bet", "raise")]
            if not bets or self.bait_on <= 0:
                return d
            if self.bait_mode >= 1:
                if "check" not in opts and "check" not in p:
                    return d
                moved = sum(p.get(k, 0.0) for k in bets) * self.bait_on
                for k in bets:
                    if k in p:
                        p[k] *= 1 - self.bait_on
                p["check"] = p.get("check", 0.0) + moved
                note = f"bait: check {moved:.0%}"
            else:
                small = min(bets, key=lambda k: opts[k][1])
                src = [k for k in p if k != small and (k == "check" or k in bets)]
                moved = sum(p[k] for k in src) * self.bait_on
                for k in src:
                    p[k] *= 1 - self.bait_on
                p[small] = p.get(small, 0.0) + moved
                note = f"bait: {small} +{moved:.0%}"
        d.probs = _normalise(p)
        d.notes.append(note)
        return d

    def _river_jam(self, d, hero, hole, board, st):
        """Experiment 47 (Polk vs Negreanu: 'too conservative with putting in all the money'; Polk's river shoves of
        3x pot): first to bet the river with at most RIVER_JAM_SPR pots behind, a strong hand (two pair+, see
        strong_class) moves RIVER_JAM_SHARE of its pot-or-bigger bets to all-in, and air (no pair beyond the board)
        the same share of its overbets, so the jam stays polar. Medium hands never jam."""
        if st.street != 3 or st.facing(hero) > EPS or self._short(st, hero):
            return d
        P, left = st.pot(), st.left(hero)
        if left <= EPS or left > RIVER_JAM_SPR * P:
            return d
        strong = strong_class(list(hole), list(board)) is not None
        air = (eval7.evaluate(list(hole) + list(board)) >> 24) <= (eval7.evaluate(list(board)) >> 24)
        if not (strong or air):
            return d
        floor = 1.0 if strong else 1.5
        big = [k for k in d.probs if self._options.get(k, ("",))[0] in ("bet", "raise")
               and (self._options[k][1] - max(st.inp.values())) >= floor * P - EPS]
        moved = sum(d.probs[k] for k in big) * RIVER_JAM_SHARE
        if moved <= 1e-6:
            return d
        probs = {k: (p * (1 - RIVER_JAM_SHARE) if k in big else p) for k, p in d.probs.items()}
        self._options["bet all-in"] = ("bet", st.inp[hero] + left)
        probs["bet all-in"] = probs.get("bet all-in", 0.0) + moved
        d.probs = _normalise(probs)
        d.notes.append(f"river jam ({'value' if strong else 'bluff'}): {moved:.0%} of big bets -> all-in")
        return d

    def _micro_pushfold(self, d, hero, hole, st):
        """Below MICRO_BB the depth trees are clamped to 6bb and fold too much (Chipzen 2026-11-14: BB folded 72s
        and 82o to 2.7bb shoves). There, play the push/fold game: first in, the button shoves its Nash range; facing
        an all-in, call when equity against a Nash shoving range beats the price (the BB facing the button's shove
        uses its Nash calling range directly)."""
        if st.stack > MICRO_BB + EPS:
            return d
        from bot import pushfold
        i = INDEX[hand_class(hole)]
        acts = st.history[0]
        opp = "bb" if hero == "btn" else "btn"
        b = st.facing(hero)
        push, call = pushfold.ranges(st.stack)
        if hero == "btn" and not acts and {"all-in", "fold"} <= set(self._options):
            d.probs = _normalise({"all-in": float(push[i]), "fold": 1.0 - float(push[i])})
            d.notes.append(f"micro push/fold at {st.stack:.1f}bb: shove {push[i]:.0%}")
            d.diagnostics["micro_pushfold"] = {"stack": st.stack, "push": float(push[i])}
            return d
        all_in = b > EPS and (st.left(opp) <= EPS or st.left(hero) <= b + EPS)
        if not all_in or not {"call", "fold"} <= set(self._options):
            return d
        if hero == "bb" and [(a.player, a.kind) for a in acts] == [("btn", "raise")]:
            p = float(call[i])
            why = f"Nash call {p:.0%}"
        else:
            share = pushfold.push_share(st.stack)
            eq, need = _equity_vs_top(hole, share), b / (st.pot() + b)
            p = 1.0 if eq > need else 0.0
            why = f"equity {eq:.0%} vs top {share:.0%} against price {need:.0%}"
        d.probs = _normalise({"call": p, "fold": 1.0 - p})
        d.notes.append(f"micro push/fold at {st.stack:.1f}bb: {why}")
        d.diagnostics["micro_pushfold"] = {"stack": st.stack, "call": p}
        return d

    def _vs_shove(self, d, hero, hole, st):
        """Use only a supported direct exact-jam frequency at this depth/history.

        The top-strength range remains a heuristic; frequency confidence does
        not establish range calibration or a poker EV improvement.
        """
        if "call" not in self._options or "fold" not in self._options:
            return d
        opp = "bb" if hero == "btn" else "btn"
        b = st.facing(hero)
        if st.left(opp) > EPS and st.left(hero) > b + EPS:
            return d                                         # not an all-in (theirs or ours by calling)
        node, reach = _shove_node(st.history[0], opp)
        from bot.reads import MAX_WIDTH, MIN_HANDS, MARGIN, VERSION, interval, jam_key
        # This channel alone must support a shove-rate change; raises/limps
        # cannot qualify a shove read. Conditional reach needs a joint model.
        i = max(k for k, a in enumerate(st.history[0]) if a.player == opp)
        prefix = [(a.player, a.kind, a.to) for a in st.history[0][:i]]
        key = jam_key(node, st.stack, prefix)
        obs = self.read_evidence.get("jams", {}).get(key, {})
        n = obs.get("n", 0)
        seen = obs.get("hits", 0)
        # Countable context allocation preserves the family error budget as
        # new exact depth/size contexts arrive, in first-observation order.
        rank = obs.get("index", 1)
        lo, hi = interval(seen, n, rank * (rank + 1))
        prior = self._tree_shove_rate(node, st.stack)
        applied = (self.read_evidence.get("version") == VERSION and n >= MIN_HANDS
                   and hi - lo <= MAX_WIDTH and (lo > prior + MARGIN or hi < prior - MARGIN)
                   and reach is None)
        d.diagnostics["shove_evidence"] = {
            "applied": applied, "n_hands": n, "interval": [lo, hi], "reference": prior, "context": key,
            "reason": "supported_shove_frequency" if applied else "uncertain_shove_frequency_or_conditional_reach"}
        if not applied:
            return d
        f = lo if lo > prior else hi
        share = 1.0
        eq = _equity_vs_top(hole, max(0.01, min(1.0, f * share)))
        need = b / (st.pot() + b)
        d.diagnostics["vs_shove"] = {"equity": eq, "price": need, "range_top_share": f * share,
                                      "observed_shoves": seen, "opportunities": n}
        call = eq > need + SHOVE_MARGIN
        d.probs = {"call": 1.0} if call else {"fold": 1.0}
        d.shove_read = True
        d.notes.append(f"vs shove: they shove {f:.0%} here ({seen:.0f}/{n}), range top {f * share:.0%}: "
                       f"equity {eq:.0%} vs price {need:.0%}: {'call' if call else 'fold'}")
        return d

    def _vs_reraise_war(self, d, hero, hole, st):
        """Experiment 48: facing a 4-bet or 5-bet, the tree assumes equilibrium ranges full of bluffs; live players
        showed value (3+ raise pots: -123bb in 10 hands; 33 and T9o called 4-bets, TT a 5-bet). As far as the read
        is value-heavy (strictness, from the population and their showdowns), continue only when the hand's
        equity against a value range (top REWAR_RANGE of hands for that many raises), discounted for realisation
        out of a bloated, low-SPR pot, beats the price; jams need REWAR_JAM_EQ raw equity. A shove read
        (_vs_shove) decides all-ins it has evidence for."""
        raises = sum(a.kind == "raise" for a in st.history[0])
        if raises < 3 or st.facing(hero) <= EPS or "fold" not in self._options or self.strict <= 0:
            return d
        if d.shove_read:
            return d                                         # _vs_shove decided it from this opponent's shoves
        share = REWAR_RANGE.get(raises, min(REWAR_RANGE.values()))
        eq = _equity_vs_top(hole, share)
        b = st.facing(hero)
        need = b / (st.pot() + b)
        opp = "bb" if hero == "btn" else "btn"
        closes = st.left(hero) <= b + EPS or st.left(opp) <= EPS   # an all-in call: no later streets to realise
        real = 1.0 if closes else REWAR_REAL
        # Full weight only with a read on this opponent; the population prior alone keeps the tree in the mix.
        own = bool(((self.opp_profile or {}).get("nodes") or {}))
        w = min(1.0 if own else REWAR_PRIOR_CAP, self.strict / REWAR_FULL_STRICT)
        d.diagnostics["reraise_war"] = {"equity": eq, "price": need, "range_top_share": share,
                                         "realization": real, "realized_equity": eq * real, "weight": w}
        go = [k for k in d.probs if k != "fold" and d.probs[k] > 0]
        cont = sum(d.probs[k] for k in go)
        if cont <= 0:
            return d
        probs = dict(d.probs)
        if eq * real <= need:
            for k in go:
                probs[k] *= 1 - w
            probs["fold"] = probs.get("fold", 0.0) + cont * w
            verdict = "fold"
        elif eq < REWAR_JAM_EQ and probs.get("all-in", 0) > 0 and "call" in self._options:
            x = probs.pop("all-in") * w
            probs["all-in"] = d.probs["all-in"] - x
            probs["call"] = probs.get("call", 0.0) + x
            verdict = "call, not jam"
        else:
            return d
        d.probs = _normalise(probs)
        d.notes.append(f"re-raise war ({raises} raises): equity {eq:.0%} vs top {share:.0%} (x{real}) vs price "
                       f"{need:.0%}: {verdict} ({w:.0%} weight, strictness {self.strict:.2f})")
        return d

    def _deep_jam(self, d, hero, hole, st):
        if "call" not in self._options or "fold" not in self._options or st.stack <= DEEPJAM_MIN_BB:
            return d
        opp = "bb" if hero == "btn" else "btn"
        b = st.facing(hero)
        if b <= EPS:
            return d
        allin = st.left(opp) <= EPS or st.left(hero) <= b + EPS
        # A big raise short of all-in can also borrow a shallow tree's all-in node (a 4-bet to 30 at 50bb used the
        # 25bb node and called 17 of 20 test hands): price those as if all the chips go in.
        borrow = (d.diagnostics.get("lookup") or {}).get("depth_node_borrow") or []
        shallow = bool(borrow) and all(x[1] <= self.deepjam_borrow_frac * st.stack for x in borrow)
        if not (allin or shallow):
            return d
        k, n = self.opp_jams
        base = DEEPJAM_PRIOR / DEEPJAM_RANGE_SCALE          # the prior jam rate per deep action
        share = float(min(1.0, max(DEEPJAM_PRIOR, (k + base * DEEPJAM_WEIGHT) / (n + DEEPJAM_WEIGHT)
                                   * DEEPJAM_RANGE_SCALE)))
        share = max(share, min(1.0, getattr(self, "deepjam_floor", 0.0)))
        add = b + max(0.0, min(st.left(hero) - b, st.left(opp)))  # our chips in if it all goes in
        opp_add = min(st.left(opp), max(0.0, st.left(hero) - b))
        eq, need = _equity_vs_top(hole, share), add / (st.pot() + add + opp_add)
        call = eq >= need + DEEPJAM_MARGIN
        go = "call" if allin or "all-in" not in self._options else "all-in"
        d.probs = {go: 1.0} if call else {"fold": 1.0}
        d.diagnostics["deep_jam"] = {"share": share, "equity": eq, "price": need, "observed": list(self.opp_jams),
                                     "all_in": allin, "borrowed": borrow}
        d.notes.append(f"deep jam: {eq:.0%} vs top {share:.0%} for a {need:.0%} price: {'call' if call else 'fold'}")
        return d

    def _aggro_rate(self):
        """aggro_defend: the opponent's shrunk postflop bet/raise share, or None when off or nothing seen."""
        if not self.aggro_defend:
            return None
        k, n = self.opp_aggr
        if n < AGGRO_MIN_N:
            return None
        return (k + AGGRO_PRIOR * AGGRO_WEIGHT) / (n + AGGRO_WEIGHT)

    def _bet_more_scale(self):
        """bet_more: how much to scale bluffs by, from the opponent's shrunk fold share to our postflop bets (1: off)."""
        if not self.bet_more:
            return 1.0
        k, n = self.opp_fold
        if n < BETMORE_MIN_N:
            return 1.0
        f = (k + BETMORE_PRIOR * BETMORE_WEIGHT) / (n + BETMORE_WEIGHT)
        return min(self.betmore_max, f / BETMORE_BASE) if f >= self.betmore_on else 1.0

    def _wide_3bet_share(self, ratio):
        """The opponent's estimated 3-bet share vs our open: their observed rate shrunk to a prior (tight for normal
        sizes, wide for min-3-bets, which naive bots make with most hands)."""
        k, n = self.opp_3bet
        prior = WIDE3_MIN_PRIOR if ratio <= self.wide3_min_ratio else WIDE3_PRIOR
        return (k + prior * WIDE3_WEIGHT) / (n + WIDE3_WEIGHT)

    def _wide_3bet(self, d, hero, hole, st):
        acts = st.history[0]
        if hero != "btn" or [(a.player, a.kind) for a in acts] != [("btn", "raise"), ("bb", "raise")]:
            return d
        opp = "bb"
        if st.left(opp) <= EPS or acts[1].to >= JAM_FRACTION * st.stack - EPS or "fold" not in self._options:
            return d                                         # all-ins: _vs_shove and the jam node decide
        ratio = acts[1].to / max(acts[0].to, EPS)
        share = self._wide_3bet_share(ratio)
        if share < WIDE3_ON:
            return d
        eq = _equity_vs_top(hole, min(1.0, share))
        b = st.facing(hero)
        need = b / (st.pot() + b)
        four = "4-bet" if "4-bet" in self._options else "all-in"
        if four in self._options and self._options[four][1] >= JAM_FRACTION * st.stack - EPS:
            four = "all-in"
        d.diagnostics["wide_3bet"] = {"share": share, "equity": eq, "price": need, "observed": list(self.opp_3bet)}
        if eq >= (self.wide3_min_eq if ratio <= self.wide3_min_ratio else self.wide3_eq) and four in self._options:
            d.probs = {four: 1.0}
            verdict = four
        elif eq * self.wide3_real > need and "call" in self._options and d.probs.get("fold", 0.0) > 0:
            probs = dict(d.probs)                            # never fold more than the tree: only fold -> call
            probs["call"] = probs.get("call", 0.0) + probs.pop("fold")
            d.probs = probs
            verdict = "call, not fold"
        else:
            return d
        d.notes.append(f"wide 3-bettor (top {share:.0%}): equity {eq:.0%} vs price {need:.0%}: {verdict}")
        return d

    def _light_3bet(self, d, hero, hole, st):
        acts = st.history[0]
        if hero != "bb" or [(a.player, a.kind) for a in acts] != [("btn", "raise")] or "3-bet" not in self._options:
            return d
        k, n = self.opp_f3
        f = (k + LIGHT3_PRIOR * LIGHT3_WEIGHT) / (n + LIGHT3_WEIGHT)
        if n < LIGHT3_MIN_N or f < self.light3_on or st.stack < LIGHT3_MIN_BB:
            return d
        s, t = acts[0].to, self._options["3-bet"][1]
        if t >= JAM_FRACTION * st.stack - EPS or t <= s + EPS:
            return d
        pot = s + 1.0                                            # their open + our big blind
        eq3 = _equity_vs_top(hole, max(0.05, 1.0 - f))           # vs the hands that continue
        ev3 = f * pot + (1 - f) * (LIGHT3_REAL * eq3 * 2 * t - (t - 1.0))
        evc = LIGHT3_REAL * _equity_vs_top(hole, LIGHT3_OPEN_SHARE) * 2 * s - (s - 1.0)
        moved = 0.0
        probs = dict(d.probs)
        if probs.get("fold", 0.0) > 0 and ev3 > 0:
            moved += probs.pop("fold")
        if probs.get("call", 0.0) > 0 and ev3 > max(evc, 0.0) + LIGHT3_MARGIN:
            moved += probs.pop("call")
        d.diagnostics["light_3bet"] = {"fold_share": f, "ev_3bet": ev3, "ev_call": evc, "observed": list(self.opp_f3)}
        if moved <= 0:
            return d
        probs["3-bet"] = probs.get("3-bet", 0.0) + moved
        d.probs = probs
        d.notes.append(f"folds to 3-bets {f:.0%}: 3-bet EV {ev3:+.2f}bb vs call {evc:+.2f}bb: moved {moved:.0%} to 3-bet")
        return d

    def _river_bet_frac(self, st, hero):
        """The opponent's river bet we face, as a share of the pot at the start of the river (None if not a bet)."""
        acts = st.history[3]
        last = acts[-1] if acts else None
        if last is None or last.player == hero or last.kind != "bet":
            return None
        pot = st.street_start[3][0]
        return last.to / pot if pot > 0 else None

    def _size_scale(self, frac):
        """Their weak-hand share after river bets of this size over their overall share, shrunk (None: no read)."""
        if frac is None:
            return None
        (ks, ns), (kb, nb) = self.opp_sizes
        if ns + nb < SIZE_MIN_N:
            return None
        p_all = (ks + kb + SIZE_PRIOR * SIZE_WEIGHT) / (ns + nb + SIZE_WEIGHT)
        k, n = (ks, ns) if frac < SIZE_SMALL else (kb, nb)
        p = (k + p_all * SIZE_WEIGHT) / (n + SIZE_WEIGHT)
        return float(np.clip(p / max(p_all, 1e-6), *SIZE_CLIP))

    def _size_value_fn(self):
        """potodds' size_value hook: scales the bluff share of river bets only."""
        def fn(frac, street=3):
            return (self._size_scale(frac) or 1.0) if street == 3 else 1.0
        fn.by_street = True
        return fn

    def _river_air(self, d, hero, hole, board, st):
        """River, facing a bet or raise, holding only high card: fold instead of calling (see river_air)."""
        if st.street != 3 or st.facing(hero) <= EPS or "fold" not in self._options or not d.probs.get("call"):
            return d
        mine, base = eval7.evaluate(hole + board) >> 24, eval7.evaluate(board) >> 24
        if mine > 1 or mine > base:                          # a pair of our own or better
            return d
        raised = any(a.player == hero and a.kind in ("bet", "raise") for a in st.history[3])
        if not raised and (self.river_air_mode < 2 or max(c.rank for c in hole) >= RIVER_AIR_HIGH):
            return d
        call = d.probs.pop("call")
        d.probs["fold"] = d.probs.get("fold", 0.0) + call
        d.notes.append(f"river air: high card {'raised' if raised else 'vs bet'}, call {call:.0%} -> fold")
        return d

    def _giveup(self, d, hero, hole, board, st):
        """Opt-in (see __init__): bet when the flop bettor gives up on the turn or checks the turn through."""
        if st.street < 2 or st.facing(hero) > EPS or not d.probs.get("check"):
            return d
        other = "bb" if hero == "btn" else "btn"
        fl = st.history[1]
        agg = [a for a in fl if a.kind in ("bet", "raise")]
        if len(agg) != 1 or agg[0].player != other or not any(a.player == hero and a.kind == "call" for a in fl):
            return d
        cur = st.history[st.street]
        if st.street == 2:
            share = self.giveup_val
            if not (cur and cur[-1].player == other and cur[-1].kind == "check"):
                return d
            h, b = list(hole), list(board)
            if not (eval7.evaluate(h + b) >> 24 > eval7.evaluate(b) >> 24):
                return d
            frac = 0.6
        else:
            share = self.giveup_bluff
            tu = st.history[2]
            if not tu or any(a.kind != "check" for a in tu) or any(a.player == other and a.kind != "check" for a in cur):
                return d
            h, b = list(hole), list(board)
            made = eval7.evaluate(h + b) >> 24 > eval7.evaluate(b) >> 24
            tier = risk_tier(h, b)
            if made and tier is not None and tier < 1:
                return d                                       # middle / bottom pair: keep the showdown value
            frac = 0.7
        if share <= 0:
            return d
        opts, P = self._options, st.pot()
        bets = [k for k, v in opts.items() if v[0] == "bet" and v[1] > st.inp[hero] + EPS]
        if not bets:
            return d
        k = min(bets, key=lambda k: abs((opts[k][1] - st.inp[hero]) / max(P, EPS) - frac))
        m = d.probs["check"] * share
        p = dict(d.probs)
        p["check"] -= m
        p[k] = p.get(k, 0.0) + m
        d.probs = _normalise(p)
        d.notes.append(f"giveup ({'turn' if st.street == 2 else 'river'}): {m:.0%} check -> {k}")
        return d

    def _risk_guard(self, d, hero, hole, board, st):
        """Opt-in (see __init__): don't stack off with one pair or less unless the read says they over-bluff."""
        h, b = list(hole), list(board)
        tier = risk_tier(h, b)
        if tier is None or tier > self.risk_lvl or self._defend(st.street) >= self.risk_trust:
            return d
        if st.street < 3 and _big_draw(h, b):
            return d
        opts, p = self._options, dict(d.probs)
        put = st.stack - st.left(hero) - st.inp[hero]            # chips in before this street
        line = self.risk_commit * st.stack
        heavy = lambda k: k in opts and opts[k][0] in ("bet", "raise", "call") and put + opts[k][1] >= line - EPS
        facing = st.facing(hero) > EPS
        down = "call" if facing else "check"
        moved_up = 0.0
        for k in [k for k in p if k != "call" and heavy(k) and p[k] > 0]:
            m = p[k] * self.risk_guard
            p[k] -= m
            moved_up += m
            p[down] = p.get(down, 0.0) + m
        if down not in opts:
            opts[down] = ("call", min(st.inp["bb" if hero == "btn" else "btn"], st.inp[hero] + st.left(hero))) \
                if facing else ("check", 0)
        moved_call = 0.0
        if facing and heavy("call") and "fold" in opts and p.get("call", 0) > 0:
            moved_call = p["call"] * self.risk_guard
            p["call"] -= moved_call
            p["fold"] = p.get("fold", 0.0) + moved_call
        if moved_up + moved_call <= 1e-6:
            return d
        d.probs = _normalise(p)
        d.notes.append(f"risk_guard (tier {tier}): {moved_up:.0%} bet/raise -> {down}, {moved_call:.0%} call -> fold")
        return d

    def _small_raise(self, d, hero, hole, st):
        """Experiment 46: the tree reads any preflop raise as its own (big) size; a min-raise priced at
        SMALL_RAISE_PRICE or less is only folded when the hand's equity against a strong range (top
        SMALL_RAISE_RANGE), discounted for realisation, can't beat the price. Min-raising bots exploited the folds."""
        b = st.facing(hero)
        if b <= EPS or d.probs.get("fold", 0.0) <= 0 or "call" not in self._options:
            return d
        # Experiment 48: only against an open or a 3-bet. A 4-bet or 5-bet range is far stronger than any top-25%
        # read, and a cheap-looking call there commits the stack at a tiny SPR: live, it called 1.7x 4-bets with 33 and
        # T9o and a 5-bet with TT (-151bb in 3 hands); the tree's own 4-bet / 5-bet answers decide those.
        if sum(a.kind == "raise" for a in st.history[0]) > SMALL_RAISE_MAX_RAISES:
            return d
        need = b / (st.pot() + b)
        if need > SMALL_RAISE_PRICE:
            return d
        raw_eq = _equity_vs_top(hole, SMALL_RAISE_RANGE)
        eq = raw_eq * SMALL_RAISE_REAL
        d.diagnostics["small_raise"] = {"equity": raw_eq, "price": need,
                                        "range_top_share": SMALL_RAISE_RANGE,
                                        "realization": SMALL_RAISE_REAL, "realized_equity": eq}
        if eq <= need:
            return d
        probs = dict(d.probs)
        probs["call"] = probs.get("call", 0.0) + probs.pop("fold")
        d.probs = probs
        d.notes.append(f"small raise: price {need:.0%} vs equity {eq:.0%} (top {SMALL_RAISE_RANGE:.0%}, realised): call")
        return d

    def _trap(self, d, hero, hole, board, st):
        """Experiment 45: slow-play strong hands as often as the solver does on this texture (TRAP), more against
        aggressive opponents and less against passive ones (their bet rate when checked to, and the aggression read).
        The flop BTN never checks back strong hands, the river is never trapped, and with the nuts the bot only
        traps out of position on the flop or turn against a very aggressive opponent (and then raises their bet:
        _monster)."""
        if st.street == 3 or self._short(st, hero):
            return d
        k = strong_class(list(hole), list(board))
        if k is None:
            return d
        flat, bb_check, btn_check = TRAP.get((trap_texture(board), k), TRAP_CLASS.get(k, (None, None, None)))
        facing = st.facing(hero) > EPS
        if facing:
            rate = flat if st.street == 1 else None          # the solver tree had no turn raises
        else:
            rate = None if st.street == 1 else bb_check if hero == "bb" else btn_check
        if rate is None:
            return d
        mult = float(np.clip(self._defend(st.street) * self._checked_to_bet(st.street) / TRAP_BET_PRIOR, 0.0, 2.0))
        nuts = any(n.startswith("the nuts") for n in d.notes)
        if nuts:
            if facing or hero != "bb" or self._defend(st.street) < TRAP_NUTS_AGGRESSION:
                return d
        passive = "call" if facing else "check"
        aggressive = [x for x in self._options if self._options[x][0] in ("bet", "raise")]
        if passive not in self._options or not aggressive:
            return d
        target = min(0.9, rate * mult)
        agg = sum(d.probs.get(x, 0.0) for x in aggressive)
        if agg + d.probs.get(passive, 0.0) <= EPS:
            return d
        share = agg + d.probs.get(passive, 0.0)                # the fold share (facing a bet) stays as it is
        new_agg = share * (1 - target)
        if nuts or agg <= EPS:
            probs = {x: p for x, p in d.probs.items() if x not in aggressive}
            best = max(aggressive, key=lambda x: self._options[x][1]) if agg <= EPS else None
            for x in aggressive:
                if d.probs.get(x, 0.0) > 0 or x == best:
                    probs[x] = new_agg * (d.probs.get(x, 0.0) / agg if agg > EPS else 1.0)
        else:
            probs = {x: (p * new_agg / agg if x in aggressive else p) for x, p in d.probs.items()}
        probs[passive] = share * target
        d.probs = _normalise(probs)
        d.notes.append(f"trap: {k} on a {trap_texture(board)} board: {passive} {target:.0%} (solver {rate:.0%} x{mult:.2f})")
        return d

    def _checked_to_bet(self, street):
        """The opponent's bet rate when checked to on this street, shrunk to the prior (bot/opponent.py profile)."""
        from bot.reads import approved_nodes
        x = approved_nodes(self.opp_profile).get(f"{['', 'flop', 'turn', 'river'][street]}_bet_when_checked_to", {})
        n = x.get("n", 0)
        return (n * x.get("bet", 0.0) + 10 * TRAP_BET_PRIOR) / (n + 10)

    def _bluffs(self):
        """The opponent's learned bluff model, or the self-play prior before there is one."""
        if self.bluff_model is None:
            from bot import bluffmodel
            self.bluff_model = bluffmodel.prior() or False
        return self.bluff_model or None

    def _short(self, st, hero):
        """Stacks too short for small-ball postflop play: at most SHORT_SPR pots behind, or SHORT_BB big blinds."""
        P, behind = st.street_start[st.street]
        return behind <= self.short_bb or behind <= self.short_spr * P

    def _short_stack(self, d, hero, hole, board, st):
        """Low SPR: experiment 49 decides by range-vs-range EV (bot/lowspr.py) at the effective stack depth;
        low_spr="legacy" keeps experiment 40's rule (jam with SHORT_JAM equity, else check; call by price)."""
        rng = potodds.opponent_range(self._range_pre(), st, hero, board, hole, self.opp_profile, self._defend(st.street),
                                     self.size_value, self._bluffs(), self.strict)
        if self.low_spr == "ev":
            return self._low_spr_ev(d, hero, hole, board, st, rng)
        if self.short_value_skew > 0 and st.facing(hero) > EPS and len(board) >= 3:
            rng = _skew_to_value(rng, board, self.short_value_skew)
        eq = potodds.equity(list(hole), list(board), rng)
        b = st.facing(hero)
        all_in = st.inp[hero] + st.left(hero)
        other = "bb" if hero == "btn" else "btn"
        can_raise = st.left(other) > EPS and st.left(hero) > b + EPS
        opts = {"fold": ("fold", 0), "check": ("check", 0), "call": ("call", min(st.inp[other], all_in)),
                "all-in": ("raise" if b > EPS else "bet", all_in)}
        if b > EPS:
            need = b / (st.pot() + b)
            ok = eq >= need + self.short_call_margin
            probs = ({"all-in": 1.0} if can_raise and eq >= SHORT_JAM else {"call": 1.0}) if ok else {"fold": 1.0}
            why = f"equity {eq:.0%} vs price {need:.0%}" + (f" + {self.short_call_margin:.0%}" if self.short_call_margin else "")
        else:
            probs = {"all-in": 1.0} if eq >= SHORT_JAM else {"check": 1.0}
            why = f"equity {eq:.0%} vs jam threshold {SHORT_JAM:.0%}"
        self._options = opts
        out = Decision("", 0, probs, d.node + " (short stack)", "short",
                       notes=d.notes + [f"short stack ({st.left(hero):.1f}bb behind): {why}"])
        out.diagnostics["short_stack"] = {"equity": eq, "price": b / (st.pot() + b) if b > EPS else 0.0,
                                           "jam_threshold": SHORT_JAM, "range_combos": len(rng)}
        return out

    # Profile node (bot/opponent.py) -> preflop tree node, for the solved shove frequency at a depth.
    _TREE_NODE = {"btn_first_in": "btn_root", "bb_vs_limp": "bb_vs_limp", "bb_vs_open": "bb_vs_raise",
                  "btn_vs_iso": "btn_vs_iso", "btn_vs_3bet": "btn_vs_3bet_small", "bb_vs_4bet": "bb_vs_4bet_small"}

    def _tree_shove_rate(self, node, stack):
        """Experiment 49: the reference shove frequency for an opponent read is the solved tree's at this effective
        stack (a 10bb button shoves ~29% at equilibrium, a 100bb one ~3%), so only a real deviation from
        short-stack equilibrium counts as a read. Falls back to SHOVE_PRIOR without a matching node."""
        name = self._TREE_NODE.get(node)
        if not name or not self.pre:
            return SHOVE_PRIOR[0]
        from preflop.cards import n_combos
        pol = BlendedNodes(self._range_pre(), stack).action(name, "all-in")
        if pol is None:
            return SHOVE_PRIOR[0]
        w = np.array([n_combos(h) for h in HANDS], float)
        return float(np.clip((np.asarray(pol, float) * w).sum() / w.sum(), 0.001, 0.999))

    def _range_pre(self):
        """Preflop policies the range estimator reads: with depth_ranges off, only the 100bb tree (as before)."""
        if self.depth_ranges:
            return self.pre
        if not hasattr(self, "_pre_100"):
            self._pre_100 = {k: v for k, v in self.pre.items() if k != "by_depth"}
        return self._pre_100

    def _low_spr_ev(self, d, hero, hole, board, st, rng):
        from bot import lowspr
        other = "bb" if hero == "btn" else "btn"
        # The range they can put us on: the same estimator from their side, our cards unknown, default read of us.
        mine = potodds.opponent_range(self._range_pre(), st, other, board, [], None, 1.0)
        b = st.facing(hero)
        all_in = st.inp[hero] + st.left(hero)
        can_raise = st.left(other) > EPS and st.left(hero) > b + EPS
        probs, info = lowspr.decide(list(hole), list(board), st.pot(), b, st.left(hero), st.left(other), rng, mine,
                                    can_raise, seed=int(self.rng.integers(1 << 30)))
        opts = {"fold": ("fold", 0), "check": ("check", 0), "call": ("call", min(st.inp[other], all_in)),
                "all-in": ("raise" if b > EPS else "bet", all_in)}
        for k in probs:
            if k.startswith("bet "):
                opts[k] = ("bet", st.inp[hero] + float(k.split()[1]) * st.pot())
        self._options = opts
        best = max(info["ev"], key=info["ev"].get)
        out = Decision("", 0, probs, d.node + " (low SPR)", "short",
                       notes=d.notes + [f"low SPR ({st.left(hero):.1f}bb behind, pot {st.pot():.1f}): EV "
                                        + ", ".join(f"{k} {v:+.2f}" for k, v in info["ev"].items()) + f" -> {best}"])
        out.diagnostics["short_stack"] = {**info, "price": b / (st.pot() + b) if b > EPS else 0.0,
                                           "range_combos": len(rng)}
        return out

    def set_adaptation(self, nodes, lam, exploit):
        """Experiment 37 (bot/adapt.py): best-response preflop nodes blended in with weight lam, and the
        postflop bluff / defend scales against the current opponent."""
        self.adapted, self.lam = dict(nodes), float(lam)
        self.exploit = {"bluff": float(exploit.get("bluff", 1.0)), "defend": float(exploit.get("defend", 1.0))}
        if "defend_street" in exploit:
            self.exploit["defend_street"] = {k: float(v) for k, v in exploit["defend_street"].items()}

    def _passive(self):
        """passive_read: True when the opponent's shrunk postflop bet/raise share is at most passive_on."""
        if self.passive_on <= 0:
            return False
        k, n = self.opp_aggr
        if n < PASSIVE_MIN_N:
            return False
        return (k + AGGRO_PRIOR * AGGRO_WEIGHT) / (n + AGGRO_WEIGHT) <= self.passive_on

    def _defend(self, street):
        """The defend scale on this street (1 flop .. 3 river): per street when the read has it (experiment 50),
        else the pooled scale. passive_read scales the turn and river down against a passive opponent."""
        by_street = self.exploit.get("defend_street")
        if by_street is None or street < 1:
            d = self.exploit["defend"]
        else:
            d = by_street.get(("flop", "turn", "river")[street - 1], 1.0)
        if street >= 2 and self._passive():
            d *= self.passive_def
        return d

    def _exploit(self, probs, kind, bkt, notes, faced=0.0, street=0):
        """Scale bluffs by how often the opponent folds, and calling down by how often they bet (on this street)."""
        b, d = self.exploit["bluff"], self._defend(street)
        if street >= 1 and self._passive():
            b *= self.passive_bluff
        mm = getattr(self, "minmax", None)
        if mm and kind in ("btn_vs_check", "bb_first") and 1 <= street <= 3:
            i = street - 1
            if bkt <= self.value_bkt and mm.get("value", (0, 0, 0))[i] > 0 or bkt >= (8 if i == 2 else 9) and (
                    mm.get("bluff", (0, 0, 0))[i] > 0 or abs(mm.get("scale", (1, 1, 1))[i] - 1) > 0.02):
                return self._minmax(probs, kind, bkt, notes, i, mm)
        if getattr(self, "value_up", 0) > 0 and kind in ("btn_vs_check", "bb_first") and bkt <= self.value_bkt:
            bets = sorted((float(k.split()[1]), k) for k in probs if k.startswith(("bet", "lead")))
            cap = getattr(self, "value_max", 0)
            if cap > 0 and any(f <= cap + 1e-9 for f, _ in bets):
                bets = [x for x in bets if x[0] <= cap + 1e-9]
            if bets:
                top = bets[-1][1]
                low = [k for k in probs if k != top and (k == "check" or k.startswith(("bet", "lead")))]
                moved = self.value_up * sum(probs[k] for k in low)
                if moved > 0.005:
                    probs = {k: (v * (1 - self.value_up) if k in low else v) for k, v in probs.items()}
                    probs[top] += moved
                    notes.append(f"value_up: {moved:.0%} to {top}")
        if getattr(self, "bluff_big", 0) > 0 and street == 3 and kind in ("btn_vs_check", "bb_first") and bkt >= 8:
            bets = sorted((float(k.split()[1]), k) for k in probs if k.startswith(("bet", "lead")))
            if bets and bets[-1][0] >= BLUFF_BIG_MIN:
                top = bets[-1][1]
                low = [k for k in probs if k != top and (k == "check" or k.startswith(("bet", "lead")))]
                moved = self.bluff_big * sum(probs[k] for k in low)
                if moved > 0.005:
                    probs = {k: (v * (1 - self.bluff_big) if k in low else v) for k, v in probs.items()}
                    probs[top] += moved
                    notes.append(f"bluff_big: {moved:.0%} to {top}")
        more = self._bet_more_scale()
        if more > 1 and kind in ("btn_vs_check", "bb_first") and bkt >= self.betmore_bkt:
            b *= more
        lo = min(9, self.betmore_bkt) if more > 1 else 9
        if kind in ("btn_vs_check", "bb_first") and bkt >= lo and abs(b - 1) > 0.02:
            bets = [k for k in probs if k.startswith(("bet", "lead"))]
            tot = sum(probs[k] for k in bets)
            if 0 < tot < 1:
                new = min(0.95, tot * b)
                probs = {k: (v * new / tot if k in bets else v * (1 - new) / (1 - tot)) for k, v in probs.items()}
                notes.append(f"opponent folds x{b:.2f}: bluff {tot:.0%} -> {new:.0%}")
        elif kind in ("bb_vs_bet", "btn_vs_lead", "btn_vs_xr", "bb_vs_raise") and abs(d - 1) > 0.02:
            made = bkt <= 7 or bkt in (8, 9) or (bkt == 10 and faced <= 0.6)
            f, c = probs.get("fold", 0), probs.get("call", 0)
            if d > 1 and made and f > 0:                           # aggressive: fold less
                moved = f * (1 - 1 / d)
                probs = dict(probs, fold=f - moved, call=c + moved)
                notes.append(f"opponent bets x{d:.2f}: {moved:.0%} fold -> call")
            elif d < 1 and bkt >= 5 and c > 0:                     # passive: fold marginal hands more
                moved = c * (1 - d)
                probs = dict(probs, fold=f + moved, call=c - moved)
                notes.append(f"opponent bets x{d:.2f}: {moved:.0%} call -> fold")
        return probs

    def _minmax(self, probs, kind, bkt, notes, s, mm):
        """minmax: value hands bet the largest size the opponent still calls, bluffs the smallest size it folds to."""
        prefix = "lead" if kind == "bb_first" else "bet"
        sized = [k for k in probs if k.startswith(("bet", "lead"))]
        value, bluff, scale = mm.get("value", (0, 0, 0))[s], mm.get("bluff", (0, 0, 0))[s], mm.get("scale", (1, 1, 1))[s]
        if bkt <= self.value_bkt and value > 0:
            label = f"{prefix} {value:.2g}"
            share = self.value_up if getattr(self, "value_up", 0) > 0 else 1.0
            moved = share * sum(probs[k] for k in sized + ["check"] if k in probs and k != label)
            probs = {k: (v * (1 - share) if k == "check" or k in sized and k != label else v) for k, v in probs.items()}
            probs[label] = probs.get(label, 0.0) + moved
            notes.append(f"minmax value: {moved:.0%} to {label}")
        elif bkt >= (8 if s == 2 else 9) and (bluff > 0 or abs(scale - 1) > 0.02):
            tot = sum(probs[k] for k in sized)
            new = min(max(0.95, tot), tot * scale) if 0 < tot < 1 else tot
            if bluff > 0:
                label = f"{prefix} {bluff:.2g}"
                probs = {k: v for k, v in probs.items() if k not in sized}
                probs[label] = new
                probs["check"] = max(0.0, 1 - new - sum(v for k, v in probs.items() if k not in ("check", label)))
            elif 0 < tot < 1:
                probs = {k: (v * new / tot if k in sized else v * (1 - new) / (1 - tot)) for k, v in probs.items()}
            notes.append(f"minmax bluff: {tot:.0%} -> {new:.0%}" + (f" at {bluff:.2g}" if bluff > 0 else ""))
        return probs

    def _oop_correction(self, probs, s, kind, bkt, st, notes, faced=0.0):
        """Experiment 35's BB corrections to the model (see DEFEND_KEEP / RIVER_LEAD)."""
        # A pair or better; on the turn also a draw; against small bets (<= 0.6 pot) also overcards.
        made = bkt <= 7 or (s == 1 and bkt <= 9) or (bkt == 10 and faced <= 0.6)
        if kind == "bb_vs_bet" and s in DEFEND_KEEP and made and probs.get("fold", 0) > 0:
            moved = probs["fold"] * (1 - self.defend_keep[s])
            probs = dict(probs, fold=probs["fold"] - moved, call=probs.get("call", 0) + moved)
            notes.append(f"defense correction: {moved:.0%} fold -> call")
        elif kind == "bb_first" and s == 2 and bkt <= 6 and self.river_lead > 0 \
                and [a.kind for a in st.history[2]] == ["check", "check"]:
            leads = [k for k in probs if k.startswith("lead")]
            moved = probs.get("check", 0) * self.river_lead
            if leads and moved > 0:
                tot = sum(probs[k] for k in leads)
                probs = dict(probs, check=probs["check"] - moved)
                for k in leads:
                    probs[k] += moved * (probs[k] / tot if tot > 0 else 1 / len(leads))
                notes.append(f"river lead correction: {moved:.0%} check -> lead")
        return probs

    def _rule(self, hero, bkt, st, acts):
        """Facing a re-raise: jam the nuts, call strong made hands, fold the rest."""
        b = st.inp["bb" if hero == "btn" else "btn"]
        all_in = st.inp[hero] + st.left(hero)
        opts = {"fold": ("fold", 0), "call": ("call", min(b, all_in))}
        if bkt == 0 and all_in > b + EPS:
            opts["raise all-in"] = ("raise", all_in)
            probs = {"raise all-in": 1.0}
        elif bkt in (0, 1, 2):
            probs = {"call": 1.0}
        else:
            probs = {"fold": 1.0}
        self._options = opts
        return Decision("", 0, probs, f"{fg.STREETS[st.street - 1]} re-raise", "rule",
                        notes=[f"group {fg.BUCKETS[bkt]}"])

    # -- experiment 28's solved flops ------------------------------------------------------------

    def _flop(self, t):
        if t not in self._flops:
            meta = self.index.get(str(t))
            if meta is None:
                self._flops[t] = None
            else:
                d = json.load(open(self.flops_dir / meta["file"]))
                nodes = {}
                for name, rows in d["nodes"].items():
                    by = {}
                    for r in rows:
                        key = (frozenset((r["combo"][:2], r["combo"][2:])), r.get("facing"))
                        by[key] = {a: v for a, v in r.items() if a not in ("combo", "facing")}
                    nodes[name] = by
                self._flops[t] = (meta["flop"], nodes)
        return self._flops[t]

    def _solver_flop(self, hole, flop, kind, labels, cell, bets):
        t = flop_texture(flop)
        got = self._flop(t)
        if got is None:
            self._solver_flags.add("missing_class")
            return None, "no solved flop for this class"
        rep_str, nodes = got
        rep = parse_cards(rep_str)
        if kind not in nodes:
            self._solver_flags.add("missing_node")
            return None, "node not in the solved flop"
        facing = None
        if kind == "bb_vs_bet":
            # The solve's own label for this size: the nearest bet amount among those it faced.
            want = bets[cell[3]] * 2 * self.solved_open
            labels_faced = {k[1] for k in nodes[kind] if k[1]}
            facing = min(labels_faced, key=lambda f: abs(float(f.split()[1].rstrip("b")) - want)) if labels_faced else None
        table = {k: v for k, v in nodes[kind].items() if k[1] == facing}
        bkt = cell[2]
        mapped = map_combo(hole, flop, rep)
        note = f"solved flop {rep_str}"
        row = None
        if mapped is not None and fg.fine_bucket(mapped, rep) == bkt:
            row = table.get((frozenset(card_str(c) for c in mapped), facing))
            if row is not None:
                note += f", as {''.join(card_str(c) for c in mapped)}"
        if row is None:                                     # average over the solver's combos in this group
            self._solver_flags.add("group_average")
            rows = [v for (combo, _), v in table.items()
                    if fg.fine_bucket(parse_cards("".join(sorted(combo))), rep) == bkt]
            if not rows:
                self._solver_flags.add("missing_group")
                return None, note + ": no combos in this hand group"
            row = {a: float(np.mean([r.get(a, 0.0) for r in rows])) for a in rows[0]}
            note += f", average of {len(rows)} combos ({fg.BUCKETS[bkt]})"
        return _solver_labels(kind, row, labels), note


def _solver_labels(kind, row, labels):
    """Solver action names ('bet 2bb', 'raise 7bb') -> the engine's labels, in the same order."""
    out = dict.fromkeys(labels, 0.0)
    if kind == "bb_vs_bet":
        for a, v in row.items():
            lab = "fold" if a == "fold" else "call" if a == "call" else labels[2]
            out[lab] += v
    else:                                                   # check / bet sizes in increasing order
        sized = sorted((a for a in row if a != "check"), key=lambda a: float(a.split()[1].rstrip("b")))
        out["check"] += row.get("check", 0.0)
        for a, lab in zip(sized, labels[1:]):
            out[lab] += row[a]
    return out


def _trace(diagnostics, stage, before, after):
    """Record only probability changes; do not alter normalization or random sampling."""
    if before != after:
        diagnostics.setdefault("adjustments", []).append(
            {"stage": stage, "before": dict(before), "after": dict(after)})


def _adjust(d, stage, fn, *args):
    before, diagnostics = dict(d.probs), d.diagnostics
    result = fn(d, *args)
    result.diagnostics = {**diagnostics, **result.diagnostics}
    _trace(result.diagnostics, stage, before, result.probs)
    return result


def _blend(parts):
    """Weighted average of several {label: prob} dicts with the same labels."""
    out = dict.fromkeys(parts[0][0], 0.0)
    for p, w in parts:
        for k, v in p.items():
            out[k] += w * v
    return out


def _opts_from_json(text):
    o = json.loads(text)
    o["sizes"] = tuple({k: tuple(v) for k, v in st.items()} for st in o["sizes"])
    for k in ("raise_pot", "raises", "raise_streets"):
        if k in o:
            o[k] = tuple(o[k])
    return o


def trap_texture(board):
    """Board texture for trapping (experiment 45): paired / monotone / wet (two-tone or straight-possible) / dry."""
    ranks = [c.rank for c in board]
    suits = [c.suit for c in board]
    if len(set(ranks)) < len(ranks):
        return "paired"
    if max(suits.count(x) for x in set(suits)) >= 3:
        return "monotone"
    r = sorted(set(ranks) | ({-1} if 12 in ranks else set()))        # the ace also plays low
    straighty = any(sum(a <= x <= a + 4 for x in r) >= 3 for a in r)
    two_tone = max(suits.count(x) for x in set(suits)) == 2 and len(board) == 3
    return "wet" if straighty or two_tone else "dry"


# Experiment 47 (Polk vs Negreanu): jam the river with polar hands when the stack is at most RIVER_JAM_SPR pots.
RIVER_JAM_SPR, RIVER_JAM_SHARE = 3.0, 0.5


SMALL_RAISE_PRICE = 0.2     # experiment 46: preflop raises priced at most this get the equity check
SMALL_RAISE_RANGE, SMALL_RAISE_REAL = 0.25, 0.75
# Experiment 48: value ranges against a 4-bet (3 raises) and a 5-bet+ (4+), realisation in those pots, the raw equity a
# jam needs, and the strictness at which the check has full weight (the population start is 0.37).
REWAR_RANGE = {3: 0.06, 4: 0.035}
REWAR_REAL, REWAR_JAM_EQ, REWAR_FULL_STRICT = 0.55, 0.48, 0.3
REWAR_PRIOR_CAP = 0.75      # weight of the check on the population read alone (no hands of this opponent yet)
DEEPJAM_MIN_BB = 30.0          # deep_jam: only deeper than this (the 25bb trees handle shallower jams)
DEEPJAM_PRIOR, DEEPJAM_WEIGHT = 0.08, 10.0   # their jam range starts as the top 8%; prior weight in actions
DEEPJAM_RANGE_SCALE = 3.0      # jam share per deep preflop action -> range share in a facing-jam spot
DEEPJAM_MARGIN = 0.02
LIGHT3_PRIOR, LIGHT3_WEIGHT = 0.5, 6.0    # light_3bet: prior fold-to-3-bet share and its strength (in 3-bets)
BLUFF_BIG_MIN = 1.2           # bluff_big: only into a bet of at least this many pots (an overbet)
STEAL_MIN_BB = 15.0            # steal: only with at least this many big blinds (shorter stacks use the push/fold trees)
LIGHT3_ON = 0.75                # act once the shrunk fold share is at least this (fresh A/B: 0.75 kept the folder gain, 0.7 leaked elsewhere)
LIGHT3_MIN_N = 6                # at least this many of our 3-bets seen before acting
LIGHT3_MIN_BB = 15.0            # shallower, a 3-bet is close to a jam: the trees and push/fold decide
LIGHT3_REAL = 0.8               # equity realised when called (out of position)
LIGHT3_OPEN_SHARE = 0.8         # the opening range a call is priced against
LIGHT3_MARGIN = 0.1             # call -> 3-bet only when it is worth this many bb more
RIVER_AIR_MODE = 1              # river_air: 1 = fold high card when our river bet is raised; 2 = also vs any river bet
RIVER_AIR_HIGH = 11             # mode 2 keeps calling with a king or ace (eval7 rank of a king)
SIZE_PRIOR, SIZE_WEIGHT = 0.35, 3.0   # size_tell: prior weak-hand share of river bets, its strength (in bets)
SIZE_SMALL = 0.5                # river bets below this share of the pot are "small"
SIZE_MIN_N = 4                  # showdowns after their river bets before the read is used
SIZE_CLIP = (0.33, 3.0)         # bounds on the bluff-share scale
SIZE_ACT = 0.25                 # act only when the scale for this bet size is at least this far from 1
SIZE_CAP = 20                   # per size bucket: a sliding read, recent showdowns count
DEEPJAM_BORROW_FRAC = 0.75     # a node borrowed from a tree this much shallower than the stack counts as a jam node
AGGRO_PRIOR, AGGRO_WEIGHT, AGGRO_MIN_N = 0.35, 20.0, 10   # aggro_defend: prior bet share, its weight, min actions
PASSIVE_MIN_N = 30              # passive_read: postflop actions seen before it can act
BETMORE_PRIOR, BETMORE_WEIGHT, BETMORE_MIN_N = 0.45, 10.0, 8   # bet_more: prior fold share, its weight, min spots
BETMORE_ON = 0.55               # bet_more: act from this shrunk fold share to our postflop bets
BETMORE_BASE = 0.45             # the fold share the trained bluff frequencies are roughly balanced for
BETMORE_MAX = 1.8               # bluff share at most x this
BETMORE_MIN_BKT = 9             # hand groups scaled: 9 weak draw, 10 overcards, 11 air (8 adds strong draws)
AGGRO_ON = 0.6                 # aggro_defend: pot-odds calls at any depth from this shrunk bet share
WIDE3_PRIOR, WIDE3_MIN_PRIOR = 0.15, 0.45   # wide_3bet: prior 3-bet share for normal / min-3-bet sizes
WIDE3_MIN_RATIO = 2.0       # a 3-bet to at most this x the open reads as a small 3-bet (PluriBot: 2.25 -> 4; 2.0 beat 1.6 in the sim)
WIDE3_WEIGHT = 8.0          # prior strength, in opens
WIDE3_ON = 0.25             # act once the estimated share is at least this
WIDE3_4BET_EQ = 0.45        # 4-bet with at least this all-in equity vs their 3-bet range (sim sweep: 0.55/0.50/0.45)
WIDE3_MIN_4BET_EQ = 0.35    # facing a min-3-bet (sim sweep: 0.45/0.40/0.35; calling them lost most postflop)
WIDE3_REAL = 0.8            # call when realised equity (x this) beats the price
_EQ_RANDOM = None


def _equity_vs_random():
    """Each hand class's equity vs a random hand (output/match/equity_vs_random.json; empty if missing)."""
    global _EQ_RANDOM
    if _EQ_RANDOM is None:
        try:
            _EQ_RANDOM = json.loads((ROOT / "output" / "match" / "equity_vs_random.json").read_text())
        except Exception:
            _EQ_RANDOM = {}
    return _EQ_RANDOM

SMALL_RAISE_MAX_RAISES = 2  # experiment 48: the check applies facing an open / iso or a 3-bet, never a 4-bet+
SHOVE_MIN_SEEN = 3          # experiment 46: preflop shoves seen at a spot before the read replaces the tree
SHOVE_PRIOR = (0.03, 5)     # prior shove share and its weight (deals)
SHOVE_MARGIN = 0.01         # equity needed above the price to call


def _shove_node(pre, opp):
    """The opponent's profile node for their latest preflop action, and the node + kinds that got their hand
    there (None: every hand)."""
    acts = [(a.player, a.kind) for a in pre]
    i = max(k for k, (p, _) in enumerate(acts) if p == opp)
    prev = [(p, "call" if k == "call" else "raise") for p, k in acts[:i]]
    if opp == "btn" and not prev:
        return "btn_first_in", None
    if opp == "bb" and prev == [("btn", "call")]:
        return "bb_vs_limp", None
    if opp == "bb" and prev == [("btn", "raise")]:
        return "bb_vs_open", None
    if opp == "btn" and prev == [("btn", "call"), ("bb", "raise")]:
        return "btn_vs_iso", ("btn_first_in", ("limp",))
    if opp == "btn" and prev == [("btn", "raise"), ("bb", "raise")]:
        return "btn_vs_3bet", ("btn_first_in", ("raise",))
    if opp == "bb" and prev == [("btn", "raise"), ("bb", "raise"), ("btn", "raise")]:
        return "bb_vs_4bet", ("bb_vs_open", ("raise",))
    return None, None


_EQ = None


def _equity_vs_top(hole, share):
    """Preflop all-in equity of this hand against the top `share` of hands (by equity vs random, by combos)."""
    global _EQ
    if _EQ is None:
        d = np.load(Path(__file__).resolve().parents[1] / "data" / "equity_matrix.npz")
        idx = [INDEX[h] for h in d["hands"]]
        E, W = np.zeros((169, 169)), np.zeros((169, 169))
        E[np.ix_(idx, idx)], W[np.ix_(idx, idx)] = d["E"], d["W"]
        vr = (E * W).sum(1) / W.sum(1)
        order = np.argsort(-vr)
        combos = np.array([6 if h[0] == h[1] else 4 if h.endswith("s") else 12 for h in HANDS], float)
        _EQ = (E, W, order, combos)
    E, W, order, combos = _EQ
    cum = np.cumsum(combos[order]) / combos.sum()
    w = np.zeros(169)
    k = int(np.searchsorted(cum, share))
    w[order[:k + 1]] = 1.0
    i = INDEX[hand_class(hole)]
    ww = W[i] * w
    return float((E[i] * ww).sum() / max(ww.sum(), 1e-9))


def strong_class(hole, board):
    """Strong made-hand class for trapping (experiment 45): two pair (both hole cards), set, trips, straight, flush,
    full house+ -- None for anything weaker or when the board plays."""
    t = eval7.evaluate(hole + board) >> 24
    if t <= 1 or eval7.evaluate(board) >> 24 >= t:
        return None
    ranks = [c.rank for c in board]
    if t == 2:
        return "two pair" if len(set(ranks)) == len(ranks) and all(c.rank in ranks for c in hole) else None
    if t == 3:
        return "set" if hole[0].rank == hole[1].rank else "trips"
    return {4: "straight", 5: "flush"}.get(t, "full house+")


def risk_tier(hole, board):
    """risk_guard tier: 0 middle pair or worse (and high card), 1 top pair with a kicker under ten or a pocket pair
    between the top two board cards, 2 top pair ten+ kicker or an overpair; None for two pair of our own or better."""
    t, bt = eval7.evaluate(hole + board) >> 24, eval7.evaluate(board) >> 24
    if t <= bt:
        return 0
    if t >= 3:
        return None
    ranks = sorted({c.rank for c in board}, reverse=True)
    hr = [c.rank for c in hole]
    if t == 2 and bt == 0:
        if hr[0] != hr[1] and all(r in ranks for r in hr):
            return None                                       # two pair with both hole cards
    if hr[0] == hr[1]:
        if hr[0] > ranks[0]:
            return 2
        return 1 if len(ranks) > 1 and hr[0] > ranks[1] else 0
    paired = [r for r in hr if r in ranks]
    if not paired:
        return 0
    p = max(paired)
    if p == ranks[0]:
        kick = [r for r in hr if r != p]
        return 2 if not kick or kick[0] >= 8 else 1          # rank 8 = ten
    return 0


def _big_draw(hole, board):
    """A flush draw or an open-ended straight draw using a hole card (flop and turn)."""
    if len(board) >= 5:
        return False
    cards = hole + board
    for suit in range(4):
        if sum(c.suit == suit for c in cards) == 4 and any(c.suit == suit for c in hole):
            return True
    have = {c.rank + 1 for c in cards} | ({0} if any(c.rank == 12 for c in cards) else set())
    mine = {c.rank + 1 for c in hole} | ({0} if any(c.rank == 12 for c in hole) else set())
    for lo in range(1, 10):                                   # ranks lo..lo+3, open at lo-1 and lo+4
        win = set(range(lo, lo + 4))
        if win <= have and win & mine and lo + 4 <= 13:
            return True
    return False


def weak_showdown(hole, board):
    """A shown hand that a value bet would not be made with: high card, a pair below the top board card, or only the
    board's pair. Two pair or better of its own, top pair or an overpair count as strong."""
    t, bt = eval7.evaluate(hole + board) >> 24, eval7.evaluate(board) >> 24
    if t <= bt:
        return True
    if t >= 2:
        return False
    top = max(c.rank for c in board)
    return not (any(c.rank == top for c in hole) or hole[0].rank == hole[1].rank > top)


def _is_nuts(hole, board):
    """No two-card hand the opponent can hold beats ours, or ours is the best possible flush."""
    if len(board) < 3:
        return False
    mine = eval7.evaluate(hole + board)
    if mine >> 24 < 4:                                       # below a straight: never the nuts here
        return False
    dead = set(hole) | set(board)
    rest = [c for c in _DECK if c not in dead]
    nuts = all(eval7.evaluate([a, c] + board) <= mine for i, a in enumerate(rest) for c in rest[i + 1:])
    if nuts or mine >> 24 != 5:
        return nuts
    best_flush = max((eval7.evaluate([a, c] + board) for i, a in enumerate(rest) for c in rest[i + 1:]
                      if eval7.evaluate([a, c] + board) >> 24 == 5), default=0)
    return mine >= best_flush


_DECK = [eval7.Card(r + s) for r in "23456789TJQKA" for s in "cdhs"]


class _Fallback(dict):
    """A depth tree's nodes; a node it lacks comes from the 100bb tree, else from the deepest shorter tree that has
    it (at 100bb there is no 4-bet shove, so no node for facing one; the 25bb tree has it)."""
    def __init__(self, nodes, *others):
        super().__init__(nodes)
        self.others = others
        self.borrowed = []
        self.missing = []

    def __missing__(self, key):
        for o in self.others:
            if key in o:
                self.borrowed.append(key)
                return o[key]
        self.missing.append(key)
        raise KeyError(key)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


def _polar_river(probs, notes, shift):
    """Experiment 40: the model bets the river smaller than TexasSolver (1/3 and 1/2 pot 34% of the range vs 23%;
    3/4 to pot 15% vs 34%). shift = (share of 1/3-pot bets moved to 3/4, share of 1/2-pot moved to pot)."""
    a, b = shift
    keys = {round(float(k.split()[1]), 2): k for k in probs if k.startswith(("bet", "lead"))}
    moves = [(0.33, 0.75, a), (0.5, 1.0, b)]
    out = dict(probs)
    moved = 0.0
    for src, dst, share in moves:
        if src in keys and dst in keys and share > 0:
            x = out[keys[src]] * share
            out[keys[src]] -= x
            out[keys[dst]] += x
            moved += x
    if moved > 0.005:
        notes.append(f"river sizing toward the solver: {moved:.0%} moved to bigger bets")
    return out


def _small_leads(probs, notes):
    """Experiment 38: when the preflop caller leads the turn, TexasSolver only ever leads 1/3 pot (12-17% of
    its range on blank turns, never bigger); the model's bigger turn leads (~4% of the range) move to the
    smallest lead."""
    leads = sorted((k for k in probs if k.startswith("lead")), key=lambda k: float(k.split()[1]))
    big = sum(probs[k] for k in leads[1:])
    if len(leads) > 1 and big > 0:
        probs = dict(probs, **{leads[0]: probs[leads[0]] + big}, **{k: 0.0 for k in leads[1:]})
        notes.append(f"turn lead sized down: {big:.0%} to {leads[0]}")
    return probs


def _normalise(p):
    tot = sum(p.values())
    if tot <= 0:
        return {k: 1 / len(p) for k in p}
    return {k: v / tot for k, v in p.items()}


def _match_opts():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from open_size_study import OPTS_MATCH
    return OPTS_MATCH


# ----------------------------------------------------------------------------- combo mapping

def map_combo(hole, flop, rep):
    """Map a hole hand on `flop` to the equivalent hand on the representative flop `rep` (same class).

    Suits: the board's suit groups (largest first, then by highest card) are matched to rep's; the other
    suits keep a fixed order. Ranks: board ranks map to rep's board ranks, and other ranks keep their
    distance below the next board rank up (or below the ace), clipped into the gap. Returns None if the
    two hole cards collide or land on a board card.
    """
    suit_map = _suit_map(flop, rep)
    fr = sorted({c.rank for c in flop}, reverse=True)
    rr = sorted({c.rank for c in rep}, reverse=True)
    if len(fr) != len(rr):
        return None
    upper_f, upper_r = [13] + fr, [13] + rr                # the gap above board rank k is (fr[k], upper[k])
    lower_f, lower_r = fr + [-1], rr + [-1]

    def rank(r):
        if r in fr:
            return rr[fr.index(r)]
        k = next(k for k in range(len(fr) + 1) if lower_f[k] < r < upper_f[k])
        if upper_r[k] - lower_r[k] < 2:                    # no room between rep's board ranks
            return None
        return max(upper_r[k] - (upper_f[k] - r), lower_r[k] + 1)

    ranks = [rank(c.rank) for c in hole]
    if None in ranks:
        return None
    if hole[0].rank != hole[1].rank and ranks[0] == ranks[1]:
        return None
    out = [eval7.Card(RANK_CHARS[r] + SUIT_CHARS[suit_map[c.suit]]) for r, c in zip(ranks, hole)]
    if len({card_str(c) for c in out} | {card_str(c) for c in rep}) != 5:
        return None
    return out


def _suit_map(flop, rep):
    def groups(b):
        g = {}
        for c in b:
            g.setdefault(c.suit, []).append(c.rank)
        return sorted(g, key=lambda su: (-len(g[su]), -max(g[su])))
    gf, gr = groups(flop), groups(rep)
    m = dict(zip(gf, gr))
    rest_f = [su for su in range(4) if su not in m]
    rest_r = [su for su in range(4) if su not in m.values()]
    m.update(zip(rest_f, rest_r))
    return m
