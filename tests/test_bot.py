"""Checks for the match bot's engine and dealer (experiment 29)."""
import numpy as np
import pytest

from bot.engine import POLICY, Act, Engine, State, map_combo, parse_cards
from bot.selfplay import Maniac, Station, EngineAgent, match, play_hand
from preflop import fullgame as fg
from preflop.flopgame import texture

pytestmark = pytest.mark.skipif(not (POLICY / "preflop.json").exists(), reason="match policies not built")


def test_state_pot_and_street():
    st = State([[Act("btn", "raise", 3), Act("bb", "call")], [Act("bb", "check"), Act("btn", "bet", 2)]])
    assert st.street == 1 and st.street_start[1] == (6.0, 97.0)
    assert st.facing("bb") == 2 and st.pot() == 8
    assert State([[Act("btn", "call")]]).street == 0            # the limp leaves the BB its option
    assert State([[Act("btn", "call"), Act("bb", "check")]]).street == 1


def test_map_combo_same_flop_is_identity():
    flop = parse_cards("Kh8d3c")
    hole = parse_cards("AcQd")
    assert map_combo(hole, flop, flop) == hole


def test_map_combo_keeps_hand_group_and_class():
    rng = np.random.default_rng(0)
    deck = parse_cards("".join(r + s for r in "23456789TJQKA" for s in "cdhs"))
    eng = Engine(exact_required=False)
    same, tried = 0, 0
    for _ in range(300):
        cards = [deck[i] for i in rng.choice(52, 5, replace=False)]
        flop, hole = cards[:3], cards[3:]
        meta = eng.index.get(str(texture(flop)))
        if meta is None:
            continue
        rep = parse_cards(meta["flop"])
        assert texture(rep) == texture(flop)
        m = map_combo(hole, flop, rep)
        if m is not None:
            tried += 1
            same += fg.fine_bucket(m, rep) == fg.fine_bucket(hole, flop)
    assert tried > 200 and same / tried > 0.8


def test_decisions_are_distributions_with_legal_sizes():
    eng = Engine(exact_required=False, seed=0)
    pre = [Act("btn", "raise", 2.25), Act("bb", "call")]
    spots = [("btn", "AhKd", "", [[]]),
             ("bb", "QsJs", "", [[Act("btn", "raise", 2.5)]]),
             ("btn", "AcQd", "Kh8d3c", [pre, [Act("bb", "check")]]),
             ("bb", "Ts9s", "Qh8s4s", [pre, [Act("bb", "check"), Act("btn", "bet", 4)]]),
             ("bb", "KdKs", "Kh8d3c2sJd", [pre, [Act("bb", "check"), Act("btn", "check")],
                                           [Act("bb", "check"), Act("btn", "check")], [Act("bb", "check"), Act("btn", "bet", 97.75)]])]
    for hero, hole, board, hist in spots:
        d = eng.decide(hero, hole, board, hist)
        assert abs(sum(d.probs.values()) - 1) < 1e-9
        assert d.to <= 100 + 1e-9
    assert eng.decide(*spots[2]).source == "solver"
    # Facing an all-in: no raise option left.
    d = eng.decide(*spots[4])
    assert set(d.probs) == {"fold", "call"} and d.action in ("fold", "call")


def test_matches_run_and_stay_within_stacks():
    eng = EngineAgent(Engine(exact_required=False, seed=3))
    for opp in (Station(), Maniac(), EngineAgent(Engine(exact_required=False, seed=4))):
        r = match(eng, opp, 50, seed=1)
        assert np.all(np.abs(r) <= 200 + 1e-9)


def test_fold_preflop_results():
    class Folder:
        def act(self, *a):
            return "fold", 0
    h = parse_cards("AhKd"), parse_cards("2c7d")
    board = parse_cards("3s4s5s6h9c")
    assert play_hand({"btn": Folder(), "bb": Station()}, {"btn": h[0], "bb": h[1]}, board) == -0.5
    assert play_hand({"btn": Station(), "bb": Folder()}, {"btn": h[0], "bb": h[1]}, board) == 1.0       # BB folds to the limp


def test_size_weights_pseudo_harmonic():
    from bot.engine import size_weights
    sizes = (1 / 3, 1 / 2, 1.0)
    assert size_weights(0.5, sizes) == [(1, 1.0)]                 # a trained size maps to itself
    assert size_weights(0.1, sizes) == [(0, 1.0)]                 # below the range: the smallest size
    assert size_weights(3.0, sizes) == [(2, 1.0)]                 # above: the largest
    (a, wa), (b, wb) = size_weights(0.75, sizes)
    assert (a, b) == (1, 2) and abs(wa + wb - 1) < 1e-12
    assert abs(wa - (1.0 - 0.75) * 1.5 / (0.5 * 1.75)) < 1e-12    # (B - x)(1 + A) / ((B - A)(1 + x))
    assert size_weights(0.75, sizes, translate=False) == [(2, 1.0)]   # nearest on a log scale


def test_blended_decision_lies_between_neighbours():
    eng = Engine(exact_required=False, seed=0)
    pre = [Act("btn", "raise", 2.25), Act("bb", "call")]
    flop = [Act("bb", "check"), Act("btn", "check")]
    spot = lambda b: eng.decide("bb", "Qc9d", "Kh8d3c2s", [pre, flop, [Act("bb", "check"), Act("btn", "bet", b)]],
                                sample=False).probs["fold"]
    lo, hi, mid = spot(3.0), spot(6.0), spot(4.5)                  # 1/2 pot, pot, 3/4 pot (pot 6bb)
    assert min(lo, hi) - 1e-9 <= mid <= max(lo, hi) + 1e-9


def test_no_deep_preflop_jam_over_a_3bet():
    """Experiment 36: at 100bb the BTN 4-bets small instead of jamming; all-ins only at short stacks."""
    eng = Engine(exact_required=False, seed=0)
    pre = lambda t: [[Act("btn", "raise", 2.25), Act("bb", "raise", t)]]
    for hole in ("Ah4d", "KhKd", "AdKs", "As5s", "QsJs"):
        for t, stack in ((3.5, 79), (6.75, 100)):
            d = eng.decide("btn", hole, "", pre(t), sample=False, stack=stack)
            assert d.probs.get("all-in", 0) < 1e-6, (hole, t, d.probs)
    d = eng.decide("btn", "KhKd", "", pre(6.75), sample=False)
    assert d.label == "4-bet" and abs(d.to - 2.2 * 6.75) < 0.01
    d = eng.decide("btn", "KhKd", "", pre(6.75), sample=False, stack=25)
    assert d.probs.get("all-in", 0) > 0.5
    # The BB answers a small 4-bet with fold / call / all-in; the BTN answers the 5-bet jam with fold / call.
    four = [[Act("btn", "raise", 2.25), Act("bb", "raise", 6.75), Act("btn", "raise", 14.85)]]
    assert set(eng.decide("bb", "AhAd", "", four).probs) <= {"fold", "call", "all-in"}
    five = [four[0] + [Act("bb", "raise", 100)]]
    assert set(eng.decide("btn", "QhQd", "", five).probs) <= {"fold", "call"}


def test_adaptation_never_adds_deep_all_ins():
    """Experiment 37: a best response to an extreme opponent model stays off 100bb shoves."""
    from bot.adapt import Preflop
    pre = Preflop()
    prof = {"hands": 300, "nodes": {
        "btn_first_in": {"n": 150, "limp": 0.6, "raise": 0.3, "fold": 0.1},
        "bb_vs_limp": {"n": 90, "raise": 0.9, "check": 0.1},
        "bb_vs_open": {"n": 60, "fold": 0.7, "call": 0.2, "raise": 0.1}}}
    assert pre.adapt(prof) is None  # aggregate counts alone cannot qualify a read
    prof["read_evidence"] = {"version": 1, "decisions": {}, "nodes": {
        name: {"n": 3000, "totals": {a: 3000 * v for a, v in obs.items() if a != "n"}}
        for name, obs in prof["nodes"].items()}}
    out = pre.adapt(prof)
    assert out and all(0 < u["confidence"] <= 0.85 for u in out["locked"].values())
    for name, acts in out["nodes"].items():
        # The bot's answers come from a tree without its all-ins (except where fold / call is all that's left).
        from preflop.shortstack import JAM_ONLY_RAISE
        assert "all-in" not in acts or len(acts) == 2 or name in JAM_ONLY_RAISE, name


def test_river_calls_depend_on_the_raise_size():
    """Experiments 40-41: one pair folds more to a bigger river raise; top two pair always calls (against an
    opponent read as value-heavy, strictness 1)."""
    eng = Engine(exact_required=False, seed=0, pot_odds=True)
    eng.pot_odds_max_bb = float("inf")      # the check itself (experiment 50 limits it to shallower stacks)
    eng.strict = 1.0
    line = lambda r: [[Act("btn", "call"), Act("bb", "raise", 5), Act("btn", "call")],
                      [Act("bb", "check"), Act("btn", "check")], [Act("bb", "bet", 7.5), Act("btn", "call")],
                      [Act("bb", "bet", 12.5), Act("btn", "raise", r)]]
    board = "8h2hAhJs9s"
    small = eng.decide("bb", "TsJh", board, line(25), sample=False).probs["call"]
    big = eng.decide("bb", "TsJh", board, line(62.5), sample=False).probs["call"]
    assert small > big + 0.1
    assert eng.decide("bb", "AcJd", board, line(62.5), sample=False).probs["call"] > 0.85   # flushes and straights possible


def test_short_stack_postflop_jams_or_checks():
    """Experiment 40 (legacy mode): with ~5bb behind, no small c-bets: shove with equity, check without it."""
    eng = Engine(exact_required=False, seed=0)
    hist = [[Act("btn", "raise", 2.25), Act("bb", "call")], [Act("bb", "check")]]
    strong = eng.decide("btn", "KsKd", "Kc7d2s", hist, sample=False, stack=7)
    weak = eng.decide("btn", "4h3d", "KcQdJs", hist, sample=False, stack=7)
    assert strong.label == "all-in" and strong.source == "short"
    assert weak.label == "check"


def test_low_spr_ev_picks_the_best_option_against_the_range():
    """Experiment 49: low-SPR play by range-vs-range EV; the chosen option is the EV maximum, sets jam, a shove is
    called or folded by its price, and the diagnostics carry every option's EV."""
    eng = Engine(exact_required=False, seed=0)
    eng.low_spr = "ev"
    hist = [[Act("btn", "raise", 2.25), Act("bb", "call")], [Act("bb", "check")]]
    strong = eng.decide("btn", "KsKd", "Kc7d2s", hist, sample=False, stack=7)
    assert strong.label == "all-in" and strong.source == "short"
    ev = strong.diagnostics["short_stack"]["ev"]
    assert max(ev, key=ev.get) == "all-in" and set(ev) <= set(strong.diagnostics["legal_options"])
    shove = [[Act("btn", "raise", 2.25), Act("bb", "call")], [Act("bb", "check"), Act("btn", "bet", 4.75)]]
    trash = eng.decide("bb", "4h3d", "KcQdJs", shove, sample=False, stack=7)
    assert trash.label == "fold" and trash.diagnostics["short_stack"]["ev"]["call"] < 0
    set_ = eng.decide("bb", "7s7c", "Kc7d2s", shove, sample=False, stack=7)
    assert set_.label == "call"


def test_every_depth_can_answer_a_shove():
    """The 40 / 60bb trees have no shoves of their own; facing one they must still answer (100bb nodes)."""
    eng = Engine(exact_required=False, seed=0)
    for st in (100, 60, 45, 40, 30, 25, 15, 10, 6):
        for hero, hist in (("bb", [[Act("btn", "raise", st)]]),
                           ("btn", [[Act("btn", "raise", 2.25), Act("bb", "raise", st)]]),
                           ("bb", [[Act("btn", "call"), Act("bb", "raise", 5), Act("btn", "raise", st)]]),
                           ("bb", [[Act("btn", "raise", 2.25), Act("bb", "raise", 6.75), Act("btn", "raise", st)]])):
            d = eng.decide(hero, "QhQd", "", hist, sample=False, stack=st)
            assert set(d.probs) <= {"fold", "call"} and abs(sum(d.probs.values()) - 1) < 1e-9


def test_never_just_call_with_the_nuts():
    """Experiments 43-44: straight flush, quads, the nut flush: bet or raise, never call or check."""
    eng = Engine(exact_required=False, seed=0, pot_odds=True)
    pre = [Act("btn", "raise", 2.25), Act("bb", "call")]
    riv = [pre, [Act("bb", "check"), Act("btn", "check")], [Act("bb", "check"), Act("btn", "check")], [Act("bb", "bet", 3)]]
    d = eng.decide("btn", "9h8h", "7h6h5hKc2d", riv, sample=False)
    assert d.label == "raise all-in"
    for seat, hole, board, hist in (("btn", "KdKs", "KhKc5h", [pre, [Act("bb", "check")]]),
                                    ("bb", "KdKs", "KhKc5h", [pre, [Act("bb", "check"), Act("btn", "bet", 1.5)]]),
                                    ("bb", "AhJh", "Kh8h3h2c", [pre, [Act("bb", "check"), Act("btn", "bet", 1.5), Act("bb", "call")],
                                                                [Act("bb", "check"), Act("btn", "bet", 5)]])):
        assert eng.decide(seat, hole, board, hist, sample=False).action in ("bet", "raise")


def test_traps_follow_the_solver_and_the_opponent():
    """Experiment 45: strong hands slow-play at the solver's rate for the texture, more against players who bet
    when checked to; the flop BTN and the river never trap, and the nuts never check in position."""
    from bot.engine import TRAP, trap_texture, strong_class
    import eval7
    cards = lambda s: [eval7.Card(s[i:i + 2]) for i in range(0, len(s), 2)]
    assert trap_texture(cards("KdKc4s")) == "paired" and trap_texture(cards("As7d2c")) == "dry"
    assert strong_class(cards("Ks8s"), cards("Kh8d3c")) == "two pair"
    assert strong_class(cards("AsAd"), cards("KhKd3c")) is None          # the board's pair plays
    eng = Engine(exact_required=False, seed=0, pot_odds=True)
    pre = [Act("btn", "raise", 2.25), Act("bb", "call")]
    turn = [pre, [Act("bb", "check"), Act("btn", "check")], [Act("bb", "check")]]
    check = lambda: eng.decide("btn", "Ks8s", "Kh8d3c2h", turn, sample=False).probs.get("check", 0.0)
    base = check()
    assert abs(base - TRAP[("dry", "two pair")][2]) < 0.02
    eng.opp_profile = {"nodes": {"turn_bet_when_checked_to": {"n": 40, "bet": 0.9}}}
    assert check() == base  # sparse/unqualified counts cannot change trapping
    from bot.reads import serving_profile
    prof = {"hands": 3000, "read_evidence": {"version": 1, "decisions": {}, "nodes": {
        "turn_bet_when_checked_to": {"n": 3000, "totals": {"bet": 2700, "check": 300}}}}}
    eng.opp_profile = serving_profile(prof)
    assert check() > base + 0.1                                            # a player who bets when checked to
    eng.opp_profile = None
    d = eng.decide("btn", "Ks8s", "Kh8d3c", [pre, [Act("bb", "check")]], sample=False)
    assert not any(n.startswith("trap") for n in d.notes)
    d = eng.decide("btn", "9h8h", "7h6h5hKc", [pre, [Act("bb", "check"), Act("btn", "check")], [Act("bb", "check")]],
                   sample=False)
    assert d.probs.get("check", 0.0) == 0.0                                # the nuts in position: bet


def test_opponent_traps_and_results():
    """Experiment 45: the opponent's play with shown strong hands, and the bot's hand wins per opponent."""
    from bot.opponent import profile, results
    r = {"number": 1, "opp_pos": "bb", "stacks": {"hero": 100, "opp": 100}, "board": "Kh8d3c2h5s",
         "history": [[["btn", "raise", 2.25], ["bb", "call", None]], [["bb", "check", None], ["btn", "bet", 1.5],
                     ["bb", "call", None]], [["bb", "check", None], ["btn", "bet", 4], ["bb", "raise", 12],
                     ["btn", "call", None]], [["bb", "bet", 20], ["btn", "call", None]]],
         "shown": {"opp": "Ks8s"}, "net": {"hero": -36.25}}
    n = profile([r])["nodes"]
    assert n["trap"]["n"] == 3 and n["trap"]["slowplay"] == round(1 / 3, 3) and n["trap"]["checkraise"] == round(1 / 3, 3)
    res = results([r, {**r, "shown": {}, "net": {"hero": 2.25}}])
    assert (res["hands"], res["won"], res["lost"], res["showdowns"], res["showdowns_won"]) == (2, 1, 1, 1, 0)


def test_reads_a_push_fold_bot():
    """Experiment 46: after a few shoves the bot calls with equity against the shover's real range, not the
    equilibrium one; a tiny re-raise is never folded with a playable hand."""
    eng = Engine(exact_required=False, seed=0, pot_odds=True)
    shove = [[Act("btn", "raise", 100)]]
    assert eng.decide("bb", "Ah9c", "", shove, sample=False).label == "fold"          # no read: equilibrium
    eng.opp_profile = {"nodes": {"btn_first_in": {"n": 30, "all-in": 0.35, "fold": 0.65}}}
    assert eng.decide("bb", "Ah9c", "", shove, sample=False).label == "fold"
    from bot.reads import jam_key
    eng.read_evidence = {"version": 1, "decisions": {}, "jams": {
        jam_key("btn_first_in", 100, []): {"n": 30000, "hits": 10500, "index": 1}}}
    assert eng.decide("bb", "Ah9c", "", shove, sample=False).label == "call"
    assert eng.decide("bb", "Kh9c", "", shove, sample=False).label == "fold"
    eng.opp_profile = None
    eng.read_evidence = {}
    d = eng.decide("bb", "Qs6d", "", [[Act("btn", "call"), Act("bb", "raise", 5), Act("btn", "raise", 6)]], sample=False)
    assert d.probs.get("fold", 0.0) == 0.0


def test_style_read():
    from bot.opponent import read_style
    prof = {"hands": 50, "nodes": {"btn_first_in": {"n": 25, "all-in": 0.4, "fold": 0.6},
                                   "bb_vs_open": {"n": 25, "all-in": 0.3, "fold": 0.7},
                                   "bet_size": {"n": 12, "0.65": 0.9, "1.00": 0.1}}}
    r = read_style(prof)
    assert "push/fold" in r["style"] and any("fixed bet sizes" in x for x in r["bot_like"])
    assert read_style({"hands": 5, "nodes": {}})["style"] == ["not enough hands"]


def test_survives_any_rival_bot():
    """Experiment 46: a random bot (min-bets, odd sizes, 10x overbets, shoves, limps, min-raises at every street)
    never crashes the engine or gets an illegal answer from it."""
    import numpy as np
    from bot.engine import State
    from bot.selfplay import EngineAgent, play_hand, DECK

    class Chaos:
        def __init__(self):
            self.rng = np.random.default_rng(4)

        def act(self, seat, hole, board, history, facing):
            st = State(history)
            top, pot = max(st.inp.values()), st.pot()
            k = self.rng.integers(6)
            if k == 0:
                return ("fold", 0) if facing > 1e-6 else ("check", 0)
            if k == 1:
                return ("call", 0)
            size = [0.01, 0.13, 1.0, 3.7, 10.0][self.rng.integers(5)]
            return ("raise", top + max(facing, 0.01) + pot * size if k < 5 else 100.0)

    eng = EngineAgent(Engine(exact_required=False, seed=0, pot_odds=True))
    seen = []

    class Check(EngineAgent):
        def act(self, seat, hole, board, history, facing):
            kind, to = eng.act(seat, hole, board, history, facing)
            assert kind in ("fold", "check", "call", "bet", "raise")
            assert kind != "fold" or facing > 1e-6
            st = State(history)
            if kind in ("bet", "raise"):
                assert to > max(st.inp.values()) - 1e-6 and to <= 100.0 + 1e-6
            seen.append(kind)
            return kind, to

    rng = np.random.default_rng(1)
    me = Check(eng.engine)
    for _ in range(150):
        c = [DECK[i] for i in rng.choice(52, size=9, replace=False)]
        play_hand({"btn": me, "bb": Chaos()}, {"btn": c[:2], "bb": c[2:4]}, c[4:])
        play_hand({"btn": Chaos(), "bb": me}, {"btn": c[:2], "bb": c[2:4]}, c[4:])
    assert len(set(seen)) >= 4


def test_river_jam_is_polar():
    """Experiment 47: at a low stack-to-pot, sets jam the river some of the time, top pair never does."""
    eng = Engine(exact_required=False, seed=0, pot_odds=True)
    pre = [Act("btn", "raise", 2.25), Act("bb", "call")]
    h = [pre, [Act("bb", "check"), Act("btn", "bet", 3), Act("bb", "call")],
         [Act("bb", "check"), Act("btn", "bet", 10), Act("bb", "call")], [Act("bb", "check")]]
    assert eng.decide("btn", "8s8c", "Kh8d3c2s9d", h, sample=False, stack=60).probs.get("bet all-in", 0) > 0.2
    assert eng.decide("btn", "AhKc", "Kh8d3c2s9d", h, sample=False, stack=60).probs.get("bet all-in", 0) == 0


def test_reraise_wars_respect_value_ranges():
    """Experiment 48: with a value-heavy read, weak hands fold to small 4-bets (live: 33 and T9o called and lost
    101bb); premium hands continue; with no value read (strictness 0) the tree decides."""
    eng = Engine(exact_required=False, seed=0, pot_odds=True)
    four = [[Act("btn", "raise", 3), Act("bb", "raise", 9), Act("btn", "raise", 15)]]
    eng.strict = 0.37
    eng.opp_profile = {"nodes": {"btn_first_in": {"n": 20, "raise": 0.8, "fold": 0.2}}}   # a read on this player
    assert eng.decide("bb", "Ts9h", "", four, sample=False).label == "fold"
    assert eng.decide("bb", "3h3s", "", four, sample=False).label == "fold"
    assert eng.decide("bb", "KsKd", "", four, sample=False).label != "fold"
    assert eng.decide("bb", "AsKd", "", four, sample=False).label != "fold"


def test_reraise_war_all_in_calls_use_raw_equity():
    """Review fix: an all-in call closes the action, so no realisation discount; and the population read alone
    never fully overrides the tree."""
    eng = Engine(exact_required=False, seed=0, pot_odds=True)
    eng.strict = 0.37
    jam = [[Act("btn", "raise", 3), Act("bb", "raise", 9), Act("btn", "raise", 100)]]
    d = eng.decide("bb", "AsQd", "", jam, sample=False)
    assert not any("x0.55" in n for n in d.notes)
    four = [[Act("btn", "raise", 3), Act("bb", "raise", 9), Act("btn", "raise", 15)]]
    assert 0 < eng.decide("bb", "Ts9h", "", four, sample=False).probs.get("fold", 0) <= 1


def test_risk_guard_is_opt_in_and_folds_one_pair_stack_offs():
    """risk_guard (opt-in): off by default; with it on, a big turn call/raise with middle pair moves to a fold,
    while two pair+, small commitments, flush draws and an over-bluff read keep the default."""
    from bot.engine import risk_tier
    eng = Engine(exact_required=False, seed=0, pot_odds=True)
    assert (eng.risk_guard, eng.risk_lvl) == (0.0, 0)
    pre = [Act("btn", "raise", 2.25), Act("bb", "call")]
    hist = lambda bet: [pre, [Act("bb", "check"), Act("btn", "bet", 4.5), Act("bb", "call")],
                        [Act("bb", "check"), Act("btn", "bet", bet)]]
    turn = lambda hole, bet=40.0, board="Kh8d3c2s": eng.decide("bb", hole, board, hist(bet), sample=False)
    base = {h: turn(h).probs for h in ("8s7c", "Kd8s", "Ts9s", "Th9h")}
    small = turn("8s7c", 6.0).probs
    draw = turn("Ts9s", board="Kh8s3s2d").probs
    assert not any(n.startswith("risk_guard") for n in turn("8s7c").notes)
    eng.risk_guard = 1.0
    d = turn("8s7c")
    assert risk_tier([__import__("eval7").Card(c) for c in ("8s", "7c")],
                     [__import__("eval7").Card(c) for c in ("Kh", "8d", "3c", "2s")]) == 0
    assert base["8s7c"].get("fold", 0) < 0.99                             # the default calls some
    assert d.probs.get("fold", 0) > base["8s7c"].get("fold", 0)
    assert any(n.startswith("risk_guard") for n in d.notes)
    assert abs(d.probs.get("fold", 0) - 1) < 1e-6                        # guard 1.0: every big call/raise folds
    assert turn("Kd8s").probs == base["Kd8s"]                             # two pair of our own: untouched
    assert turn("8s7c", 6.0).probs == small                               # a small bet doesn't commit us
    assert turn("Ts9s", board="Kh8s3s2d").probs == draw                    # flush draw: untouched
    eng.risk_trust = 1.0                                                  # the read says they over-bluff: skip
    assert turn("8s7c").probs == base["8s7c"]
    eng.risk_trust, eng.risk_guard = 9.0, 0.5
    half = turn("8s7c").probs
    assert abs(sum(half.values()) - 1) < 1e-6 and half.get("fold", 0) >= base["8s7c"].get("fold", 0) - 1e-9


def test_giveup_is_opt_in_and_bets_after_a_flop_bettor_checks():
    """giveup (opt-in): off by default; on the river after the flop bettor checked the turn through, air and top pair
    move checks to a bet while middle pair keeps its showdown check; on the turn, a pair bets when the flop bettor
    checks to us; no flop bet by them leaves it alone."""
    eng = Engine(exact_required=False, seed=0, pot_odds=True)
    assert (eng.giveup_val, eng.giveup_bluff) == (0.0, 0.0)
    pre = [Act("btn", "raise", 2.25), Act("bb", "call")]
    fl = [Act("bb", "check"), Act("btn", "bet", 1.5), Act("bb", "call")]
    river = lambda hole, flop=fl: eng.decide("bb", hole, "Kh8d3c2s5d", [pre, flop, [Act("bb", "check"),
                                             Act("btn", "check")], []], sample=False)
    turn = lambda hole: eng.decide("btn", hole, "Kh8d3c2s", [pre, [Act("bb", "bet", 1.5), Act("btn", "call")],
                                   [Act("bb", "check")]], sample=False)
    chk = lambda d: d.probs.get("check", 0.0)
    b_air, b_mid, b_top, b_turn = river("Js9h"), river("8s7c"), river("KsQd"), turn("8s7c")
    nofl = river("Js9h", [Act("bb", "check"), Act("btn", "check")])
    assert not any(n.startswith("giveup") for d in (b_air, b_mid, b_top, b_turn) for n in d.notes)
    eng.giveup_val = eng.giveup_bluff = 1.0
    if chk(b_air) > 0:
        assert chk(river("Js9h")) < 1e-9 and any(n.startswith("giveup") for n in river("Js9h").notes)
    if chk(b_top) > 0:
        assert chk(river("KsQd")) < 1e-9
    assert river("8s7c").probs == b_mid.probs                             # middle pair: showdown value
    if chk(b_turn) > 0:
        assert chk(turn("8s7c")) < 1e-9
    assert chk(b_air) > 0 or chk(b_turn) > 0                              # the test exercises at least one spot
    assert river("Js9h", [Act("bb", "check"), Act("btn", "check")]).probs == nofl.probs   # no flop bet: untouched
    eng.giveup_bluff = 0.5
    half = river("Js9h").probs
    assert abs(sum(half.values()) - 1) < 1e-6


def test_bait_is_opt_in_and_flats_strong_hands():
    """bait (opt-in): off by default; with bait_flat, strong hands facing a flop bet move raise mass to a call;
    weak hands, the river and bait_lvl 0 with top pair keep the default."""
    eng = Engine(exact_required=False, seed=0, pot_odds=True)
    assert (eng.bait_on, eng.bait_flat, eng.bait_mode, eng.bait_lvl) == (0.0, 0.0, 0, 0)
    pre = [Act("btn", "raise", 2.25), Act("bb", "call")]
    flop = lambda board, hole: eng.decide("bb", hole, board, [pre, [Act("bb", "check"), Act("btn", "bet", 4.5)]],
                                          sample=False)
    raise_mass = lambda d: sum(v for k, v in d.probs.items() if k.startswith("raise"))
    base_set = flop("Kh8d3c", "8s8c")
    base_tp = flop("Kh8d3c", "KsQd")
    base_air = flop("Kh8d3c", "6s5s")
    assert not any(n.startswith("bait") for n in base_set.notes)
    eng.bait_flat = 0.5
    d = flop("Kh8d3c", "8s8c")
    assert raise_mass(base_set) > 0.5
    assert abs(raise_mass(d) - raise_mass(base_set) * 0.5) < 1e-6
    assert d.probs.get("call", 0.0) > base_set.probs.get("call", 0.0)
    assert any(n.startswith("bait: flat") for n in d.notes)
    assert flop("Kh8d3c", "KsQd").probs == base_tp.probs              # lvl 0: top pair is not strong
    assert flop("Kh8d3c", "6s5s").probs == base_air.probs             # air never baits
    eng.bait_lvl = 1
    d = flop("Kh8d3c", "KsQd")
    assert 0 < raise_mass(d) < raise_mass(base_tp)
    assert abs(sum(d.probs.values()) - 1) < 1e-6
    river = [pre, [Act("bb", "check"), Act("btn", "check")], [Act("bb", "check"), Act("btn", "check")],
             [Act("bb", "check"), Act("btn", "bet", 4.5)]]
    eng.bait_flat, eng.bait_lvl = 0.0, 0
    r0 = eng.decide("bb", "8s8c", "Kh8d3c2h5s", river, sample=False).probs
    eng.bait_flat, eng.bait_lvl = 1.0, 1
    assert eng.decide("bb", "8s8c", "Kh8d3c2h5s", river, sample=False).probs == r0   # the river keeps the default
