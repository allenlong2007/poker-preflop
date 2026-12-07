"""The multiway strategy: legal actions, chip-safe simulator, and strict separation from heads-up play."""
import random
from types import SimpleNamespace

from bot.chipzen.adapter import Decider
from bot.multiway import sim
from bot.multiway.hands import hand_class, ranking
from bot.multiway.strategy import MultiwayStrategy, TableView


def test_ranking_covers_all_classes():
    r = ranking()
    assert len(r) == 169
    assert r["AA"] < r["KK"] < r["72o"]
    assert hand_class("Kd", "Ah") == "AKo" and hand_class("9s", "Ts") == "T9s"


def test_sim_conserves_chips_and_finishes():
    for g in range(20):
        agents = [sim.archetypes()[n]() for n in ("maniac", "station", "jammer", "lag", "tag")]
        agents.insert(g % 6, sim.Multiway(seed=g))
        t = sim.Table(agents, random.Random(g))
        while len(t.live()) > 1 and t.hand_no < sim.MAX_HANDS:
            t.play_hand()
            assert sum(t.stacks) == 6 * sim.START


class Checker(sim.Agent):
    """Wraps the strategy and asserts every action it returns is legal."""

    def __init__(self):
        self.s = MultiwayStrategy(seed=3)

    def act(self, v):
        kind, amt = self.s.decide(v)
        assert kind in v.valid or (kind == "raise" and "raise" in v.valid), (kind, v.valid)
        if kind == "raise":
            assert v.min_raise <= amt <= v.max_raise
        return kind, amt


def test_strategy_actions_are_legal():
    for g in range(10):
        agents = [sim.archetypes()[n]() for n in ("lag", "station", "nit", "maniac", "tag")]
        agents.insert(g % 6, Checker())
        sim.Table(agents, random.Random(100 + g)).run()


def _state(opps, history, **kw):
    base = dict(hand_number=1, phase="preflop", hole_cards=["Ah", "Ad"], board=[], pot=150, your_stack=9900,
                opponent_stacks=opps, your_seat=3, dealer_seat=2, to_call=100, min_raise=200, max_raise=10000,
                valid_actions=["fold", "call", "raise"], action_history=history)
    base.update(kw)
    return SimpleNamespace(**base)


BLINDS = [{"seat": 0, "action": "post_small_blind", "amount": 50, "phase": "preflop"},
          {"seat": 1, "action": "post_big_blind", "amount": 100, "phase": "preflop"}]


def test_multiway_table_routes_to_multiway(tmp_path):
    d = Decider(log_dir=tmp_path)
    kind, amt = d(_state([10000] * 5, BLINDS, dealer_seat=5, your_seat=2))
    assert d.multiway is not None
    assert kind == "raise" and amt > 100                       # aces open


def test_heads_up_never_builds_multiway(tmp_path):
    d = Decider(log_dir=tmp_path)
    hu = [{"seat": 0, "action": "post_small_blind", "amount": 50, "phase": "preflop"},
          {"seat": 1, "action": "post_big_blind", "amount": 100, "phase": "preflop"}]
    d(_state([9900], hu, your_seat=0, dealer_seat=0, to_call=50, pot=150, your_stack=9950))
    assert d.multiway is None


def test_view_defaults_without_seat_info():
    s = MultiwayStrategy(seed=1)
    v = TableView(hole="7c2d", board="", phase="preflop", pot=150, to_call=100, my_stack=10000, seat=3, dealer=2,
                  min_raise=200, max_raise=10000, valid=("fold", "call", "raise"), history=list(BLINDS))
    assert s.decide(v) == ("fold", 0)


def test_live_seats_skip_busted_chairs():
    from bot.chipzen.adapter import live_seats
    st = _state([5000, 0, 8000, 0, 7000], BLINDS, your_seat=3, dealer_seat=2)
    seats, stacks = live_seats(st)
    # seat 1 shows 0 but posted the big blind this hand (all-in), so it is still in; seat 4 is busted
    assert seats == (0, 1, 2, 3, 5) and stacks == {0: 5000, 1: 0, 2: 8000, 5: 7000}


def test_evaluator_matches_eval7():
    import eval7
    from bot.multiway import evaluator as E
    deck = [r + s for r in E.RANKS for s in E.SUITS]
    rng = random.Random(7)
    for _ in range(20000):
        a = rng.sample(deck, 9)
        h1, h2 = a[:2] + a[4:], a[2:4] + a[4:]
        m = E.evaluate(E.cards("".join(h1))), E.evaluate(E.cards("".join(h2)))
        e = [eval7.evaluate([eval7.Card(c) for c in h]) for h in (h1, h2)]
        assert (m[0] > m[1]) - (m[0] < m[1]) == (e[0] > e[1]) - (e[0] < e[1])
        assert E.category(m[0]) == eval7.handtype(e[0])


def test_shipped_multiway_code_has_no_eval7():
    from pathlib import Path
    for name in ("strategy.py", "hands.py", "evaluator.py"):
        src = (Path(__file__).parents[1] / "bot/multiway" / name).read_text()
        assert "import eval7" not in src
