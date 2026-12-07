"""Preflop hand classes ranked for multiway play.

hand_rank.json maps each of the 169 classes ("AA", "AKs", "AKo", ...) to its percentile in [0, 1]: the share of all
1326 combos that rank at or above the middle of that class. Lower = stronger. The ranking is the mean all-in equity
vs 1 and vs 3 random hands (build_ranking, run once and saved)."""
import json
import random
from functools import lru_cache
from pathlib import Path

RANKS = "23456789TJQKA"
SUITS = "cdhs"
RANK_FILE = Path(__file__).with_name("hand_rank.json")


def hand_class(c1, c2):
    """'Ah','Kd' -> 'AKo'; pairs 'QQ'; suited 'T9s'."""
    r1, r2 = c1[0], c2[0]
    if RANKS.index(r1) < RANKS.index(r2):
        r1, r2, c1, c2 = r2, r1, c2, c1
    if r1 == r2:
        return r1 + r2
    return r1 + r2 + ("s" if c1[1] == c2[1] else "o")


def all_classes():
    out = []
    for i, a in enumerate(RANKS[::-1]):
        for b in RANKS[::-1][i:]:
            out.append(a + b if a == b else None)
            if a != b:
                out[-1] = a + b + "s"
                out.append(a + b + "o")
    return out


def combos(cls):
    return 6 if len(cls) == 2 else (4 if cls[2] == "s" else 12)


def build_ranking(trials=6000, seed=1):
    from bot.multiway import evaluator as ev
    rng = random.Random(seed)
    deck_all = [r + s for r in RANKS for s in SUITS]
    score = {}
    for cls in all_classes():
        a, b = cls[0], cls[1]
        hero = (a + "s", b + "s") if cls.endswith("s") else (a + "s", b + "h")
        rest = [c for c in deck_all if c not in hero]
        hc = [ev.card(c) for c in hero]
        tot = 0.0
        for n_opp in (1, 3):
            eq = 0.0
            for _ in range(trials):
                cards = rng.sample(rest, 5 + 2 * n_opp)
                board = [ev.card(c) for c in cards[:5]]
                mine = ev.evaluate(hc + board)
                best, ties = 0, 0
                for k in range(n_opp):
                    v = ev.evaluate([ev.card(cards[5 + 2 * k]), ev.card(cards[6 + 2 * k])] + board)
                    if v > best:
                        best, ties = v, 1
                    elif v == best:
                        ties += 1
                if mine > best:
                    eq += 1
                elif mine == best:
                    eq += 1 / (ties + 1)
            tot += eq / trials
        score[cls] = tot / 2
    order = sorted(score, key=lambda c: -score[c])
    pct, cum = {}, 0
    for c in order:
        n = combos(c)
        pct[c] = round((cum + n / 2) / 1326, 5)
        cum += n
    return pct


@lru_cache(maxsize=1)
def ranking():
    return json.loads(RANK_FILE.read_text(encoding="utf-8"))


def percentile(c1, c2):
    return ranking()[hand_class(c1, c2)]


if __name__ == "__main__":
    RANK_FILE.write_text(json.dumps(build_ranking(), indent=0, sort_keys=True), encoding="utf-8")
    print("wrote", RANK_FILE)
