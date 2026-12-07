"""Per-bot tendencies from Chipzen 6-max replays, and rule bots fitted to them for the simulator.

usage: python -m bot.multiway.field <replay dir> [min_hands]   (prints the table and writes field_fit.json there)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

POSTS = ("post_small_blind", "post_big_blind", "post_ante")
AGG = ("raise", "bet", "all_in")


def hands_from(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    names = {p["seat"]: p["name"] for p in d.get("metadata", {}).get("players", [])}
    return names, d.get("hands", [])


def tally(replay_dir):
    S = defaultdict(lambda: defaultdict(int))
    for f in sorted(Path(replay_dir).glob("m_*.json")):
        try:
            names, hands = hands_from(f)
        except Exception:
            continue
        for h in hands:
            st = h.get("streets") or []
            if not st:
                continue
            bb = (h.get("blinds") or {}).get("big_blind") or 100
            starts = {x["seat"]: x.get("starting_stack", 0) for x in h.get("starting_stacks", [])}
            pre = st[0]["actions"]
            dealt = {a["seat"] for a in pre}
            if len(dealt) < 3:
                continue                                   # heads-up endgame: not multiway play
            raises = 0
            vol = set()
            for a in pre:
                s, k = a["seat"], a["action_type"]
                n = names.get(s, str(s))
                if k in POSTS:
                    continue
                S[n]["pf_act"] += 1
                if raises == 0:
                    S[n]["unopened"] += 1
                    if k in AGG:
                        S[n]["open"] += 1
                        if a.get("amount", 0) >= 0.9 * starts.get(s, 1e9):
                            S[n]["open_jam"] += 1
                    elif k == "call":
                        S[n]["limp"] += 1
                elif raises == 1:
                    S[n]["faced_open"] += 1
                    if k in AGG:
                        S[n]["three"] += 1
                    elif k == "call":
                        S[n]["call_open"] += 1
                else:
                    S[n]["faced_3b"] += 1
                    if k in AGG:
                        S[n]["four"] += 1
                    elif k == "call":
                        S[n]["call_3b"] += 1
                if k in AGG:
                    raises += 1
                if k in AGG or k == "call":
                    vol.add(s)
            for s in dealt:
                n = names.get(s, str(s))
                S[n]["hands"] += 1
                S[n]["vpip"] += s in vol
                S[n]["stack_bb"] += starts.get(s, 0) / bb
            for street in st[1:]:
                bet = False
                for a in street["actions"]:
                    n = names.get(a["seat"], str(a["seat"]))
                    k = a["action_type"]
                    S[n]["post_act"] += 1
                    if k in AGG:
                        S[n]["post_aggr"] += 1
                        if bet:
                            S[n]["post_raise"] += 1
                        bet = True
                    elif bet:
                        S[n]["faced_bet"] += 1
                        S[n]["fold_bet"] += k == "fold"
                        S[n]["call_bet"] += k == "call"
                    elif k == "check":
                        S[n]["post_check"] += 1
            for s, cards in (h.get("hole_cards") or {}).items():
                S[names.get(int(s), s)]["shown"] += 1
    return S


def rates(c):
    g = lambda a, b: round(c[a] / c[b], 3) if c[b] else None
    return {"hands": c["hands"], "vpip": g("vpip", "hands"), "open": g("open", "unopened"),
            "open_jam": g("open_jam", "unopened"), "limp": g("limp", "unopened"), "three": g("three", "faced_open"),
            "call_open": g("call_open", "faced_open"), "four": g("four", "faced_3b"), "call_3b": g("call_3b", "faced_3b"),
            "aggr": g("post_aggr", "post_act"), "fold_bet": g("fold_bet", "faced_bet"),
            "call_bet": g("call_bet", "faced_bet"), "stack_bb": round(c["stack_bb"] / c["hands"], 1) if c["hands"] else None}


def fit(r):
    """Archetype parameters (see sim.Archetype) matching the observed rates."""
    z = lambda x, d: d if x is None else x
    open_pct = z(r["open"], 0.2)
    jam = z(r["open_jam"], 0.0)
    return {"open_pct": round(max(0.0, open_pct - jam), 3), "limp_pct": round(open_pct + z(r["limp"], 0.0), 3),
            "three_pct": round(z(r["three"], 0.05), 3),
            "call_pct": round(z(r["three"], 0.05) + z(r["call_open"], 0.12), 3),
            "jam_pct": round(jam, 3),
            "bet_thr": 1 if z(r["aggr"], 0.3) > 0.45 else (2 if z(r["aggr"], 0.3) > 0.28 else 3),
            "call_thr": 1 if z(r["fold_bet"], 0.5) < 0.35 else (2 if z(r["fold_bet"], 0.5) < 0.6 else 3),
            "bluff": round(min(0.5, max(0.03, z(r["aggr"], 0.3) - 0.15)), 3)}


if __name__ == "__main__":
    d = sys.argv[1]
    mn = int(sys.argv[2]) if len(sys.argv) > 2 else 80
    S = tally(d)
    out = {}
    print(f"{'bot':22s} hands vpip  open  jam  limp  3b   callO aggr  foldB stack")
    for n, c in sorted(S.items(), key=lambda x: -x[1]["hands"]):
        if c["hands"] < mn:
            continue
        r = rates(c)
        out[n] = {"rates": r, "fit": fit(r)}
        f = lambda x: "  -  " if x is None else f"{x:5.2f}"
        print(f"{n[:22]:22s} {r['hands']:5d} {f(r['vpip'])} {f(r['open'])} {f(r['open_jam'])} {f(r['limp'])}"
              f" {f(r['three'])} {f(r['call_open'])} {f(r['aggr'])} {f(r['fold_bet'])} {r['stack_bb']}")
    p = Path(d) / "field_fit.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    p.chmod(0o600)
