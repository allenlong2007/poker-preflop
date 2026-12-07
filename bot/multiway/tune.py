"""Paired sim comparisons of multiway strategy settings against a field fitted to real 6-max replays.

usage: python -m bot.multiway.tune <field_fit.json> <sngs> <seed> [name=k:v,k:v ...]
Each variant plays the same sit and gos (same fields, seats and cards) as the base settings.
"""
import sys
from dataclasses import replace

from bot.multiway import sim
from bot.multiway.strategy import Params


def parse(spec):
    name, _, kv = spec.partition("=")
    changes = {}
    for item in filter(None, kv.split(",")):
        k, v = item.split(":")
        if k == "noprof":
            changes[k] = True
            continue
        cur = getattr(Params(), k)
        if isinstance(cur, tuple):
            scale = float(v)
            changes[k] = tuple(round(x * scale, 4) for x in cur)
        else:
            changes[k] = type(cur)(float(v))
    return name, changes


def main(argv):
    path, n, seed = argv[0], int(argv[1]), int(argv[2])
    arch, weights = sim.fitted_field(path, seed)
    profs = sim.profiles(path)
    names = list(arch)
    variants = [("base", {})] + [parse(s) for s in argv[3:]]
    base = None
    for name, ch in variants:
        use_prof = not ch.pop("noprof", False)
        p = replace(Params(), **ch)
        w, c = sim.run_sngs(lambda p=p: sim.Multiway(p, seed=seed, profiles=profs if use_prof else None), names, n,
                            seed, arch=arch, weights=weights)
        if base is None:
            base = w
        print(f"{name:14s} win {w:.3f}  d {w - base:+.3f}  chips {c:7.0f}  {ch}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
