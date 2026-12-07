"""Pure-Python 5-7 card hold'em hand evaluator (Chipzen's upload sandbox allows no eval7).

Cards are ints: rank * 4 + suit, rank 0 (deuce) .. 12 (ace). evaluate() returns an int; higher is better, equal is a
tie. category() names the hand class the way eval7.handtype does.
"""
RANKS = "23456789TJQKA"
SUITS = "cdhs"
CATS = ("High Card", "Pair", "Two Pair", "Trips", "Straight", "Flush", "Full House", "Quads", "Straight Flush")


def card(s):
    return RANKS.index(s[0]) * 4 + SUITS.index(s[1])


def cards(s):
    return [card(s[i:i + 2]) for i in range(0, len(s), 2)]


def _straight_high(mask):
    """Highest straight in a 13-bit rank mask (bit r = rank r present), or -1. The wheel counts as 5-high (3)."""
    for hi in range(12, 3, -1):
        if (mask >> (hi - 4)) & 0x1F == 0x1F:
            return hi
    if mask & 0x100F == 0x100F:                     # A,2,3,4,5
        return 3
    return -1


def _pack(cat, ks):
    v = cat
    for k in ks[:5]:
        v = (v << 4) | (k + 1)
    for _ in range(5 - len(ks[:5])):
        v <<= 4
    return v


def evaluate(cs):
    counts = [0] * 13
    suit_masks = [0, 0, 0, 0]
    suit_n = [0, 0, 0, 0]
    for c in cs:
        r, s = c >> 2, c & 3
        counts[r] += 1
        suit_masks[s] |= 1 << r
        suit_n[s] += 1
    mask = 0
    for r in range(13):
        if counts[r]:
            mask |= 1 << r
    for s in range(4):
        if suit_n[s] >= 5:
            sm = suit_masks[s]
            sh = _straight_high(sm)
            if sh >= 0:
                return _pack(8, [sh])
            fl = [r for r in range(12, -1, -1) if sm >> r & 1][:5]
            flush = _pack(5, fl)
            break
    else:
        flush = None
    quads, trips, pairs, singles = [], [], [], []
    for r in range(12, -1, -1):
        n = counts[r]
        if n == 4:
            quads.append(r)
        elif n == 3:
            trips.append(r)
        elif n == 2:
            pairs.append(r)
        elif n == 1:
            singles.append(r)
    if quads:
        q = quads[0]
        kick = max([r for r in range(13) if counts[r] and r != q])
        return _pack(7, [q, kick])
    if trips and (len(trips) >= 2 or pairs):
        t = trips[0]
        p = max(trips[1:] + pairs)
        return _pack(6, [t, p])
    if flush is not None:
        return flush
    sh = _straight_high(mask)
    if sh >= 0:
        return _pack(4, [sh])
    if trips:
        t = trips[0]
        return _pack(3, [t] + [r for r in singles if r != t][:2])
    if len(pairs) >= 2:
        a, b = pairs[0], pairs[1]
        kick = max([r for r in singles + pairs[2:]] or [0])
        return _pack(2, [a, b, kick])
    if pairs:
        return _pack(1, [pairs[0]] + singles[:3])
    return _pack(0, singles[:5])


def category(value):
    return CATS[value >> 20]
