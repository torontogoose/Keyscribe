"""Reading rhythm from performed note times.

Given note onsets measured in beats, find how each beat is divided (halves, triplets, 16ths,
sextuplets, 32nds...) and which grid position every note belongs to. Rounding each note to the
nearest 16th writes sextuplets and 32nds wrong and tears rolled or slightly uneven chords apart, so
instead the whole song is decoded at once (Viterbi over the beats). A reading is good when

  - the notes are close to their grid positions, measured with a player's timing spread,
  - notes struck together share a position and notes struck one after another do not,
  - beats are divided simply, the same way as their neighbours, and the way this song usually does.

The constants were tuned on 28 performances from the ASAP dataset (professional pianists, matched
note by note to the printed scores) and checked on others; see docs/ACCURACY.md and
tests/bench_rhythm.py.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

SPREAD_S = 0.025            # timing spread of a note: a fixed part (seconds) ...
SPREAD_BEAT = 0.117         # ... and a part that grows with the beat length
MAX_DEVIATION = 14.0        # cost limit for one note far from every position (an ornament, a slip)
TOGETHER_S = 0.068          # onsets this close may share a position for free
APART_S = 0.043             # beyond that, sharing one gets expensive on this scale
SAME_PITCH = 12.0           # cost of merging a repeated note into its predecessor
CHORD_STEP_S = 0.022        # notes following each other within this are one chord ...
CHORD_SPAN_S = 0.028        # ... up to this total spread
CHANGE = 0.74               # a beat divided differently from the one before
CHANGE_FAMILY = 1.48        # ... from duple to triple or back
SONG_HABIT = 0.32           # how much the divisions the song uses most are preferred
PASSES = 2
STEADIEST = 0.3             # the spread is narrowed at most this far for a steady player
STEADY_SCALE = 5.0

# cost of dividing a beat into n equal parts
SIMPLE_BEAT = {1: 0.0, 2: 0.26, 3: 2.0, 4: 2.1, 6: 3.15, 8: 4.7}
COMPOUND_BEAT = {1: 0.0, 2: 3.3, 3: 1.2, 4: 4.6, 6: 3.8, 12: 7.5}
SMALLEST = Fraction(1, 24)  # of a quarter note: the finest position a sheet can hold (music/score.py)


def costs(compound: bool, detail: str = "full", beat_ql: Fraction = Fraction(1)) -> dict[int, float]:
    """The divisions a beat of this length may have, with their costs."""
    table = COMPOUND_BEAT if compound else SIMPLE_BEAT
    if detail == "simple":
        table = {n: c for n, c in table.items() if n in ((1, 3) if compound else (1, 2, 3))}
    return {n: c for n, c in table.items() if (beat_ql / n / SMALLEST).denominator == 1}


def _chords(pos, beat_seconds) -> list[tuple[float, list[int]]]:
    """Notes struck together: [(position, note indices)] in time order."""
    out: list[list] = []            # first, last, indices
    for i in np.argsort(pos, kind="stable"):
        t = float(pos[i])
        if out:
            g, sec = out[-1], beat_seconds(t)
            if (t - g[1]) * sec < CHORD_STEP_S and (t - g[0]) * sec < CHORD_SPAN_S:
                g[1] = t
                g[2].append(int(i))
                continue
        out.append([t, t, [int(i)]])
    return [(float(np.median([pos[i] for i in g[2]])), g[2]) for g in out]


def _fit(xs, pitches, sec: float, n: int, steadiness: float = 1.0) -> tuple[float, list[int]]:
    """Cheapest way to put the chords of one beat (at xs, 0..1) in order onto the positions
    0..n of a beat divided into n; position n is the next beat."""
    spread2 = (SPREAD_S ** 2 + (SPREAD_BEAT * sec) ** 2) * steadiness ** 2
    prev: list[float] = []
    back = []
    for i, x in enumerate(xs):
        dev = [min(MAX_DEVIATION, ((x - j / n) * sec) ** 2 / spread2) for j in range(n + 1)]
        if not prev:
            prev = dev
            continue
        gap = (x - xs[i - 1]) * sec
        share = 0.0 if gap < TOGETHER_S else 4.0 * ((gap - TOGETHER_S) / APART_S) ** 2
        if pitches[i] & pitches[i - 1]:
            share += SAME_PITCH
        cur, ptr = [], []
        best, best_j = math.inf, -1         # cheapest earlier position
        for j in range(n + 1):
            if prev[j] + share < best:
                cur.append(prev[j] + share + dev[j])
                ptr.append(j)
            else:
                cur.append(best + dev[j])
                ptr.append(best_j)
            if prev[j] < best:
                best, best_j = prev[j], j
        back.append(ptr)
        prev = cur
    j = min(range(n + 1), key=prev.__getitem__)
    cost, slots = prev[j], [j]
    for ptr in reversed(back):
        j = ptr[j]
        slots.append(j)
    return cost, slots[::-1]


def read(pos, pitches, beat_seconds, compound: bool = False, detail: str = "full",
         beat_ql: Fraction = Fraction(1)):
    """Decode note onsets given in beats.

    beat_seconds(position) is the length of the beat there. Returns (onsets, divisions): the
    grid position of every note as a Fraction of beats, and {beat: parts it is divided into}."""
    pos = np.asarray(pos, dtype=float)
    if not len(pos):
        return [], {}
    base = costs(compound, detail, beat_ql)
    options = list(base)
    odd = {2, 4} if compound else {3, 6}    # the divisions foreign to this kind of beat

    chords = _chords(pos, beat_seconds)
    in_beat: dict[int, list[int]] = {}
    for g, (x, _) in enumerate(chords):
        in_beat.setdefault(int(math.floor(x + 1e-9)), []).append(g)
    beats = sorted(in_beat)
    places = [([chords[g][0] - k for g in in_beat[k]], [{pitches[i] for i in chords[g][1]} for g in in_beat[k]],
               beat_seconds(k)) for k in beats]
    fits = [{n: _fit(*place, n) for n in options} for place in places]

    def change(a, b):
        if a == b:
            return 0.0
        return CHANGE + (CHANGE_FAMILY if a != 1 and b != 1 and (a in odd) != (b in odd) else 0.0)

    prior, path = base, []
    for step in range(PASSES):
        cost = {n: fits[0][n][0] + prior[n] for n in options}
        back = []
        for i in range(1, len(beats)):
            near = beats[i] == beats[i - 1] + 1
            new, ptr = {}, {}
            for n in options:
                ptr[n] = min(options, key=lambda m: cost[m] + (change(m, n) if near else 0.0))
                new[n] = (cost[ptr[n]] + (change(ptr[n], n) if near else 0.0) + fits[i][n][0] + prior[n])
            cost = new
            back.append(ptr)
        n = min(options, key=cost.__getitem__)
        path = [n]
        for ptr in reversed(back):
            n = ptr[n]
            path.append(n)
        path.reverse()
        if step + 1 < PASSES:
            used = dict.fromkeys(options, 1.0)
            for fit, n in zip(fits, path):
                need = max(Fraction(j, n).denominator for j in fit[n][1])
                used[next((m for m in options if m % need == 0), n)] += 1
            total = sum(used.values())
            # how steadily this song is played, measured on the beats themselves: against a steady
            # beat small differences mean something
            off = [abs(x - round(j / n)) / math.hypot(SPREAD_S / sec, SPREAD_BEAT)
                   for (xs, _, sec), fit, n in zip(places, fits, path) for x, j in zip(xs, fit[n][1]) if j in (0, n)]
            steadiness = min(1.0, max(STEADIEST, STEADY_SCALE * float(np.mean(off)))) if off else 1.0
            fits = [{n: _fit(*place, n, steadiness) for n in options} for place in places]
            prior = {n: (1 - SONG_HABIT) * base[n] - SONG_HABIT * math.log(used[n] / total) for n in options}

    onsets: list = [None] * len(pos)
    for k, n, fit in zip(beats, path, fits):
        for g, j in zip(in_beat[k], fit[n][1]):
            for i in chords[g][1]:
                onsets[i] = k + Fraction(j, n)
    return onsets, dict(zip(beats, path))


def triplet_share(onsets) -> float:
    """Of the beats with notes between the beats, the share divided in three (0..1)."""
    inside: dict[int, set] = {}
    for x in onsets:
        k = math.floor(x)
        if x != k:
            inside.setdefault(k, set()).add((x - k).denominator)
    if not inside:
        return 0.0
    return sum(any(d % 3 == 0 for d in ds) for ds in inside.values()) / len(inside)
