"""Reading rhythm from played notes (music/rhythm.py): python tests/test_rhythm.py"""
import sys
from fractions import Fraction as F
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from keyscribe.music import rhythm  # noqa: E402
from keyscribe.music.grid import _subdivision  # noqa: E402

ok = True


def expect(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    ok = ok and bool(cond)


def play(pattern, beats=16, bpm=90, jitter=0.010, spread=0.0, seed=0):
    """pattern: positions in one beat, each with its pitches. Returns (true positions, played, pitches)."""
    rng = np.random.default_rng(seed)
    true, pos, pitch = [], [], []
    for b in range(beats):
        for x, ps in pattern:
            t = rng.normal(0, jitter)
            for i, p in enumerate(ps):
                true.append(b + F(x))
                pos.append(b + float(F(x)) + (t + i * spread) * bpm / 60)
                pitch.append(p)
    return true, np.maximum(pos, 0), pitch


def right(true, got):
    return np.mean([a == b for a, b in zip(true, got)])


def main():
    line = [60, 64, 67, 72, 76, 79, 84, 88]
    for name, n, bpm in (("eighths", 2, 120), ("triplets", 3, 100), ("sixteenths", 4, 100), ("sextuplets", 6, 70),
                         ("32nds", 8, 60)):
        true, pos, pitch = play([(F(i, n), [line[i]]) for i in range(n)], bpm=bpm)
        got, _ = rhythm.read(pos, pitch, lambda _: 60 / bpm)
        expect(right(true, got) > 0.97, f"{name} at {bpm} BPM ({right(true, got):.0%})")
    true, pos, pitch = play([(0, [48, 60, 64, 67, 72])], jitter=0.005, spread=0.012)
    got, _ = rhythm.read(pos, pitch, lambda _: 60 / 90)
    expect(right(true, got) == 1, "a chord rolled over 48 ms stays one chord")
    true, pos, pitch = play([(0, [60]), (F(1, 4), [60]), (F(1, 2), [60]), (F(3, 4), [60])], bpm=150, jitter=0.012)
    got, _ = rhythm.read(pos, pitch, lambda _: 60 / 150)
    expect(len(set(got)) == len(got), "fast repeated notes are never merged")
    true, pos, pitch = play([(0, [48, 72]), (F(1, 3), [74]), (F(1, 2), [55]), (F(2, 3), [76])], bpm=80, jitter=0.006)
    got, _ = rhythm.read(pos, pitch, lambda _: 60 / 80)
    expect(right(true, got) > 0.95, f"three against two in the two hands ({right(true, got):.0%})")
    true, pos, pitch = play([(F(i, 4), [line[i]]) for i in range(4)])
    got, _ = rhythm.read(pos, pitch, lambda _: 60 / 90, detail="simple")
    expect(all(x.denominator <= 3 for x in got), "simple detail writes nothing shorter than eighths and triplets")
    got, _ = rhythm.read(pos, pitch, lambda _: 60 / 90, beat_ql=F(1, 2))
    expect(all((x / 2 * 24).denominator == 1 for x in got), "every position fits the sheet's finest grid in 3/8")
    expect(rhythm.read([], [], lambda _: 0.5) == ([], {}), "no notes")

    def kind(pattern, bpm):
        _, pos, pitch = play(pattern, beats=32, bpm=bpm)
        return _subdivision(np.arange(34) * 60 / bpm, [dict(start=p * 60 / bpm, pitch=q) for p, q in zip(pos, pitch)])

    six = [(F(i, 6), [line[i]]) for i in range(6)]
    expect(kind(six, 78) == "ternary", "running sixteenths in 12/8 are heard as a triple beat")
    expect(kind([(0, [60]), (F(1, 2), [64])], 100) == "binary", "eighths are a duple beat")
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
