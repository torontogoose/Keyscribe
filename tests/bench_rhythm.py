"""Rhythm reading on real performances: python tests/bench_rhythm.py [--verbose]

Uses the (n)ASAP dataset: concert performances matched note by note to the printed scores. Get it
next to the other development data (docs/TESTING.md):

    git clone --depth 1 https://github.com/CPJKU/asap-dataset dl/asap-dataset

The beats are the dataset's (so only the rhythm between them is measured), blurred like a beat
tracker's: rounded to 20 ms frames with 6 ms of jitter. One performance of each piece is read.
Reported: notes whose start is written at the right place in the beat, notes with the right start
and length before the hands are arranged, and chords torn apart. Grace notes are not counted.
"""
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from devpaths import DEV  # noqa: E402
from keyscribe.music.grid import Grid, _subdivision  # noqa: E402
from keyscribe.music.quantize import quantize_piano  # noqa: E402

ROOT = DEV / "dl" / "asap-dataset"


def table(path, sep=","):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=sep))


def load(alignment: Path):
    """(beat times, notes with their printed position 'at' and end 'to' in beats) or None."""
    folder = alignment.parent
    perf = folder.name.replace("_note_alignments", "")
    beats = np.array([float(line.split("\t")[0]) for line in open(folder.parent / f"{perf}_annotations.txt")])
    score = {r["id"]: r for r in table(folder / "parangonada_data" / "part.csv")}
    played = {r["id"]: r for r in table(folder / "parangonada_data" / "ppart.csv")}
    if len(beats) < 20 or np.any(np.diff(beats) <= 0):
        return None
    # printed position of every annotated beat
    printed = np.full(len(beats), np.nan)
    for r in score.values():
        if float(r.get("last_beat") or -10) > -5:
            i = int(np.argmin(np.abs(beats - float(r["last_beat_ref"]))))
            if abs(beats[i] - float(r["last_beat_ref"])) < 0.002:
                printed[i] = float(r["last_beat"])
    known = np.flatnonzero(~np.isnan(printed))
    if len(known) < 0.7 * len(beats):
        return None
    beats, printed = beats[known[0]:known[-1] + 1], printed[known[0]:known[-1] + 1]
    known = np.flatnonzero(~np.isnan(printed))
    count = np.arange(len(beats))
    printed = np.interp(count, known, printed[known])
    if np.any(np.diff(printed) <= 0):
        return None
    notes = []
    for r in table(alignment, "\t"):
        s, p = score.get(r["xml_id"]), played.get(r["midi_id"])
        if not s or not p:
            continue
        on, dur, t = float(s["onset_beat"]), float(s["duration_beat"]), float(p["onset_sec"])
        if printed[0] <= on < printed[-1] and beats[0] - 0.1 <= t <= beats[-1]:
            notes.append(dict(start=t, end=t + float(p["duration_sec"]), pitch=int(float(p["pitch"])), grace=dur == 0,
                              at=np.interp(on, printed, count), to=np.interp(on + dur, printed, count)))
    if len(notes) < 100:
        return None
    at = np.array([n["at"] for n in notes])
    heard = np.interp([n["start"] for n in notes], beats, count)
    if np.abs(at * 24 - np.round(at * 24)).mean() > 0.02 or np.median(np.abs(heard - at)) > 0.1:
        return None         # the annotation does not follow the printed beats
    return beats, sorted(notes, key=lambda n: (n["start"], n["pitch"]))


def measure(beats, notes):
    rng = np.random.default_rng(len(notes))
    at, to = (np.array([n[k] for n in notes]) for k in ("at", "to"))
    beats = np.round((beats + rng.normal(0, 0.006, len(beats))) * 50) / 50
    beats = np.maximum.accumulate(beats) + np.arange(len(beats)) * 1e-6
    start = np.array([n["start"] for n in notes]) + rng.normal(0, 0.006, len(notes))
    end = np.maximum(np.array([n["end"] for n in notes]) + rng.normal(0, 0.03, len(notes)), start + 0.03)
    bpm = 60 / np.median(np.diff(beats))
    if bpm > 165:           # Keyscribe's own choice of beat (music/grid.py)
        beats, at, to = beats[::2], at / 2, to / 2
    elif bpm < 48:
        beats, at, to = np.sort(np.r_[beats, (beats[1:] + beats[:-1]) / 2]), at * 2, to * 2
    kind = _subdivision(beats, [dict(n, start=s) for n, s in zip(notes, start)])
    tail = beats[-1] + (beats[-1] - beats[-2]) * np.arange(1, 40)
    triple = kind == "ternary"
    grid = Grid(beats=np.r_[beats, tail].tolist(), bar_start=0, beats_per_bar=4, pickup_beats=0,
                ts_num=12 if triple else 4, ts_den=8 if triple else 4, compound=triple, subdivision=kind, bpm=100.0)
    p0 = np.maximum(grid.beat_pos(start), 0)
    p1 = np.maximum(grid.beat_pos(end), p0 + 0.05)
    on, off = quantize_piano(p0, p1, [n["pitch"] for n in notes], grid)
    on, off = np.array([float(x) for x in on]), np.array([float(x) for x in off])
    real = np.array([not n["grace"] for n in notes])
    right = np.abs(on - at) < 0.02
    length = np.abs((off - on) - (to - at)) < 0.02
    o = np.lexsort((on, at))
    chord = (np.diff(at[o]) < 1e-6) & real[o][1:] & real[o][:-1]
    torn = (np.abs(np.diff(on[o])) > 1e-6)[chord].mean() if chord.any() else 0.0
    return 100 * right[real].mean(), 100 * (right & length)[real].mean(), 100 * torn, kind


def main():
    if not ROOT.is_dir():
        raise SystemExit(__doc__)
    pieces: dict[Path, Path] = {}
    for f in sorted(ROOT.rglob("note_alignment.tsv")):
        pieces.setdefault(f.parent.parent, f)
    rows = []
    for folder, f in pieces.items():
        data = load(f)
        if data is None:
            continue
        rows.append(measure(*data))
        if "--verbose" in sys.argv:
            print("%-62s start %5.1f  start+length %5.1f  torn chords %4.1f  %s" % (folder.relative_to(ROOT), *rows[-1]), flush=True)
    print("%d pieces: start %.1f %%, start and length %.1f %%, torn chords %.1f %%"
          % (len(rows), *np.mean([r[:3] for r in rows], axis=0)))


if __name__ == "__main__":
    main()
