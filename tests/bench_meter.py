"""Time signature and bar lines on printed songs: python tests/bench_meter.py make|beats|score

Songs from the OpenScore Lieder corpus (CC0) in 4/4, 3/4, 2/4 and 6/8 are performed with a drifting
tempo and rendered with FluidSynth, piano and voice together. Beat This! hears the audio, and
build_grid decides pulse, meter and bar lines from its beats and the piano's true notes.

    make    render the songs ("dev" for tuning, "test" for reporting) into testdata/meter/
    beats   run the beat tracker on them (about 10 s a song), cached next to the audio
    score   share of songs with the right time signature, and F1 of the bar lines (100 ms)

Needs dl/lieder.zip: https://codeload.github.com/OpenScore/Lieder/zip/refs/heads/main, and
models/beat_this-final0.ckpt. Pass a number to do only part of the songs: ``make 0/4``.
"""
import io
import json
import random
import re
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from devpaths import DEV  # noqa: E402

OUT = DEV / "testdata" / "meter"
SOUNDFONT = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
SECONDS = 38
SETS = {"dev": 112, "test": 56}
SHARE = {"4/4": 8, "3/4": 8, "2/4": 6, "6/8": 6}       # songs of each kind out of 28
QUARTERS = {"4/4": (72, 120), "3/4": (72, 120), "2/4": (66, 108), "6/8": (75, 120)}     # per minute


def musicxml(archive, name):
    with zipfile.ZipFile(io.BytesIO(archive.read(name))) as z:
        inner = next(n for n in z.namelist() if n.endswith(".xml") and "META" not in n)
        return z.read(inner).decode("utf-8", "replace")


def perform(text, ts, seed):
    """(PrettyMIDI, truth) of the first SECONDS of a song, or None if it does not suit."""
    import music21 as m21
    import pretty_midi

    parts = list(m21.converter.parse(text, format="musicxml").parts)
    if len(parts) < 3:
        return None
    rng = random.Random(seed)
    quarter = 60 / rng.uniform(*QUARTERS[ts])
    bar = float(m21.meter.TimeSignature(ts).barDuration.quarterLength)
    pickup = float(parts[-1].getElementsByClass("Measure")[0].highestTime) % bar
    grid = np.arange(0, 400, .25)
    pace = 1 + .06 * np.sin(grid / 9 + rng.uniform(0, 6))
    clock = .4 + np.concatenate([[0], np.cumsum(.25 * quarter * pace)[:-1]])

    def at(ql):
        return float(np.interp(ql, grid, clock))

    piano, voice, notes = pretty_midi.Instrument(0), pretty_midi.Instrument(53), []
    for i, part in enumerate(parts):
        hand = i >= len(parts) - 2
        for el in part.stripTies().flatten().notes:
            if el.duration.isGrace or el.quarterLength <= 0 or isinstance(el, m21.harmony.ChordSymbol):
                continue
            on = float(el.offset)
            if at(on) > SECONDS:
                continue
            for p in el.pitches:
                start = at(on) + rng.gauss(0, .012)
                end = max(start + .08, at(on + float(el.quarterLength)) - .02)
                vel = int(np.clip(rng.gauss(64, 6) + (8 if (on - pickup) % bar < 1e-6 else 0), 20, 110))
                (piano if hand else voice).notes.append(pretty_midi.Note(vel, p.midi, start, end))
                if hand:
                    notes.append(dict(start=start, end=end, pitch=p.midi, velocity=vel))
    if len(notes) < 40:
        return None
    midi = pretty_midi.PrettyMIDI()
    midi.instruments = [piano, voice]
    bars = [at(pickup + k * bar) for k in range(100)]
    return midi, dict(ts=ts, bars=[t for t in bars if t < SECONDS], notes=sorted(notes, key=lambda n: n["start"]))


def make(part, parts):
    archive = zipfile.ZipFile(DEV / "dl" / "lieder.zip")
    names = sorted(n for n in archive.namelist() if n.endswith(".mxl"))
    random.Random(7).shuffle(names)
    OUT.mkdir(parents=True, exist_ok=True)
    # each part of the job has its own songs, so parts can run side by side
    want = Counter({(s, ts): n * SETS[s] // 28 // parts for s in SETS for ts, n in SHARE.items()})
    for name in names[part::parts]:
        text = musicxml(archive, name)
        kinds = {"/".join(m) for m in re.findall(r"<beats>(\d+)</beats>\s*<beat-type>(\d+)</beat-type>", text)}
        ts = kinds.pop() if len(kinds) == 1 else None
        which = next((s for s in SETS if want[s, ts] > 0), None)
        if which is None:
            continue
        try:
            made = perform(text, ts, name)
        except Exception as exc:
            print("skipped", name, exc)
            continue
        if made is None:
            continue
        stem = OUT / f"{which}_{ts.replace('/', '')}_{part}_{want[which, ts]}"
        made[0].write(str(stem) + ".mid")
        subprocess.run(["fluidsynth", "-ni", "-g", "0.7", "-r", "44100", "-F", str(stem) + ".wav", SOUNDFONT,
                        str(stem) + ".mid"], check=True, capture_output=True)
        Path(str(stem) + ".json").write_text(json.dumps(dict(made[1], name=name)))
        want[which, ts] -= 1
        print(stem.name, name, flush=True)
        if not +want:
            break


def beats(part, parts):
    from keyscribe.audio_io import load_audio
    from keyscribe.ml.beats import BeatTracker

    tracker = BeatTracker([DEV / "models" / "beat_this-final0.ckpt"], "cpu")
    for f in sorted(OUT.glob("*.wav"))[part::parts]:
        out = f.with_suffix(".beats")
        if not out.exists():
            out.write_text(json.dumps(tracker.track(load_audio(f), 44100), default=lambda a: a.tolist()))
            print(f.stem, flush=True)


def score():
    from keyscribe.music.grid import build_grid

    for which in SETS:
        table, bar_f = Counter(), []
        for f in sorted(OUT.glob(f"{which}_*.beats")):
            truth = json.loads(f.with_suffix(".json").read_text())
            g = build_grid(json.loads(f.read_text()), truth["notes"], SECONDS)
            table[truth["ts"], f"{g.ts_num}/{g.ts_den}"] += 1
            true = np.array(truth["bars"])
            got = np.array([g.time_of_beat(k * g.beats_per_bar) for k in range(-1, 100)])
            got = got[(got > true[0] - .2) & (got < true[-1] + .2)]
            hits = sum(np.abs(true - t).min() < .1 for t in got)
            bar_f.append(2 * hits / (len(true) + len(got)))
        if bar_f:
            right = sum(n for (a, b), n in table.items() if a == b)
            print(f"{which}: {len(bar_f)} songs, time signature right {100 * right / len(bar_f):.1f} %, "
                  f"bar lines F1 {100 * np.mean(bar_f):.1f} %")
            for ts in SHARE:
                print(f"   {ts} read as " + ", ".join(f"{b} ×{n}" for (a, b), n in table.most_common() if a == ts))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    k, n = (int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "0/1").split("/"))
    {"make": lambda: make(k, n), "beats": lambda: beats(k, n), "score": score}.get(what, lambda: print(__doc__))()
