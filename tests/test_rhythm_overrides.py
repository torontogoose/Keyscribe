"""Half/double tempo and time signature overrides: python tests/test_rhythm_overrides.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from keyscribe.music.grid import build_grid  # noqa: E402

failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


def song(bpm, meter=4, first_down=0, n=64):
    """One note per beat, a loud bass note on every downbeat."""
    ibi = 60.0 / bpm
    notes = []
    for i in range(n):
        down = (i - first_down) % meter == 0
        notes.append(dict(start=i * ibi, end=i * ibi + 0.8 * ibi, pitch=36 if down else 64, velocity=100 if down else 50))
    act = np.zeros(int(n * ibi * 50) + 50)
    for i in range(first_down, n, meter):
        act[int(round(i * ibi * 50))] = 1.0
    return dict(beats=(np.arange(n) * ibi).tolist(), downbeat_act=act, fps=50, source="beat_this"), notes, n * ibi


def grid(bpm, meter=4, first_down=0, **ov):
    info, notes, dur = song(bpm, meter, first_down)
    return build_grid(info, notes, dur, ov), 60.0 / bpm


# the buttons change the tempo the user sees, whatever the tracker's own tempo was
for bpm in (40, 60, 85, 100, 120, 150, 180, 210):
    auto, _ = grid(bpm)
    for scale in (0.5, 2):
        g, _ = grid(bpm, tempo_scale=scale)
        check(f"{bpm} BPM song x{scale}", abs(g.bpm - auto.bpm * scale) < 0.5, f"{auto.bpm} -> {g.bpm}")

# half time keeps the beats that carry the downbeats
for first in (0, 1, 2, 3):
    g, ibi = grid(120, first_down=first, tempo_scale=0.5)
    k = round(g.time_of_beat(0.0) / ibi)
    check(f"half time keeps the downbeats (first at beat {first})", (k - first) % 2 == 0, f"bar 1 at beat {k}")

# choosing a time signature finds the bars of that meter instead of reusing the wrong meter's phase
for num in (2, 3, 4, 5):
    for first in range(num):
        info, notes, dur = song(110, num, first)
        info["downbeat_act"] = None                      # only the notes tell where the bars are
        g = build_grid(info, notes, dur, dict(time_signature=f"{num}/4"))
        k = round(g.time_of_beat(0.0) * 110 / 60)
        check(f"{num}/4, first downbeat at beat {first}", (k - first) % num == 0 and g.beats_per_bar == num, f"bar 1 at beat {k}")
g, _ = grid(80, 2, time_signature="6/8")
check("6/8 has two beats", g.beats_per_bar == 2 and g.compound)

print("SOME FAILED" if failures else "ALL PASS")
sys.exit(bool(failures))
