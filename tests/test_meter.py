"""Time signature and pulse, for what the beat tracker really reports: python tests/test_meter.py

The tracker often follows the 8th notes of 6/8 or the half notes of 4/4. The bars it hears tell
which, and the sheet must be written in the right meter with bar lines in the right places."""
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


def grid(bpm, bar, notes_per_beat=1, tracked_bar=None, start=0, n=72, **overrides):
    """Beats at ``bpm``; bass notes every ``bar`` beats, the tracker's bars ``tracked_bar`` long."""
    ibi, tracked_bar = 60.0 / bpm, tracked_bar or bar
    notes = []
    for i in range(n * notes_per_beat):
        k = i / notes_per_beat
        down = (k - start) % bar == 0
        notes.append(dict(start=k * ibi, end=(k + .9 / notes_per_beat) * ibi, pitch=36 if down else 60 + i * 5 % 12,
                          velocity=95 if down else 55))
    downbeats = np.arange(start, n, tracked_bar) * ibi
    act = np.zeros(int(n * ibi * 50) + 50)
    act[np.round(downbeats * 50).astype(int)] = 1.0
    info = dict(beats=(np.arange(n) * ibi).tolist(), downbeats=downbeats.tolist(), downbeat_act=act, fps=50, source="beat_this")
    return build_grid(info, notes, n * ibi, overrides), ibi


def signature(g):
    return f"{g.ts_num}/{g.ts_den}"


for bpm in (150, 170, 200, 230):
    for heard in (3, 6):
        for start in (0, 1, 2):
            g, ibi = grid(bpm, 6, tracked_bar=heard, start=start)
            on_threes = ((g.time_of_beat(0) / ibi - start) % 3 + .01) % 3 < .05
            check(f"8th notes at {bpm} in bars of {heard} from beat {start} are 6/8 or 12/8",
                  signature(g) in ("6/8", "12/8") and abs(g.bpm - bpm / 3) < 1 and on_threes, f"{signature(g)} at {g.bpm}")
for bpm in (50, 58, 64):
    g, ibi = grid(bpm, 2, notes_per_beat=4)
    check(f"half notes at {bpm} in bars of two are 4/4", signature(g) == "4/4" and abs(g.bpm - 2 * bpm) < 1, f"{signature(g)} at {g.bpm}")
g, _ = grid(60, 4, notes_per_beat=4)
check("a slow ballad in 4/4 keeps its tempo", signature(g) == "4/4" and abs(g.bpm - 60) < 1, f"{signature(g)} at {g.bpm}")
g, _ = grid(56, 2, notes_per_beat=3)
check("slow 6/8 keeps its tempo", signature(g) == "6/8" and abs(g.bpm - 56) < 1, f"{signature(g)} at {g.bpm}")
g, _ = grid(152, 3, notes_per_beat=2)
check("a waltz with running 8th notes stays 3/4", signature(g) == "3/4" and abs(g.bpm - 152) < 1, f"{signature(g)} at {g.bpm}")
for meter in (2, 3, 4, 5, 7):
    g, _ = grid(100, meter, notes_per_beat=2)
    check(f"plain {meter}/4", signature(g) == f"{meter}/4", signature(g))
g, _ = grid(180, 3, time_signature="3/4")
check("3/4 chosen for fast threes is written as it is played", signature(g) == "3/4" and abs(g.bpm - 180) < 1, f"{signature(g)} at {g.bpm}")
g, _ = grid(130, 6, tracked_bar=3, time_signature="6/8")
check("6/8 chosen for slower 8th notes groups them in threes", signature(g) == "6/8" and abs(g.bpm - 130 / 3) < 1, f"{signature(g)} at {g.bpm}")

print("ALL PASS" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
