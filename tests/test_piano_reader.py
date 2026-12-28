"""Keyscribe's own note reader against Transkun's: python tests/test_piano_reader.py

ml/piano.py feeds the network and reads its scores itself, to average several ways of listening.
With one plain view at level 0 it has to hear what Transkun's own ``transcribe`` hears, on a clean
piano and on a poor recording (where a wrong number of frames once cost a third of the notes)."""
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, fftconvolve, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from devpaths import DEV  # noqa: E402
from keyscribe.audio_io import load_audio  # noqa: E402
from keyscribe.ml.ensemble import agreement  # noqa: E402
from keyscribe.ml.piano import PianoTranscriber  # noqa: E402

warnings.filterwarnings("ignore", module="torch")
failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        failures.append(name)


rng = np.random.default_rng(0)
clean = load_audio(DEV / "testdata" / "gt" / "maple_leaf.wav")[:, :44100 * 12]
echo = rng.normal(size=int(1.2 * 44100)) * np.exp(-np.arange(int(1.2 * 44100)) / (0.25 * 44100))
echo[0] = 8.0
wet = np.stack([fftconvolve(c, echo)[:clean.shape[1]] for c in clean])
poor = sosfilt(butter(4, [200, 3500], "band", fs=44100, output="sos"), wet)
poor = (poor / np.abs(poor).max() * .5 + rng.normal(0, .01, poor.shape)).astype(np.float32)

tr = PianoTranscriber("cpu")
for name, audio in (("clean piano", clean), ("poor recording", poor)):
    with torch.inference_mode():
        events = tr.model.transcribe(torch.from_numpy(np.ascontiguousarray(audio.T)))
    own = [dict(start=e.start, end=e.end, pitch=e.pitch, velocity=e.velocity) for e in events if e.pitch > 0]
    ours, _ = tr.transcribe(audio, 44100, levels=(0.0,))
    same = agreement(ours, own)
    check(f"{name}: the same notes as Transkun's own reader", same > 0.97 and abs(len(ours) - len(own)) < 0.04 * len(own),
          f"{same:.3f}, {len(ours)} and {len(own)} notes")

few, many = tr.transcribe(poor, 44100, levels=(0.0, -2.0))
check("a lower level finds at least as many notes", len(many[0]) >= len(few[0]), f"{len(few[0])} and {len(many[0])}")

print("ALL PASS" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
