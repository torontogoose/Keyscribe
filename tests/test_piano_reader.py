"""How sure of a note to be (ml/piano.py): python tests/test_piano_reader.py

At level 0 Keyscribe must write exactly the notes of Transkun's own ``transcribe``, on a clean piano
and on a poor recording. Lower levels only add notes, higher ones only drop some, and the pedal
stays the same."""
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, fftconvolve, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from devpaths import DEV  # noqa: E402
from keyscribe.audio_io import load_audio  # noqa: E402
from bench_piano import score_notes  # noqa: E402
from keyscribe.ml.piano import PianoTranscriber, agreed  # noqa: E402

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
    ours, _ = tr.transcribe(audio, 44100)
    same = score_notes(own, ours)[2]
    check(f"{name}: the same notes as Transkun's own reader", same > 0.999 and len(ours) == len(own),
          f"{same:.3f}, {len(ours)} and {len(own)} notes")

few, normal, many = ([n for n in tr.transcribe(poor, 44100, level=v)[0]] for v in (3.0, 0.0, -3.0))
check("a lower level writes more notes, a higher one fewer", len(few) < len(normal) < len(many),
      f"{len(few)}, {len(normal)} and {len(many)}")
check("...the same ones and more", score_notes(few, normal)[1] > 0.97 and score_notes(normal, many)[1] > 0.97)
_, pedal = tr.transcribe(clean, 44100)
_, pedal_low = tr.transcribe(clean, 44100, level=-3.0)
check("the pedal does not depend on the level", pedal == pedal_low, f"{len(pedal)} and {len(pedal_low)}")

shifted = tr.transcribe(poor, 44100, shift=2.75)[0]
check("a shifted pass writes the recording's own times", score_notes(normal, shifted)[2] > 0.9,
      f"{score_notes(normal, shifted)[2]:.3f}")
both = agreed([normal, shifted])
check("two passes keep only notes of the first that both found",
      all(n in normal for n in both) and score_notes(shifted, both)[0] > 0.99 and len(both) <= len(shifted),
      f"{len(normal)} and {len(shifted)} give {len(both)}")

print("ALL PASS" if not failures else f"FAILED: {failures}")
sys.exit(1 if failures else 0)
