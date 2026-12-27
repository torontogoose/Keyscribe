"""The sung pitch contour stays on the recording's clock in long songs.

    python tests/test_melody_timing.py

CREPE runs on 30 second chunks. A tone that changes pitch every second is tracked with a stand-in
network (the strongest spectral peak), so the test is about frame times, not about CREPE itself.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torchcrepe

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from keyscribe.ml import melody  # noqa: E402

SR = 16000
ok = True


def expect(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    ok = ok and bool(cond)


def fake_predict(seg, sr, hop_length=160, pad=True, **_kw):
    """Frame layout of torchcrepe.predict: one centered 1024-sample frame per hop, both ends included."""
    x = np.pad(seg[0].numpy(), (512, 512))
    n = seg.shape[1] // hop_length + 1
    f = np.array([np.argmax(np.abs(np.fft.rfft(x[k * hop_length:k * hop_length + 1024] * np.hanning(1024), 4096)))
                  for k in range(n)]) * sr / 4096
    return torch.from_numpy(f.astype(np.float32))[None], torch.ones(1, n)


def main():
    frames = sum(len(b) for b in torchcrepe.preprocess(torch.zeros(1, SR * 30), SR, 160, 512, "cpu", True))
    expect(frames == 3001, f"torchcrepe returns both edge frames ({frames} for 30 s)")
    torchcrepe.predict = fake_predict
    for secs in (0.03, 12.0, 30.0, 95.5):
        t = np.arange(int(secs * SR)) / SR
        midi = 60 + (t.astype(int) % 5) * 2
        x = 0.3 * np.sin(2 * np.pi * np.cumsum(440 * 2 ** ((midi - 69) / 12)) / SR).astype(np.float32)
        r = melody.track_pitch(x[None], SR, "cpu")
        expect(len(r["f0"]) == len(r["rms"]) == len(r["periodicity"]) == len(x) // 160 + 1, f"{secs} s: one value per 10 ms")
        if secs < 1:
            continue
        got = np.round(r["f0"])
        late = [np.flatnonzero(got[s * 100 - 20:s * 100 + 21] == 60 + (s % 5) * 2)[0] - 20 for s in range(1, int(secs))]
        expect(max(abs(v) for v in late) <= 2, f"{secs} s: pitch changes land on time (worst {max(late, key=abs) * 10} ms)")
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
