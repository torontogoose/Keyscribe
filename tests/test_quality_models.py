"""Unit checks for the accuracy-setting components (CPU, small inputs)."""
from devpaths import DEV, REPO, TMP  # noqa: E402,F401  (development data location)
import io
import json
import pickle
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))

import numpy as np

ok = True


def expect(cond, msg):
    global ok
    print(('PASS ' if cond else 'FAIL ') + msg)
    ok &= bool(cond)


# 1. the hFT loader refuses anything but the expected classes -------------------------------
from keyscribe.ml import hft
from keyscribe.ml.runtime import ModelLoadError


class Evil:
    def __reduce__(self):
        import os
        return (os.system, ('echo pwned > ' + str(TMP / 'ks_pwned'),))


with tempfile.TemporaryDirectory() as d:
    bad = Path(d) / 'evil.pkl'
    bad.write_bytes(pickle.dumps(Evil()))
    try:
        hft.load_model(bad, 'cpu')
        expect(False, 'malicious pickle rejected')
    except ModelLoadError:
        expect(not Path(f'{TMP}/ks_pwned').exists(), 'malicious pickle rejected without running code')
    junk = Path(d) / 'junk.pkl'
    junk.write_bytes(b'\x80\x04junk')
    try:
        hft.load_model(junk, 'cpu')
        expect(False, 'junk rejected')
    except ModelLoadError:
        expect(True, 'damaged hFT file reported as ModelLoadError')

# 2. hFT posterior decoding matches the reference implementation's rules -------------------
on = np.zeros((40, 88), np.float32); off = np.zeros_like(on); mpe = np.zeros_like(on); vel = np.zeros((40, 88), np.int16)
on[5, 39] = 0.9; on[4, 39] = 0.6; on[6, 39] = 0.3          # peak at frame 5 (pitch 60)
mpe[5:15, 39] = 0.8                                        # active until frame 15
vel[5, 39] = 80
on[20, 39] = 0.8; mpe[20:30, 39] = 0.9; off[26, 39] = 0.7; vel[20, 39] = 70   # second note ends at offset 26
notes = hft.posteriors_to_notes(on, off, mpe, vel)
hop = 256 / 16000
expect(len(notes) == 2 and notes[0]['pitch'] == 60 and abs(notes[0]['end'] - 15 * hop) < 1e-6
       and abs(notes[1]['end'] - 26 * hop) < 0.01 and notes[0]['start'] < 5 * hop, f'hFT note decoding {notes}')

# 3. voting ------------------------------------------------------------------------------------
from keyscribe.ml.ensemble import agreement, vote, weigh

rng = np.random.default_rng(0)
truth = [{'start': float(t), 'end': float(t) + 0.4, 'pitch': int(p), 'velocity': 64}
         for t, p in zip(np.sort(rng.uniform(0, 60, 300)), rng.integers(30, 90, 300))]


def noisy(drop, add, jitter, seed):
    r = np.random.default_rng(seed)
    out = [dict(n, start=n['start'] + r.normal(0, jitter)) for n in truth if r.random() > drop]
    out += [{'start': float(r.uniform(0, 60)), 'end': 99.0, 'pitch': int(r.integers(30, 90)), 'velocity': 30}
            for _ in range(int(add * len(truth)))]
    return out


runs = [noisy(0.05, 0.05, 0.01, s) for s in range(3)]
merged = vote(runs, threshold=2)
expect(agreement(merged, truth) > max(agreement(r, truth) for r in runs), 'majority vote beats each noisy run')
expect(agreement(truth, truth) == 1.0 and agreement(truth, []) == 0.0, 'agreement bounds')

# Transkun's levels weighed with the other models: C4 certain, E4 doubtful, G4 very doubtful
def note(pitch, start=1.0, end=2.0):
    return {'start': start, 'end': end, 'pitch': pitch, 'velocity': 64}


readings = {-0.5: [note(60)], -2.0: [note(60), note(64)], -2.5: [note(60, start=1.03), note(64), note(67)]}
expect([n['pitch'] for n in weigh(readings, -2.0)] == [60, 64], 'without other models the threshold decides')
prob = np.full((200, 88), 1e-4, np.float32)
expect([n['pitch'] for n in weigh(readings, -2.0, (prob, hop))] == [60],
       'a doubtful note hFT does not hear is dropped, a certain one stays')
prob[62, 67 - 21] = prob[62, 64 - 21] = 0.99
got = weigh(readings, -2.0, (prob, hop))
expect([n['pitch'] for n in got] == [60, 64, 67], 'a very doubtful note hFT hears clearly is kept')
expect(got[0]['start'] == 1.0 and all(n['end'] == 2.0 for n in got), "times and lengths are Transkun's")
expect([n['pitch'] for n in weigh(readings, -2.0, None, [note(60), note(67)])] == [60, 67], 'Aria-AMT moves notes both ways')
expect(len(weigh({-2.0: [note(60, 1.0, 3.0), note(60, 1.5, 3.0)]}, -2.0)) == 2
       and weigh({-2.0: [note(60, 1.0, 3.0), note(60, 1.5, 3.0)]}, -2.0)[0]['end'] == 1.5, 'one key never overlaps itself')
same = [n for n in merged if n['pitch'] == merged[0]['pitch']]
expect(all(a['end'] <= b['start'] + 1e-9 for a, b in zip(same, same[1:])), 'merged notes never overlap per pitch')

# 4. beat tracker averages several checkpoints ----------------------------------------------
from keyscribe.audio_io import load_audio
from keyscribe.ml.beats import BeatTracker

ck = Path(f'{TMP}/beat_this_random.ckpt')
if ck.exists():
    audio = load_audio(f'{DEV}/testdata/gt/maple_leaf.wav')[:, :44100 * 12]
    one = BeatTracker(ck, 'cpu').track(audio, 44100)
    three = BeatTracker([ck, ck, ck], 'cpu').track(audio, 44100)
    expect(three['models'] == 3 and np.allclose(one['beat_act'], three['beat_act'], atol=1e-5),
           'three identical checkpoints average to the single result')
    mixed = BeatTracker([ck, Path('/nonexistent.ckpt')], 'cpu')
    expect(len(mixed.models) == 1, 'missing checkpoints are skipped')
else:
    print('SKIP beat tracker (no test checkpoint)')

# 5. quality plan descriptions -------------------------------------------------------------
from keyscribe import quality

d = quality.describe({'vocal_models': ['bs', 'mel'], 'transkun_views': 3, 'hft': True, 'aria': True,
                      'beat_models': ['a', 'b', 'c']})
expect(d == ['Vocals: BS-RoFormer + Mel-Band RoFormer', 'Piano: Transkun ×3 + hFT-Transformer + Aria-AMT',
             'Beats: Beat This! ×3'], f'describe {d}')
expect(quality.resolve('auto', {'nvidia': True}) == 'high' and quality.resolve(None, {'nvidia': False}) == 'fast'
       and quality.resolve('max', None) == 'max', 'preset resolution')
for pr, w in quality.STAGE_WEIGHTS.items():
    expect(abs(sum(w.values()) - 1.0) < 1e-6, f'{pr} stage weights sum to 1')

print('ALL PASS' if ok else 'SOME FAILED')
sys.exit(0 if ok else 1)
