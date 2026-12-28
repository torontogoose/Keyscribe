"""Unit checks for the accuracy-setting components (CPU, small inputs)."""
from devpaths import DEV, REPO, TMP  # noqa: E402,F401  (development data location)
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


# 1. beat tracker averages several checkpoints ----------------------------------------------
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

# 2. quality plan descriptions -------------------------------------------------------------
from keyscribe import quality

d = quality.describe({'vocal_models': ['bs', 'mel'], 'beat_models': ['a', 'b', 'c']})
expect(d == ['Vocals: BS-RoFormer + Mel-Band RoFormer', 'Piano: Transkun', 'Beats: Beat This! ×3'], f'describe {d}')
expect(quality.resolve('auto', {'nvidia': True}) == 'high' and quality.resolve(None, {'nvidia': False}) == 'fast'
       and quality.resolve('max', None) == 'max', 'preset resolution')
for pr, w in quality.STAGE_WEIGHTS.items():
    expect(abs(sum(w.values()) - 1.0) < 1e-6, f'{pr} stage weights sum to 1')

# 3. models of earlier versions are cleaned up, the others stay --------------------------------
from keyscribe import engine, paths

with tempfile.TemporaryDirectory() as d:
    folder, models_dir = Path(d), paths.models_dir
    for name in (*engine.UNUSED_FILES, engine.MODELS[0]['file'], 'my-own-file.txt'):
        (folder / name).write_bytes(b'x')
    paths.models_dir = lambda: folder
    engine.remove_unused_models()
    paths.models_dir = models_dir
    expect(sorted(f.name for f in folder.iterdir()) == sorted([engine.MODELS[0]['file'], 'my-own-file.txt']),
           'downloads nothing uses any more are removed, everything else stays')
used = {m['file'] for m in engine.MODELS + engine.EXTRA_MODELS}
expect(not used & set(engine.UNUSED_FILES), 'no model in use is on the clean-up list')

print('ALL PASS' if ok else 'SOME FAILED')
sys.exit(0 if ok else 1)
