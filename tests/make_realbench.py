"""Real piano recordings for tests/bench_piano.py: python tests/make_realbench.py

Fetches 26 clips of 50 s from MAESTRO v3 (concert recordings of a piano that logged every key,
CC BY-NC-SA 4.0) without downloading the 100 GB archive, and makes three worse versions of each:

    clean   the recording itself
    phone   a roomy, narrow-band, noisy, compressed phone recording at 64 kbit/s
    eq      another tone colour and a small room, 128 kbit/s
    band    strings, bass, guitar and drums 9 dB below the piano: what a separation leaves behind

dev00-dev09 come from MAESTRO's validation split (for tuning), test10-test25 from its test split
(for reporting). Needs ffmpeg and fluidsynth with FluidR3_GM.sf2. Output: testdata/real/.
"""
import io
import json
import random
import struct
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf
import soxr
from scipy.signal import butter, fftconvolve, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from devpaths import DEV  # noqa: E402

BASE = "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/"
AUDIO_ZIP = BASE + "maestro-v3.0.0.zip"
OUT = DEV / "testdata" / "real"
SOUNDFONT = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
SR = 44100
CLIP = 50.0


# ---------------------------------------------------------------- fetching
def get(url, first=None, last=None):
    headers = {} if first is None else {"Range": f"bytes={first}-{last}"}
    for attempt in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120).read()
        except OSError:
            if attempt == 3:
                raise


class RemoteFile(io.RawIOBase):
    """Just enough of a file for zipfile to read the archive's directory."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60)
                        .headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0 if whence == 0 else self.pos if whence == 1 else self.size)
        return self.pos

    def readinto(self, buf):
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        data = get(self.url, self.pos, self.pos + n - 1)
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)


def choose(meta):
    """Recordings from every year of the competition, avoiding the same composer twice."""
    rnd = random.Random(5)
    picks = []
    for split, count in (("validation", 10), ("test", 16)):
        by_year: dict = {}
        for i in meta["audio_filename"]:
            if meta["split"][i] == split and meta["duration"][i] > 100:
                by_year.setdefault(meta["year"][i], []).append(i)
        years, composers, got, k = sorted(by_year), set(), [], 0
        while len(got) < count:
            left = [i for i in by_year[years[k % len(years)]] if i not in got]
            k += 1
            left = [i for i in left if meta["canonical_composer"][i] not in composers] or left
            if left:
                got.append(rnd.choice(left))
                composers.add(meta["canonical_composer"][got[-1]])
        picks += [(split, i) for i in got]
    return [(f"{'dev' if split == 'validation' else 'test'}{k:02d}", i) for k, (split, i) in enumerate(picks)]


def fetch(name, i, meta, entry, midi: bytes):
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "truth.json").exists():
        return
    t0 = min(20.0, meta["duration"][i] - 70)
    # the clip is near the start of the file: read only that much of the compressed stream
    name_len, extra_len = struct.unpack("<HH", get(AUDIO_ZIP, entry.header_offset + 26, entry.header_offset + 29))
    start = entry.header_offset + 30 + name_len + extra_len
    raw = get(AUDIO_ZIP, start, start + min(entry.compress_size, int((t0 + CLIP + 1) * 48000 * 4) + 200) - 1)
    if entry.compress_type == zipfile.ZIP_DEFLATED:
        raw = zlib.decompressobj(-15).decompress(raw)
    channels, sr = struct.unpack("<HI", raw[22:28])
    assert struct.unpack("<H", raw[34:36])[0] == 16
    p = raw.find(b"data") + 8
    x = np.frombuffer(raw[p:p + (len(raw) - p) // (2 * channels) * 2 * channels], "<i2").reshape(-1, channels)
    sf.write(folder / "clean.flac", x[int(t0 * sr):int((t0 + CLIP) * sr)], sr)
    notes = [dict(start=n.start - t0, end=n.end - t0, pitch=n.pitch, velocity=n.velocity)
             for n in pretty_midi.PrettyMIDI(io.BytesIO(midi)).instruments[0].notes if t0 <= n.start < t0 + CLIP - 0.1]
    title = f"{meta['canonical_composer'][i]} - {meta['canonical_title'][i]}"
    (folder / "truth.json").write_text(json.dumps(dict(title=title, year=meta["year"][i], notes=notes)))
    print(name, title, f"({len(notes)} notes)", flush=True)


# ---------------------------------------------------------------- worse versions
def rms(x):
    return float(np.sqrt(np.mean(x ** 2)) + 1e-12)


def filt(x, order, freq, kind):
    return sosfilt(butter(order, freq, btype=kind, fs=SR, output="sos"), x, axis=0).astype(np.float32)


def mp3(x, kbps, tmp):
    a, b, c = f"{tmp}/a.wav", f"{tmp}/b.mp3", f"{tmp}/c.wav"
    sf.write(a, x, SR)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a, "-b:a", f"{kbps}k", b], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", b, "-ar", str(SR), "-ac", "2", c], check=True)
    y = sf.read(c, dtype="float32", always_2d=True)[0][:len(x)]
    return np.pad(y, ((0, len(x) - len(y)), (0, 0)))


def room(x, rng, seconds, wet):
    n = int(seconds * SR)
    tail = rng.normal(size=(n, 2)) * np.exp(-6.9 * np.arange(n) / n)[:, None]
    tail[:int(0.012 * SR)] = 0
    tail = filt(tail, 1, 5000, "low")
    h = tail * wet / np.sqrt((tail ** 2).sum(0))
    h[0] = 1
    return np.stack([fftconvolve(x[:, c], h[:, c])[:len(x)] for c in (0, 1)], 1).astype(np.float32)


def band(notes, rng, n, tmp):
    """Other instruments playing along with the harmony of the piano."""
    pm = pretty_midi.PrettyMIDI()
    strings, bass, guitar = (pretty_midi.Instrument(p) for p in ([48, 89, 50][rng.integers(3)], 33, 25))
    drums = pretty_midi.Instrument(0, is_drum=True)
    note = pretty_midi.Note
    step, t, k = float(rng.uniform(0.42, 0.62)), 0.0, 0
    while t < n / SR:
        if k % 4 == 0:
            now = [q for q in notes if q["start"] < t + 4 * step and q["end"] > t]
            if now:
                low = min(q["pitch"] for q in now)
                bass.notes.append(note(85, 28 + (low - 28) % 12, t, t + 3.6 * step))
                for pc in sorted({q["pitch"] % 12 for q in now})[:3]:
                    strings.notes.append(note(70, 60 + pc, t, t + 4 * step))
        now = [q for q in notes if q["start"] < t + step and q["end"] > t]
        if now:
            pitch = now[rng.integers(len(now))]["pitch"]
            guitar.notes.append(note(70, 52 + (pitch - 52) % 12, t + step / 2, t + step * 1.4))
        drums.notes += [note(70, 42, t, t + 0.05), note(85, {0: 36, 2: 38}.get(k % 4, 42), t, t + 0.1)]
        t += step
        k += 1
    pm.instruments += [strings, bass, guitar, drums]
    pm.write(f"{tmp}/band.mid")
    subprocess.run(["fluidsynth", "-ni", "-g", "0.6", "-r", str(SR), "-F", f"{tmp}/band.wav", SOUNDFONT,
                    f"{tmp}/band.mid"], check=True, capture_output=True)
    y = sf.read(f"{tmp}/band.wav", dtype="float32", always_2d=True)[0][:n]
    return np.pad(y, ((0, n - len(y)), (0, 0)))


def degrade(name):
    folder = OUT / name
    notes = json.loads((folder / "truth.json").read_text())["notes"]
    x, sr = sf.read(folder / "clean.flac", dtype="float32", always_2d=True)
    if sr != SR:
        x = soxr.resample(x, sr, SR).astype(np.float32)
    rng = np.random.default_rng(int(name[-2:]))

    def save(cond, y):
        sf.write(folder / f"{cond}.flac", y / np.abs(y).max() * 0.85, SR)

    with tempfile.TemporaryDirectory() as tmp:
        y = room(x, rng, rng.uniform(0.5, 1.1), rng.uniform(0.6, 1.1))
        y = filt(y, 2, [rng.uniform(120, 220), rng.uniform(4500, 7500)], "band")
        y = np.tanh(y / rms(y) * 0.22) / 2.2
        y = y + rng.normal(size=y.shape).astype(np.float32) * rms(y) * 10 ** (-24 / 20)
        save("phone", mp3(y * 3, 64, tmp))
        y = x.copy()
        for _ in range(5):
            f, gain = np.exp(rng.uniform(np.log(120), np.log(6000))), 10 ** (rng.uniform(-10, 8) / 20) - 1
            y = y + gain * filt(y, 1, [f / 1.35, f * 1.35], "band")
        y = room(y, rng, 0.35, 0.35)
        save("eq", mp3(y / np.abs(y).max() * 0.8, 128, tmp))
        b = band(notes, rng, len(x), tmp)
        save("band", x + b * rms(x) / rms(b) * 10 ** (-9 / 20))


def main():
    meta = json.loads(get(BASE + "maestro-v3.0.0.json"))
    midis = zipfile.ZipFile(io.BytesIO(get(BASE + "maestro-v3.0.0-midi.zip")))
    midi_of = {n.split("/", 1)[-1]: n for n in midis.namelist()}
    archive = zipfile.ZipFile(io.BufferedReader(RemoteFile(AUDIO_ZIP), 1 << 21))
    entry_of = {e.filename.split("/", 1)[-1]: e for e in archive.infolist()}
    picks = choose(meta)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda p: fetch(p[0], p[1], meta, entry_of[meta["audio_filename"][p[1]]],
                                    midis.read(midi_of[meta["midi_filename"][p[1]]])), picks))
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(degrade, [name for name, _ in picks]))


if __name__ == "__main__":
    main()
