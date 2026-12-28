"""Piano transcription with Transkun v2 (Yan & Duan, ISMIR 2024)."""
from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

from .runtime import free_memory, get_device

log = logging.getLogger("keyscribe.piano")


def _transkun_files():
    import transkun

    base = Path(transkun.__file__).resolve().parent / "pretrained"
    return base / "2.0.pt", base / "2.0.conf"


def transkun_available() -> bool:
    try:
        w, c = _transkun_files()
        return w.is_file() and c.is_file()
    except Exception:
        return False


def agreed(passes: list[list[dict]], tol: float = 0.05) -> list[dict]:
    """The notes of the first pass that every other pass found too (same key, start within ``tol`` s)."""
    first, *others = passes
    for notes in others:
        starts: dict[int, list[float]] = {}
        for n in notes:
            starts.setdefault(n["pitch"], []).append(n["start"])
        first = [n for n in first if any(abs(n["start"] - s) <= tol for s in starts.get(n["pitch"], ()))]
    return first


class PianoTranscriber:
    def __init__(self, device_pref: str = "auto", weight: Path | None = None, conf: Path | None = None):
        import moduleconf
        import torch

        dw, dc = _transkun_files()
        weight = Path(weight or dw)
        conf_path = Path(conf or dc)
        self.device = get_device(device_pref)
        manager = moduleconf.parseFromFile(str(conf_path))
        TransKun = manager["Model"].module.TransKun
        model = TransKun(conf=manager["Model"].config)
        ckpt = torch.load(str(weight), map_location="cpu", weights_only=False)
        state = ckpt.get("best_state_dict") or ckpt.get("state_dict")
        model.load_state_dict(state, strict=False)
        model.eval()
        self.model = model.to(self.device)
        self.fs = int(model.fs)

    def transcribe(self, audio: np.ndarray, sr: int, progress=None, level: float = 0.0, shift: float = 0.0):
        """audio: [C, N] float32. Returns (notes, pedals).

        notes: list of dicts {start, end, pitch, velocity}
        pedals: list of dicts {start, end, kind: 'sustain'|'soft', value}

        ``level`` is how sure the network must be of a note: 0 is its own judgement, below 0 it
        writes doubtful notes too, above 0 fewer.
        ``shift`` puts that many seconds of silence in front, so that the network cuts the recording
        into its 16-second windows at other places (the times returned are the recording's own).
        """
        import torch

        from ..audio_io import resample

        if audio.ndim == 1:
            audio = audio[None]
        x = resample(audio, sr, self.fs)
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        if peak < 1e-4:
            return [], []
        lead = int(round(shift * self.fs))
        shift = lead / self.fs
        x = np.ascontiguousarray(np.pad(x * (0.9 / peak), ((0, 0), (lead, 0))), dtype=np.float32)

        model = self.model
        step = model.segmentHopSizeInSecond
        seg = model.segmentSizeInSecond
        pad = seg - step
        n_samples = x.shape[1] + 2 * math.ceil(pad * self.fs)
        step_samples = math.ceil(step * self.fs / model.hopSize) * model.hopSize
        expected = max(1, math.ceil(n_samples / step_samples))
        original, score = model.transcribeFrames, model.processFramesBatch
        pedal_rows = sum(1 for p in model.targetMIDIPitch if p < 0)     # the first rows, left as they are
        count = [0]

        def wrapped(*a, **k):
            r = original(*a, **k)
            count[0] += 1
            if progress:
                progress(min(0.99, count[0] / expected))
            return r

        def judged(frames):
            crf, context = score(frames)            # crf.score: [end, begin, batch * symbol]
            symbols = torch.arange(crf.score.shape[-1], device=crf.score.device) % len(model.targetMIDIPitch)
            crf.score = crf.score - level * (symbols >= pedal_rows)
            return crf, context

        model.transcribeFrames = wrapped
        if level:
            model.processFramesBatch = judged
        try:
            with torch.inference_mode():
                t = torch.from_numpy(x.T.copy()).to(self.device)
                events = model.transcribe(t, discardSecondHalf=False)
        finally:
            for name in ("transcribeFrames", "processFramesBatch"):
                model.__dict__.pop(name, None)
        notes, pedals = [], []
        for e in events:
            start, end = float(e.start) - shift, float(e.end) - shift
            if end <= 0:
                continue
            start = max(0.0, start)
            if end <= start:
                end = start + 0.03
            if e.pitch > 0:
                notes.append({"start": start, "end": end, "pitch": int(e.pitch),
                              "velocity": int(max(1, min(127, round(e.velocity))))})
            elif e.pitch in (-64, -67):
                pedals.append({"start": start, "end": end,
                               "kind": "sustain" if e.pitch == -64 else "soft",
                               "value": int(e.velocity)})
        notes.sort(key=lambda n: (n["start"], n["pitch"]))
        pedals.sort(key=lambda p: p["start"])
        if progress:
            progress(1.0)
        return notes, pedals

    def close(self):
        self.model = None
        free_memory()
