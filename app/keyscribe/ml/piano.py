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


# How sure the network must be of a note (see PianoTranscriber.transcribe). Tuned on real recordings
# made worse in several ways: at 0 Transkun leaves out more notes than it invents.
DEFAULT_LEVEL = -0.5
PLAIN = ({},)


class _View:
    """One way of listening to the recording; frame k is the same moment in every view."""

    def __init__(self, x: np.ndarray, fs: int, hop: int, symbols: list[int], device, semitones: int = 0,
                 frame: float = 0.0):
        import soxr
        import torch

        ratio = 2.0 ** (semitones / 12)
        if semitones:
            x = soxr.resample(x.T, fs * ratio, fs, "HQ").T
        self.audio = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
        self.hop, self.offset = hop / ratio, frame
        where = {p: i for i, p in enumerate(symbols)}
        index = [where.get(p + semitones if p > 0 else p, -1) for p in symbols]
        self.known = torch.tensor([float(i >= 0) for i in index], device=device)
        self.index = torch.tensor([max(i, 0) for i in index], device=device)

    def frames(self, first: int, n: int, window: int):
        import torch

        k = torch.arange(n, dtype=torch.float64) + first + self.offset
        at = (torch.round(k * self.hop).long()[:, None] + torch.arange(window) - window // 2).to(self.audio.device)
        size = self.audio.shape[1]
        return self.audio[:, at.clamp(0, size - 1)] * ((at >= 0) & (at < size))


class _Reader:
    """Reads the notes of one level from the scores, segment by segment (Transkun's own
    procedure for overlapping segments, with note attributes averaged over the views)."""

    def __init__(self, symbols, level, lead, step, last, frame_s):
        self.symbols, self.level, self.step, self.last, self.frame_s = symbols, level, step, last, frame_s
        self.pedal_rows = sum(1 for p in symbols if p < 0)
        self.resume = [lead] * len(symbols)
        self.events: dict[int, list] = {p: [] for p in symbols}

    def read(self, model, score, skip, contexts, f0):
        import torch
        from transkun import CRF
        from transkun.Data import Note

        if self.level:
            score = score.clone()
            score[:, :, self.pedal_rows:] -= self.level
        path = CRF.NeuralSemiCRFInterval(score, skip).decode(forcedStartPos=self.resume, forward=False)
        spans = [(j, b, e) for j, row in enumerate(path) for b, e in row]
        reach = [0] * len(self.symbols)
        if spans:
            j, b, e = (torch.tensor(c, device=score.device) for c in zip(*spans))
            velocity = refine = present = weight = 0
            for ctx, view in contexts:
                row, known = view.index[j], view.known[j][:, None]
                at_b, at_e = ctx[0, row, b], ctx[0, row, e]
                feat = torch.cat([at_b, at_e, at_b * at_e], dim=-1)
                value, presence = model.refinedOFPredictor(feat).float().chunk(2, dim=-1)
                value = (torch.distributions.ContinuousBernoulli(logits=value).mean - 0.5) / 0.99
                velocity = velocity + known * model.velocityPredictor(feat).float().softmax(-1)
                refine = refine + known * value.clamp(-0.5, 0.5)
                present = present + known * presence
                weight = weight + known
            velocity = velocity.argmax(-1).tolist()
            refine, present = (refine / weight).tolist(), (present > 0).tolist()
            free_from = [0.0] * len(self.symbols)
            for (j, b, e), v, (db, de), (on, off) in zip(spans, velocity, refine, present):
                on, off = on or b > 0, off or e < self.last
                t0 = max(b + db, free_from[j])
                t1 = free_from[j] = max(e + de, t0 + 1e-6)
                if off:
                    reach[j] = e
                note = Note(start=max(0.0, (t0 + f0) * self.frame_s), end=max(0.0, (t1 + f0) * self.frame_s),
                            pitch=self.symbols[j], velocity=v, hasOnset=on, hasOffset=off)
                row = self.events[note.pitch]
                if row and note.start < row[-1].end:        # also seen in the previous segment
                    if on:
                        row[-1] = note
                    else:
                        row[-1].hasOffset = off
                        row[-1].end = max(note.end, row[-1].end)
                elif on:
                    row.append(note)
        self.resume = [max(k - self.step, 0) for k in reach]

    def result(self):
        notes, pedals = [], []
        for pitch, row in self.events.items():
            if row:
                row[-1].hasOffset = True
            row = [n for n in row if n.hasOffset]
            for n, after in zip(row, row[1:] + [None]):
                end = n.end if after is None else min(n.end, after.start)
                if end <= n.start:
                    continue
                if pitch > 0:
                    notes.append({"start": float(n.start), "end": float(end), "pitch": int(pitch),
                                  "velocity": int(max(1, min(127, n.velocity)))})
                else:
                    pedals.append({"start": float(n.start), "end": float(end),
                                   "kind": "sustain" if pitch == -64 else "soft", "value": int(n.velocity)})
        notes.sort(key=lambda n: (n["start"], n["pitch"]))
        pedals.sort(key=lambda p: p["start"])
        return notes, pedals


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

    def transcribe(self, audio: np.ndarray, sr: int, progress=None, views=PLAIN, levels=(DEFAULT_LEVEL,)):
        """audio: [C, N] float32. Returns one (notes, pedals) per level, or just that pair when a
        single level is asked for.

        notes: list of dicts {start, end, pitch, velocity}
        pedals: list of dicts {start, end, kind: 'sustain'|'soft', value}

        ``views`` are ways of listening to the same recording: {semitones: the recording played
        that much higher (and faster), frame: offset of the analysis frames, in frames}. The network
        scores every possible note (pitch, start, end) in each view; the scores are averaged and
        the notes are read once from the average. That finds soft notes one view alone is unsure
        about, which voting on finished notes throws away.

        ``levels`` are added to the score a note needs: below 0 finds more (and more doubtful)
        notes, above 0 fewer.
        """
        import torch

        from ..audio_io import resample

        single = len(levels) == 1
        if audio.ndim == 1:
            audio = audio[None]
        if audio.shape[0] == 1:
            audio = np.repeat(audio, 2, axis=0)
        x = resample(audio, sr, self.fs)
        if not x.size or float(np.max(np.abs(x))) < 1e-4:
            return ([], []) if single else [([], []) for _ in levels]

        hop, symbols = self.model.hopSize, list(self.model.targetMIDIPitch)
        # Exactly as many frames as Transkun was trained with: with one less it misses many notes.
        n_frames = math.ceil(self.model.segmentSizeInSecond * self.fs / hop) + 1
        last = round(self.model.segmentSizeInSecond * self.fs / hop)
        step = math.ceil(self.model.segmentHopSizeInSecond * self.fs / hop)
        first = -(last - step)
        starts = range(first, math.ceil(x.shape[1] / hop) + 1, step)
        signals = [_View(x, self.fs, hop, symbols, self.device, **v) for v in views]
        readers = [_Reader(symbols, level, -first, step, last, hop / self.fs) for level in levels]
        done, total = 0, len(starts) * len(signals)
        with torch.inference_mode():
            for f0 in starts:
                contexts = []
                score = skip = seen = None
                for view in signals:
                    ctx = self._context(view.frames(f0, n_frames, self.model.windowSize))
                    s, z = self.model.scorer(ctx)               # [end, begin, 1, symbol], [frame, 1, symbol]
                    s, z = s[:, :, 0][:, :, view.index], z[:, 0][:, view.index]
                    # notes this view cannot show (off the keyboard once shifted) do not count
                    s, z = s.mul_(view.known), z * view.known
                    score, skip, seen = (s, z, view.known) if score is None else (score.add_(s), skip + z, seen + view.known)
                    contexts.append((ctx, view))
                    done += 1
                    if progress:
                        progress(min(0.99, done / total))
                score, skip = score.div_(seen), skip / seen
                for reader in readers:
                    reader.read(self.model, score, skip, contexts, f0)
        if progress:
            progress(1.0)
        out = [reader.result() for reader in readers]
        return out[0] if single else out

    def _context(self, frames):
        """The network's features for one segment: [1, symbol, frame, feature]."""
        import torch

        m = self.model
        frames = frames[None]
        frames = (frames - frames.mean()) / (frames.std() + 1e-8)
        feats = m.framewiseFeatureExtractor(frames).contiguous()
        return m.backbone(feats.view(1, *feats.shape[-3:]),
                          outputIndices=torch.tensor(m.targetMIDIPitch, device=frames.device))

    def close(self):
        self.model = None
        free_memory()
