"""Combining piano transcriptions of the same audio.

``weigh`` is what the app uses: Transkun's own certainty about each note, adjusted by what the
other models heard. ``vote`` is plain note voting (used to measure agreement).

Each source is a list of notes {start, end, pitch, velocity}. Notes of the same pitch whose onsets
fall within ``tol`` seconds of each other are treated as one candidate (at most one note per
source). A candidate is kept when the summed weight of the sources that found it reaches the
threshold. This removes notes that only one view or model "hallucinated" and keeps the ones the
models agree on.
"""
from __future__ import annotations

import numpy as np

ONSET_TOL = 0.05
SAME_NOTE = 0.06            # the same key within this time is the same note at another level
HFT_WEIGHT = 0.2            # levels per unit of log-odds: at most +-0.8
ARIA_WEIGHT = 0.75


def _clusters(events: list[tuple[float, float, int, int]], tol: float):
    """events sorted by onset: (start, end, velocity, source). Returns lists of event indices."""
    clusters: list[dict] = []
    open_: list[dict] = []
    for i, (start, _end, _vel, src) in enumerate(events):
        open_ = [c for c in open_ if start - c["anchor"] <= tol]
        best = None
        for c in open_:
            if src in c["srcs"]:
                continue
            d = abs(start - c["anchor"])
            if best is None or d < best[0]:
                best = (d, c)
        if best is None:
            c = {"anchor": start, "srcs": {src}, "items": [i]}
            clusters.append(c)
            open_.append(c)
        else:
            best[1]["srcs"].add(src)
            best[1]["items"].append(i)
    return clusters


def vote(sources: list[list[dict]], weights: list[float] | None = None, threshold: float | None = None,
         tol: float = ONSET_TOL, timing: int | None = 0, offsets: int | None = None, keep_end=None) -> list[dict]:
    """Weighted majority vote. ``timing`` names the source whose onset/offset is used when it took
    part in a candidate (the most precise model); otherwise medians are used. ``offsets``
    optionally names a different source to take note ends from when it found the note."""
    k = len(sources)
    if k == 0:
        return []
    if k == 1:
        return [dict(n) for n in sources[0]]
    weights = list(weights or [1.0] * k)
    if threshold is None:
        threshold = sum(weights) / 2 + 1e-6
    by_pitch: dict[int, list] = {}
    for s, notes in enumerate(sources):
        for n in notes:
            by_pitch.setdefault(int(n["pitch"]), []).append(
                (float(n["start"]), float(n["end"]), int(n.get("velocity", 64)), s))
    out = []
    for pitch, events in by_pitch.items():
        events.sort(key=lambda e: (e[0], e[3]))
        for c in _clusters(events, tol):
            members = [events[i] for i in c["items"]]
            score = sum(weights[e[3]] for e in members)
            if score + 1e-9 < threshold:
                continue
            ref = next((e for e in members if timing is not None and e[3] == timing), None)
            if ref is not None:
                start, end = ref[0], ref[1]
            else:
                start = float(np.median([e[0] for e in members]))
                end = float(np.median([e[1] for e in members]))
            off_ref = next((e for e in members if offsets is not None and e[3] == offsets), None)
            if off_ref is not None and not (keep_end and ref is not None and keep_end(start, end, off_ref[1])):
                end = off_ref[1]
            vel = int(round(np.mean([e[2] for e in members])))
            out.append({"start": start, "end": max(end, start + 0.03), "pitch": pitch,
                        "velocity": max(1, min(127, vel)), "support": round(score / sum(weights), 3)})
    # same-pitch notes must not overlap
    out.sort(key=lambda n: (n["pitch"], n["start"]))
    for a, b in zip(out, out[1:]):
        if a["pitch"] == b["pitch"] and a["end"] > b["start"]:
            a["end"] = max(a["start"] + 0.02, b["start"])
    out.sort(key=lambda n: (n["start"], n["pitch"]))
    return out


def agreement(a: list[dict], b: list[dict], tol: float = ONSET_TOL) -> float:
    """Onset-level F1 between two transcriptions (0..1), used to detect a model that went wrong."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    matched = len(vote([a, b], threshold=2, tol=tol))
    return 2 * matched / (len(a) + len(b))


def _onset_support(note: dict, onsets: np.ndarray, frame_s: float) -> float:
    """hFT-Transformer's log-odds (limited to +-4) that this key is struck around this time."""
    k = int(round(note["start"] / frame_s))
    near = onsets[max(0, k - 3):k + 4, note["pitch"] - 21] if k < len(onsets) else ()
    p = float(near.max()) if len(near) else 0.0
    return float(np.clip(np.log((p + 1e-3) / (1.0 - p + 1e-3)), -4.0, 4.0))


def weigh(readings: dict[float, list[dict]], threshold: float, hft: tuple[np.ndarray, float] | None = None,
          aria: list[dict] | None = None) -> list[dict]:
    """Final notes from Transkun's readings at several levels (ml/piano.py) and the other models.

    readings maps a level to the notes Transkun finds there. The highest level at which a note
    appears says how sure Transkun is of it. The other models move that level up or down a little:
    ``hft`` is (onset probabilities [frame, key], seconds per frame), ``aria`` a list of notes.
    Notes that end up at or above ``threshold`` are kept, so a second model can confirm a note
    Transkun is unsure about or reject one it only just believes in, but never overrule it.
    Times, lengths and velocities are always Transkun's.
    """
    heard: dict[int, list[float]] = {}
    for n in aria or ():
        heard.setdefault(int(n["pitch"]), []).append(float(n["start"]))
    seen: dict[int, list[float]] = {}
    out = []
    for level in sorted(readings, reverse=True):
        for n in readings[level]:
            at = seen.setdefault(int(n["pitch"]), [])
            if any(abs(n["start"] - t) < SAME_NOTE for t in at):
                continue            # already judged at a higher level
            at.append(n["start"])
            sure = level
            if hft is not None:
                sure += HFT_WEIGHT * _onset_support(n, *hft)
            if aria is not None:
                found = any(abs(n["start"] - t) <= ONSET_TOL for t in heard.get(int(n["pitch"]), ()))
                sure += ARIA_WEIGHT if found else -ARIA_WEIGHT
            if sure + 1e-9 >= threshold:
                out.append(dict(n))
    out.sort(key=lambda n: (n["pitch"], n["start"]))
    for a, b in zip(out, out[1:]):      # one key sounds once at a time
        if a["pitch"] == b["pitch"] and a["end"] > b["start"]:
            a["end"] = max(a["start"] + 0.02, b["start"])
    out.sort(key=lambda n: (n["start"], n["pitch"]))
    return out
