"""Accuracy settings: which models and how many passes each stage of the pipeline uses.

Fast     one model per task (the original pipeline).
High     the piano is isolated with BS-RoFormer SW (six stems; checked against HT-Demucs), three
         Beat This! models are averaged, Transkun averages three ways of listening (as recorded,
         a semitone up, a semitone down), and hFT-Transformer helps with doubtful notes. Extra
         download ~890 MB.
Maximum  High with a fourth way of listening, plus a second vocal-separation model (Mel-Band
         RoFormer, averaged with BS-RoFormer, denser windows) and the ~110M-parameter Aria-AMT as
         another opinion on doubtful notes. ~1.4 GB more.
"""
from __future__ import annotations

from . import engine

PRESETS = ("fast", "high", "max")
LABELS = {"fast": "Fast", "high": "High", "max": "Maximum"}

# Ways of listening that Transkun averages (ml/piano.py). High uses the first three, Maximum all.
TRANSKUN_VIEWS = ({}, {"semitones": 1}, {"semitones": -1}, {"frame": 0.5})

# How sure Transkun must be of a note. Averaging several views makes real notes and mistakes
# easier to tell apart, so the more views, the lower it can go.
FAST_LEVEL, HIGH_LEVEL, MAX_LEVEL = -0.5, -1.25, -1.5
# the levels it reads at when other models help to decide; they reach above and below the above
LEVELS = (0.0, -0.5, -1.0, -1.5, -2.0, -2.5)

# relative time each stage takes, per setting (for the progress bar)
STAGE_WEIGHTS = {
    "fast": {"prepare": .03, "vocals": .22, "piano": .12, "transcribe": .20, "rhythm": .05, "melody": .06,
             "lyrics": .22, "engrave": .10},
    "high": {"prepare": .01, "vocals": .17, "piano": .20, "transcribe": .29, "rhythm": .05, "melody": .04,
             "lyrics": .20, "engrave": .04},
    "max": {"prepare": .01, "vocals": .26, "piano": .14, "transcribe": .41, "rhythm": .03, "melody": .02,
            "lyrics": .11, "engrave": .02},
}


def default_preset(gpu: dict | None) -> str:
    return "high" if gpu and gpu.get("nvidia") else "fast"


def resolve(requested: str | None, gpu: dict | None = None) -> str:
    if requested in PRESETS:
        return requested
    return default_preset(gpu if gpu is not None else engine.engine_info().get("gpu"))


def plan(requested: str | None, gpu: dict | None = None) -> dict:
    """Concrete settings for a run. Missing optional models degrade gracefully (with a note)."""
    preset = resolve(requested, gpu)
    p = {
        "preset": preset,
        "vocal_models": ["bs"],
        "vocal_overlap": 2,
        "demucs_shifts": 1,
        "transkun_views": 1,
        "level": FAST_LEVEL,
        "hft": False,
        "aria": False,
        "beat_models": ["beats"],
        "sw": False,
        "notes": [],
    }
    if preset in ("high", "max"):
        p["demucs_shifts"] = 2
        p["transkun_views"] = 3
        p["level"] = HIGH_LEVEL
        p["beat_models"] += [m for m in ("beats1", "beats2") if engine.model_ready(m)]
    missing = []
    if preset in ("high", "max"):
        if len(p["beat_models"]) < 3:
            missing.append("extra Beat This! models")
        if engine.model_ready("piano_hft"):
            p["hft"] = True
        else:
            missing.append("hFT-Transformer")
        if engine.model_ready("stems_sw"):
            p["sw"] = True
        else:
            missing.append("BS-RoFormer SW")
    if preset == "max":
        p["vocal_overlap"] = 4
        p["demucs_shifts"] = 3
        p["transkun_views"] = 4
        p["level"] = MAX_LEVEL
        if engine.model_ready("vocals_mel"):
            p["vocal_models"].append("mel")
        else:
            missing.append("Mel-Band RoFormer")
        if engine.model_ready("piano_aria"):
            p["aria"] = True
        else:
            missing.append("Aria-AMT")
    if missing:
        p["notes"].append("Not downloaded yet, so skipped: " + ", ".join(missing) + ".")
    return p


def describe(p: dict) -> list[str]:
    """Human-readable list of what was used (shown under "Analysis" in the app)."""
    vocal = " + ".join({"bs": "BS-RoFormer", "mel": "Mel-Band RoFormer"}[m] for m in p["vocal_models"])
    piano = ["Transkun" + (f" ×{p['transkun_views']}" if p["transkun_views"] > 1 else "")]
    if p.get("hft"):
        piano.append("hFT-Transformer")
    if p.get("aria"):
        piano.append("Aria-AMT")
    beats = "Beat This!" + (f" ×{len(p['beat_models'])}" if len(p["beat_models"]) > 1 else "")
    out = [f"Vocals: {vocal}"]
    iso = p.get("piano_iso")
    if iso:
        out.append("Piano isolation: " + ("BS-RoFormer SW" if iso == "sw" else "HT-Demucs"))
    return out + [f"Piano: {' + '.join(piano)}", f"Beats: {beats}"]
