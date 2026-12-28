"""Accuracy settings: which models and how many passes each stage of the pipeline uses.

Fast     one model per task (the original pipeline).
High     a piano in a band is isolated with BS-RoFormer SW (six stems; checked against HT-Demucs) and
         read three times, keeping the notes all three passes found; three Beat This! models are
         averaged. Extra download ~870 MB.
Maximum  High plus a second vocal-separation model (Mel-Band RoFormer, averaged with BS-RoFormer)
         and denser windows. ~0.9 GB more.

A piano on its own is read once at every setting. Until 1.4, High and Maximum let several passes and
other models vote there too; on real recordings that lost more right notes than it removed wrong
ones, and averaging the passes was no better than one pass either (docs/ACCURACY.md).
"""
from __future__ import annotations

from . import engine

PRESETS = ("fast", "high", "max")
LABELS = {"fast": "Fast", "high": "High", "max": "Maximum"}

# How the notes are read (ml/piano.py): the level of certainty a note needs (0 is Transkun's own
# judgement), and the shifts in seconds of the passes that must all find it. Transkun is too careful
# on a recording that is all piano, and too easily fooled by what is left of a band. What it takes
# for a note there often disappears when its 16-second windows are cut elsewhere; a real note stays.
PIANO_READING = {"level": -0.5, "shifts": (0.0,)}
BAND_READING = {"fast": {"level": 0.5, "shifts": (0.0,)},
                "high": {"level": 0.0, "shifts": (0.0, 2.75, 5.3)},
                "max": {"level": 0.0, "shifts": (0.0, 2.75, 5.3)}}

# relative time each stage takes, per setting (for the progress bar)
STAGE_WEIGHTS = {
    "fast": {"prepare": .03, "vocals": .22, "piano": .12, "transcribe": .20, "rhythm": .05, "melody": .06,
             "lyrics": .22, "engrave": .10},
    "high": {"prepare": .01, "vocals": .22, "piano": .25, "transcribe": .10, "rhythm": .06, "melody": .05,
             "lyrics": .26, "engrave": .05},
    "max": {"prepare": .02, "vocals": .41, "piano": .22, "transcribe": .08, "rhythm": .05, "melody": .03,
            "lyrics": .16, "engrave": .03},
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
        "beat_models": ["beats"],
        "sw": False,
        "band_reading": BAND_READING[preset],
        "notes": [],
    }
    if preset in ("high", "max"):
        p["demucs_shifts"] = 2
        p["beat_models"] += [m for m in ("beats1", "beats2") if engine.model_ready(m)]
    missing = []
    if preset in ("high", "max"):
        if len(p["beat_models"]) < 3:
            missing.append("extra Beat This! models")
        if engine.model_ready("stems_sw"):
            p["sw"] = True
        else:
            missing.append("BS-RoFormer SW")
    if preset == "max":
        p["vocal_overlap"] = 4
        p["demucs_shifts"] = 3
        if engine.model_ready("vocals_mel"):
            p["vocal_models"].append("mel")
        else:
            missing.append("Mel-Band RoFormer")
    if missing:
        p["notes"].append("Not downloaded yet, so skipped: " + ", ".join(missing) + ".")
    return p


def describe(p: dict) -> list[str]:
    """Human-readable list of what was used (shown under "Analysis" in the app)."""
    vocal = " + ".join({"bs": "BS-RoFormer", "mel": "Mel-Band RoFormer"}[m] for m in p["vocal_models"])
    beats = "Beat This!" + (f" ×{len(p['beat_models'])}" if len(p["beat_models"]) > 1 else "")
    out = [f"Vocals: {vocal}"]
    iso = p.get("piano_iso")
    if iso:
        out.append("Piano isolation: " + ("BS-RoFormer SW" if iso == "sw" else "HT-Demucs"))
    return out + ["Piano: Transkun", f"Beats: {beats}"]
