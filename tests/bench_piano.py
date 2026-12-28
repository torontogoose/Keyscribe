"""Piano transcription accuracy of the Fast, High and Maximum settings.

    python tests/bench_piano.py run [--data real|synth] [--settings fast,high] [--conds phone,band]
                                    [--pieces test10,test11] [--seconds 32]      (slow, cached)
    python tests/bench_piano.py score [the same options]

real: MAESTRO recordings (tests/make_realbench.py). synth: rendered pieces (tests/make_bench.py).
``run`` calls the app's own transcribe_piano on audio that is already just piano (no separation).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from devpaths import DEV  # noqa: E402

CACHE = DEV / "bench_cache" / "piano"
CONDS = {"real": "clean,phone,eq,band", "synth": "clean,timgm,room,bleed,heavy"}


def score_notes(ref, est):
    """Precision, recall and F1 of the note starts (50 ms), and F1 with the note ends as well."""
    import mir_eval

    def arr(ns):
        if not ns:
            return np.zeros((0, 2)), np.zeros(0)
        return (np.array([[n["start"], max(n["end"], n["start"] + 0.01)] for n in ns]),
                np.array([440 * 2 ** ((n["pitch"] - 69) / 12) for n in ns]))

    ri, rp = arr(ref)
    ei, ep = arr(est)
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, offset_ratio=None)
    return p, r, f, mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep)[2]


class Data:
    def __init__(self, kind, seconds):
        self.kind, self.seconds = kind, seconds
        self.root = DEV / "testdata" / ("real" if kind == "real" else "bench")

    def pieces(self):
        if self.kind == "real":
            return sorted(p.parent.name for p in self.root.glob("test*/truth.json"))
        return list(json.loads((self.root / "truth.json").read_text()))

    def audio(self, piece, cond):
        from keyscribe.audio_io import load_audio

        x = load_audio(self.root / piece / f"{cond}.flac" if self.kind == "real" else self.root / cond / f"{piece}.wav")
        return x[:, :int(self.seconds * 44100)] if self.seconds else x

    def truth(self, piece):
        if self.kind == "real":
            return self.trim(json.loads((self.root / piece / "truth.json").read_text())["notes"])
        from benchutil import one_key_once

        return one_key_once(json.loads((self.root / "truth.json").read_text())[piece]["notes"])

    def trim(self, notes):
        """The clips start and stop mid-piece: leave out notes cut by the edges."""
        if self.kind != "real":
            return notes
        return [n for n in notes if 0.1 < n["start"] < (self.seconds or 50.0) - 0.3]


def settings_for(name):
    """The app's plan with the models the development folder has (hFT-Transformer)."""
    from keyscribe import engine, quality

    hft = DEV / "models_extra" / "checkpoint" / "MAESTRO-V3" / "model_016_003.pkl"
    find = engine.model_path
    engine.model_path = lambda m: hft if m == "piano_hft" else find(m)
    engine.model_ready = lambda m: m == "piano_hft" and hft.exists()
    return quality.plan(name)


def run(data, settings, conds, pieces):
    from keyscribe.pipeline import transcribe_piano
    from keyscribe.progress import Reporter

    class Quiet(Reporter):
        def emit(self, ev):
            if ev.get("type") == "warning":
                print("warning:", ev["message"], flush=True)

    for name in settings:
        qp = settings_for(name)
        for cond in conds:
            for piece in pieces:
                out = CACHE / data.kind / name / f"{piece}_{cond}.json"
                if out.exists():
                    continue
                t = time.time()
                notes, pedals, used, _ = transcribe_piano(data.audio(piece, cond), qp, "cpu", Quiet())
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(notes))
                print(name, piece, cond, len(notes), "+".join(used), f"{time.time() - t:.0f} s", flush=True)


def score(data, settings, conds, pieces):
    print(f"{'':8s}" + "".join(f"{c:>25s}" for c in conds) + f"{'all':>25s}")
    print(f"{'':8s}" + f"{'P    R    F  F+end':>25s}" * (len(conds) + 1))
    for name in settings:
        rows, line = [], f"{name:8s}"
        for cond in conds:
            files = [(p, CACHE / data.kind / name / f"{p}_{cond}.json") for p in pieces]
            got = [score_notes(data.truth(p), data.trim(json.loads(f.read_text()))) for p, f in files if f.exists()]
            if got:
                rows.append(100 * np.mean(got, axis=0))
                line += "      %4.1f %4.1f %4.1f %4.1f" % tuple(rows[-1])
            else:
                line += f"{'-':>25s}"
        print(line + ("      %4.1f %4.1f %4.1f %4.1f" % tuple(np.mean(rows, axis=0)) if rows else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "score"])
    ap.add_argument("--data", choices=["real", "synth"], default="real")
    ap.add_argument("--settings", default="fast,high,max")
    ap.add_argument("--conds", default="")
    ap.add_argument("--pieces", default="")
    ap.add_argument("--seconds", type=float, default=0)
    a = ap.parse_args()
    data = Data(a.data, a.seconds)
    args = (data, a.settings.split(","), (a.conds or CONDS[a.data]).split(","),
            a.pieces.split(",") if a.pieces else data.pieces())
    (run if a.cmd == "run" else score)(*args)


if __name__ == "__main__":
    main()
