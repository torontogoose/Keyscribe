"""Cancelling and failing jobs in every state: python tests/test_jobs.py"""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["KEYSCRIBE_DATA"] = tempfile.mkdtemp(prefix="ks-jobs-")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from keyscribe import jobs, library  # noqa: E402

ok = True
status = {}
root = Path(os.environ["KEYSCRIBE_DATA"])
library.update_project = lambda pid, **kw: status.__setitem__(pid, kw.get("status", status.get(pid)))
library.project_dir = lambda pid: root / pid


def expect(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    ok = ok and bool(cond)


def project(pid, sheet):
    (root / pid / "score" / "pages").mkdir(parents=True)
    if sheet:
        (root / pid / "score" / "pages" / "page-1.svg").write_text("<svg/>")
    return pid


def wait(job):
    for _ in range(200):
        if job.finished:
            return
        time.sleep(0.02)


def main():
    m = jobs.JobManager()
    # the runner has taken the job but has not started it yet
    j = jobs.Job("process", project("a", True))
    m._jobs[j.id] = j
    expect(m.cancel(j.id) and j.cancel_requested, "cancelling a job just taken from the queue does not raise")
    m._worker_cmd = lambda job: [sys.executable, "-c", "raise SystemExit('must not start')"]
    m._run(j)
    expect(j.status == "cancelled" and j.proc is None, "a job cancelled before it starts never starts")
    expect(status["a"] == "ready", "its project keeps the sheet it already had")
    # still waiting in the queue behind a running job
    m._worker_cmd = lambda job: [sys.executable, "-c", "import time; time.sleep(1)"]
    busy, a, b = (jobs.Job("process", project(p, s)) for p, s in (("busy", False), ("b", True), ("c", False)))
    for j in (busy, a, b):
        m.submit(j)
    while busy.status == "queued":
        time.sleep(0.01)
    m.cancel(a.id)
    m.cancel(b.id)
    expect(status["b"] == "ready" and status["c"] == "cancelled",
           "a cancelled queued update leaves an existing sheet open; a new song shows as cancelled")
    # a job that cannot even start its worker
    m._worker_cmd = lambda job: ["/does/not/exist"]
    bad = m.submit(jobs.Job("process", project("d", False)))
    wait(bad)
    expect(bad.status == "error" and status["d"] == "error", "a job that crashes does not leave its project 'processing'")
    m.shutdown()
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
