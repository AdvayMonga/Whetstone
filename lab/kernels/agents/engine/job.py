"""The agents on this VM, start to end, with the task's budget and the steps they are scored on
(`engine:USD[:decode|prefill[:LOADS]]`, LOADS the requests in flight, like `16,32,64`), the target's yardstick
among their facts and ~/reference as their library. The
run folder and the ledger go to the store every SAVE_S and at each stage; the VM stops itself at the end, also after a failure and before its deadline (`lab kernels status` deletes
it). `lab kernels run --task engine:USD` starts it and sends the secrets on stdin (JSON).

  python -m lab.kernels.agents.engine.job --run RUN --task engine:USD --regime R --vm NAME --instance ID --deadline EPOCH
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

from evals.targets import target
from lab.kernels import run as runs
from lab.kernels.agents.engine import agents, board, finish
from lab.kernels.run.job import MARGIN_S, Job, detach
from lab.records import ledger, sync
from lab.targets import engine

SAVE_S = 900.0
STORE_ONLY = ("LAB_STORE", "LAB_STORE_ENDPOINT", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "GH_TOKEN")


def record(run: str, regime: str, out: Path) -> dict:
    """The run's `kernels` ledger record: its result, its winner and its board as blobs."""
    r = json.loads((out / finish.RESULT).read_text())
    rows, best = out / "judge" / "board.jsonl", out / "best_program.txt"
    return ledger.append({
        "kind": "kernels", "run": run, "tool": "kernels.agents.engine",
        "config": {"split": "seen", "task": "engine", "engine": target.load().name, "target": board.load(out / "judge").target, "regime": regime,
                   "loads": list(board.load(out / "judge").loads), "engine_commit": engine.commit(engine.repo())},
        "result": {"finished": True, "best": r["winner"], **{k: r[k] for k in ("judged", "correct", "faster_beyond_noise")},
                   **({"board": ledger.put_blob(rows, suffix=".jsonl")} if rows.exists() and rows.stat().st_size else {}),
                   "best_program": ledger.put_blob(best, suffix=".txt") if best.exists() else None},
        "cost": {"usd": r["usd"], **({"uncounted_sessions": r["uncounted_sessions"]} if r.get("uncounted_sessions") else {})}})


def experiment(run: str, task: str, regime: str, out: Path, scratch: Path, stage) -> None:
    """The agents with the task's budget and their ledger record, each skipped when `out` already holds it."""
    from lab.kernels.tasks import pipeline
    spec = target.load()
    corpus = spec.corpus_dir / pipeline.specs((regime,))[0][0] / "seen.jsonl"
    stage("agents")
    e = spec.raw["agents"]
    arm, library = out / "agents", Path(e.get("library", "")).expanduser()
    if not (arm / finish.RESULT).exists():
        arm.mkdir(parents=True, exist_ok=True)
        (arm / "facts.txt").write_text((spec.raw.get("yardstick") or {}).get("facts", ""))
        agents.main(["--repo", str(engine.repo()), "--weights", str(Path(e["weights"]).expanduser()), "--reference",
                     str(Path(e["reference"]).expanduser()), "--requests", str(corpus), "--out", str(arm),
                     "--scratch", str(scratch / "agents"), "--budget", task.split(":")[1],
                     *(["--target", task.split(":")[2]] if task.count(":") > 1 else []),
                     *(["--loads", task.split(":")[3]] if task.count(":") > 2 else []),
                     "--facts", str(arm / "facts.txt"), *(["--library", str(library)] if e.get("library") and library.is_dir() else [])])
    if not (arm / "ledger_id").exists():
        (arm / "ledger_id").write_text(record(run, regime, arm)["id"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lab.kernels.agents.engine.job", description=__doc__.split("\n")[0])
    for name in ("run", "task", "regime", "vm", "instance"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--deadline", type=float, required=True, help="epoch seconds by which the VM is stopped")
    a = ap.parse_args(argv)
    os.environ.update(json.loads(sys.stdin.read() or "{}"))       # the secrets: in this process's memory only
    more = [str(Path(p).expanduser()) for p in target.load().raw["agents"].get("path", [])]
    os.environ["PATH"] = ":".join([*more, os.environ["PATH"]])
    from lab.infra.cloud import providers
    from lab.records.remote import open_remote
    remote, provider = open_remote(), providers.load(os.environ.get("LAB_VM_PROVIDER", "nebius"))
    out = runs.folder(a.run)
    if not out.exists():
        runs.restore(remote, a.run, out)
    out.mkdir(parents=True, exist_ok=True)
    if detach(out / "job.log"):
        print(f"started {a.run}", flush=True)
        return 0
    job = Job(a, remote, provider)

    def keep() -> None:
        while not job.ended.wait(SAVE_S):
            try:
                job.save()
            except Exception:                        # noqa: BLE001  the next save tries again
                traceback.print_exc()
    timer = threading.Timer(max(0.0, a.deadline - MARGIN_S - time.time()), job.end, ("stopped", "deadline reached"))
    timer.daemon = True
    timer.start()
    try:
        sync.pull_ledger(ledger.ROOT, remote)
        job.save()
        for k in STORE_ONLY:                         # the store's client holds what it needs; the agents' commands get none
            os.environ.pop(k, None)
        threading.Thread(target=keep, daemon=True).start()
        experiment(a.run, a.task, a.regime, out, Path.home() / "scratch" / a.run, lambda s: job.save(stage=s))
        sync.push(ledger.ROOT, remote)
        job.end("done")
    except BaseException as e:                       # noqa: BLE001  the VM is stopped whatever happened
        traceback.print_exc()
        job.end("failed", f"{type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
