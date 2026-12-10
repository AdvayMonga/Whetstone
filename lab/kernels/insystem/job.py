"""The arms on this VM, start to end. Task `insystem`: the search on the engine's model directory, the agents with the
dollars the search spent, then the two winners timed against each other. Task `insystem-agents:USD`: the agents
alone with that budget, the target's yardstick among their facts and ~/reference as their library. The run folder and the ledger go to the store every
SAVE_S and at each stage; the VM stops itself at the end, also after a failure and before its deadline (`lab kernels
status` deletes it). `lab kernels run --task insystem` starts it and sends the secrets on stdin (JSON).

  python -m lab.kernels.insystem.job --run RUN --task insystem --regime R --vm NAME --instance ID --deadline EPOCH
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

from lab.kernels import run as runs
from lab.kernels.insystem import agents, board, finish
from lab.kernels.insystem import __main__ as searcher
from lab.kernels.insystem.judge import Judge
from lab.kernels.run.job import MARGIN_S, Job, detach
from lab.records import ledger, sync
from lab.targets import engine

SAVE_S = 900.0
WEIGHTS = Path.home() / "models" / "gpt-oss-20b"
STORE_ONLY = ("LAB_STORE", "LAB_STORE_ENDPOINT", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "GH_TOKEN")
FILES = {"search": ("trace", "hypotheses", "ideas", "calls", "texts"), "agents": ("judge/board",)}


def record(run: str, regime: str, arm: str, out: Path, more: dict) -> dict:
    """The arm's `kernels` ledger record: its result, its winner and its files as blobs."""
    r = json.loads((out / finish.RESULT).read_text())
    blobs = {Path(k).name: ledger.put_blob(out / f"{k}.jsonl", suffix=".jsonl") for k in FILES[arm]
             if (out / f"{k}.jsonl").exists() and (out / f"{k}.jsonl").stat().st_size}
    best = out / "best_program.txt"
    return ledger.append({
        "kind": "kernels", "run": run, "tool": f"kernels.insystem.{arm}",
        "config": {"split": "seen", "task": "insystem", "arm": arm, "regime": regime,
                   "loads": list(board.load(out / "judge").loads), "engine_commit": engine.commit(engine.repo())},
        "result": {"finished": True, "best": r["winner"], **{k: r[k] for k in ("judged", "correct", "faster_beyond_noise")},
                   **blobs, "best_program": ledger.put_blob(best, suffix=".txt") if best.exists() else None, **more},
        "cost": {"usd": r["usd"], **({"uncounted_sessions": r["uncounted_sessions"]} if r.get("uncounted_sessions") else {})}})


def alone(run: str, budget: float, regime: str, out: Path, scratch: Path, common: list, stage) -> None:
    """The agents with `budget`; skipped when `out` already holds their result."""
    from evals.targets import target
    stage("agents")
    arm, library = out / "agents", Path.home() / "reference"
    if not (arm / finish.RESULT).exists():
        arm.mkdir(parents=True, exist_ok=True)
        (arm / "facts.txt").write_text((target.load().raw.get("yardstick") or {}).get("facts", ""))
        agents.main([*common, "--out", str(arm), "--scratch", str(scratch / "agents"), "--budget", str(budget),
                     "--facts", str(arm / "facts.txt"), *(["--library", str(library)] if library.is_dir() else [])])
    if not (arm / "ledger_id").exists():
        (arm / "ledger_id").write_text(record(run, regime, "agents", arm, {})["id"])


def experiment(run: str, task: str, regime: str, out: Path, scratch: Path, stage) -> None:
    """The task's arms and their comparison, each skipped when `out` already holds its result."""
    from evals.targets import target
    from lab.kernels.tasks import pipeline
    corpus = target.load().corpus_dir / pipeline.specs((regime,))[0][0] / "seen.jsonl"
    common = ["--repo", str(engine.repo()), "--weights", str(WEIGHTS), "--reference",
              str(WEIGHTS / "insystem-reference.json"), "--requests", str(corpus)]
    if ":" in task:
        return alone(run, float(task.split(":")[1]), regime, out, scratch, common, stage)
    arms = {"search": lambda o, s: searcher.main([*common, "--out", str(o), "--scratch", str(s)]),
            "agents": lambda o, s: agents.main([*common, "--out", str(o), "--scratch", str(s), "--budget", str(usd)])}
    usd, head = 0.0, None
    for arm, go in arms.items():
        stage(arm)
        if not (out / arm / finish.RESULT).exists():
            go(out / arm, scratch / arm)
        usd = json.loads((out / arm / finish.RESULT).read_text())["usd"]
    stage("compare")
    ra, rb = (json.loads((out / arm / finish.RESULT).read_text()) for arm in arms)
    if ra["winner"] and rb["winner"]:
        head = finish.versus(Judge(board.load(out / "agents" / "judge")), (out / "search" / "best_program.txt").read_text(),
                             (out / "agents" / "best_program.txt").read_text())
    (out / "table.md").write_text(finish.table(ra, rb, head) + "\n")
    for arm in arms:
        if not (out / arm / "ledger_id").exists():
            more = {"over_search": head} if arm == "agents" and head else {}
            (out / arm / "ledger_id").write_text(record(run, regime, arm, out / arm, more)["id"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m lab.kernels.insystem.job", description=__doc__.split("\n")[0])
    for name in ("run", "task", "regime", "vm", "instance"):
        ap.add_argument(f"--{name}", required=True)
    ap.add_argument("--deadline", type=float, required=True, help="epoch seconds by which the VM is stopped")
    a = ap.parse_args(argv)
    os.environ.update(json.loads(sys.stdin.read() or "{}"))       # the secrets: in this process's memory only
    os.environ["PATH"] = f"/usr/local/cuda/bin:{Path.home()}/.cargo/bin:{os.environ['PATH']}"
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
        for k in STORE_ONLY:                         # the store's client holds what it needs; the arms' commands get none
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
