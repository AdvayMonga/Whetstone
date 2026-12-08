"""The judge: a program built into the engine beside the base, checked against the reference and timed by a b b a
replays of decode steps under load. One GPU job at a time."""
from __future__ import annotations

import fcntl
import hashlib
import json
import shutil
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from lab.kernels.eval import ncu
from lab.kernels.insystem.program import unpack
from lab.kernels.search.evaluate import CHECK, COUNTERS, PRECHECK, TIMED, WINNER

MODEL = "models/gpt_oss"
BIN = "target/release/insystem"
QUICK = [[]]                                     # the check a timed program takes: the defaults
FULL = [["--no-cuda-graphs", "--pipeline-depth", "1"], ["--pipeline-depth", "1"], ["--no-cuda-graphs"], [],
        ["--kv-cache-gb", "2", "--max-num-batched-tokens", "64", "--repeat", "2"],
        ["--num-speculative-tokens", "4", "--max-num-seqs", "8"]]
SKIP, COUNT = 4000, 430                          # the launches ncu passes over, then profiles: one decode step
PROFILED = ("--no-cuda-graphs", "--pipeline-depth", "1", "--concurrency", "1", "--limit", "1",
            "--max-output-tokens", "40")
TIMEOUT_S = 1200                                 # the longest one build, check, bench or profile may run
Run = Callable[[list, Path, dict], tuple[int, str]]


@dataclass(frozen=True)
class Settings:
    repo: Path                  # the engine checkout the base is, built
    work: Path                  # build slots, built programs, the GPU lock
    weights: Path               # the model's weights
    reference: Path             # the check's reference answers
    requests: Path              # the corpus the bench serves
    arch: str = "sm_90a"
    concurrency: int = 4
    limit: int = 4
    slots: int = 4
    ncu: tuple = ("ncu",)


def shell(argv: list, cwd: Path, env: dict) -> tuple[int, str]:
    """The exit code, and stdout; with stderr after it when the command failed. A command past TIMEOUT_S is killed."""
    import os
    import signal
    p = subprocess.Popen([str(a) for a in argv], cwd=cwd, env={**os.environ, **env}, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = p.communicate(timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        return 124, f"killed: it ran longer than {TIMEOUT_S} s"
    return p.returncode, out + err if p.returncode else out


class Judge:
    def __init__(self, s: Settings, run: Run = shell):
        self.s, self.run = s, run
        self.base = s.repo / "kernels" / "build" / s.arch

    @contextmanager
    def slot(self):
        """A build slot no other thread or process holds."""
        root = self.s.work / "slots"
        root.mkdir(parents=True, exist_ok=True)
        while True:
            for i in range(self.s.slots):
                f = open(root / f"{i}.lock", "w")
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    f.close()
                    continue
                try:
                    yield root / str(i)
                finally:
                    f.close()
                return
            time.sleep(1)

    def build(self, code: str) -> Path:
        """The directory holding the program's binary and kernel package; built once per program."""
        out = self.s.work / "built" / ("b-" + hashlib.sha256(code.encode()).hexdigest()[:16])
        if (out / "ok").exists():
            return out
        with self.slot() as slot:
            if (out / "ok").exists():
                return out
            if not slot.exists():
                shutil.copytree(self.s.repo, slot, symlinks=True)
            unpack(code, slot / MODEL)
            shutil.rmtree(out, ignore_errors=True)
            out.mkdir(parents=True)
            for argv, env in (
                    (["tools/build-kernels.sh", self.s.arch, out / "kernels"], {}),
                    (["cargo", "build", "-q", "--release"], {"INSYSTEM_AB_BASE": str(self.s.repo / MODEL)})):
                rc, text = self.run(argv, slot, env)
                if rc:
                    raise ValueError(text[-3000:])
            shutil.copy2(slot / BIN, out / "insystem")
            (out / "ok").touch()
            return out

    @contextmanager
    def gpu(self):
        """The GPU, held alone."""
        self.s.work.mkdir(parents=True, exist_ok=True)
        with open(self.s.work / "gpu.lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield

    def check(self, built: Path, modes: list) -> str | None:
        """Why the program fails the check in one of `modes`, or None."""
        for mode in modes:
            rc, text = self.run([built / "insystem", "check", "--model", self.s.weights, "--reference",
                                 self.s.reference, "--device", "cuda", "--kernels", built / "kernels",
                                 "--max-num-seqs", "16", *mode], self.s.repo, {})
            if rc:
                return f"check {' '.join(mode) or 'defaults'}: {text[-1500:]}"
        return None

    def bench(self, binary: Path, kernels: Path, *more) -> dict:
        """The bench's result on the corpus."""
        rc, text = self.run([binary, "bench", "--model", self.s.weights, "--device", "cuda", "--kernels", kernels,
                             "--requests", self.s.requests, "--concurrency", self.s.concurrency,
                             "--limit", self.s.limit, "--max-model-len", "8192",
                             "--max-output-tokens", "200", *more], self.s.repo, {})
        if rc:
            raise ValueError(text[-3000:])
        return json.loads(text)

    def counters(self, binary: Path, kernels: Path) -> dict:
        """{ncu: the kernels of one decode step, longest first, each with its launches, total time and the counters
        of its longest launch}, or {ncu_error}."""
        flags = [f for f in ncu.flags() if f not in ("--profile-from-start", "off")] + ["--replay-mode", "application"]
        with self.gpu():
            rc, text = self.run([*self.s.ncu, *flags, "--launch-skip", SKIP, "--launch-count", COUNT, binary, "bench",
                                 "--model", self.s.weights, "--device", "cuda", "--kernels", kernels, "--requests",
                                 self.s.requests, "--max-model-len", "8192", *PROFILED], self.s.repo, {})
        rows = ncu.parse(text, top=COUNT)["kernels"]
        if rc or not rows:
            return {"ncu_error": text[-1500:] or "ncu printed no metrics"}
        by = {}
        for r in rows:                           # longest first
            k = by.setdefault(r["name"], {**r, "launches": 0, "total_ns": 0.0})
            k["launches"] += 1
            k["total_ns"] += r["gpu__time_duration.sum"]
        return {"ncu": json.dumps({"kernels": sorted(by.values(), key=lambda k: -k["total_ns"])[:8]})}

    def baseline(self) -> dict:
        """The base's time per op of a decode step, by phase."""
        with self.gpu():
            return self.bench(self.s.repo / BIN, self.base)["times"]

    def stage(self, code: str, stage: int) -> dict:
        """{metrics, artifacts} of one of the search's stages."""
        try:
            built = self.build(code)
        except ValueError as e:
            return {"metrics": {"correct": 0.0}, "artifacts": {"precheck": str(e), "error": str(e)}}
        if stage == PRECHECK:
            return {"metrics": {"correct": 1.0}, "artifacts": {}}
        if stage == COUNTERS:
            return {"metrics": {}, "artifacts": self.counters(built / "insystem", built / "kernels")}
        with self.gpu():
            why = self.check(built, FULL if stage in (CHECK, WINNER) else QUICK)
            if why:
                return {"metrics": {"correct": 0.0}, "artifacts": {"error": why}}
            if stage != TIMED:
                return {"metrics": {"correct": 1.0}, "artifacts": {}}
            try:
                r = self.bench(built / "insystem", built / "kernels", "--ab", "--base-kernels", self.base)
            except ValueError as e:
                return {"metrics": {"correct": 0.0}, "artifacts": {"error": str(e)}}
        ab = r["ab"]
        return {"metrics": {"correct": 1.0, "combined_score": ab["speedup"], "ci95_low": ab["ci95"][0],
                            "ci95_high": ab["ci95"][1], "steps": ab["steps"]},
                "artifacts": {"decode_ms_by_batch": json.dumps(ab["buckets"]), "plans": json.dumps(r.get("kernels"))}}
