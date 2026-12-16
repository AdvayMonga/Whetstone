"""The judge: a program built into the engine beside the base, checked against the reference and timed by a b b a
replays of the steps served under each load, decode steps apart from the steps that prefill. One GPU job at a
time."""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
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
        ["--kv-store-gb", "8", "--kv-cache-gb", "2", "--repeat", "2"],
        ["--num-speculative-tokens", "4", "--max-num-seqs", "4"]]
SKIP, COUNT = 4000, 430                          # the launches ncu passes over, then profiles: one decode step
PROFILED = ("--no-cuda-graphs", "--pipeline-depth", "1", "--concurrency", "1", "--limit", "1",
            "--max-output-tokens", "40")
TIMEOUT_S = 1200                                 # the longest one build, check, bench or profile may run
Run = Callable[[list, Path, dict], tuple[int, str]]
PHASES = ("decode", "prefill")


def phases(ab: dict, target: str) -> tuple[dict, str, dict | None]:
    """(the target phase's A/B, the other phase's name, its A/B or None when no step of it was timed)."""
    by = {"decode": ab, "prefill": ab.get("prefill") or {"steps": 0}}
    other = PHASES[1 - PHASES.index(target)]
    if not by[target].get("steps"):
        raise ValueError(f"no {target} step was timed")
    return by[target], other, by[other] if by[other].get("steps") else None


def wins(m: dict) -> bool:
    """Whether a program's score is above 1 beyond noise, with no load slower beyond noise on the target's steps
    or on the others."""
    return (m.get("score_low") or 0) > 1 and not m.get("slower") and not any(m.get(f"{p}_slower") for p in PHASES)


def score_low(abs_: list[dict]) -> float:
    """The low end of the 95% interval of the geometric mean of the loads' speedups, the loads independent."""
    half = math.sqrt(sum((math.log(ab["ci95"][1] / ab["ci95"][0]) / 2) ** 2 for ab in abs_)) / len(abs_)
    return math.exp(sum(math.log(ab["speedup"]) for ab in abs_) / len(abs_) - half)


@dataclass(frozen=True)
class Settings:
    repo: Path                  # the engine checkout the base is, built
    work: Path                  # the board, the judged programs, the GPU lock
    weights: Path               # the model's weights
    reference: Path             # the check's reference answers
    requests: Path              # the corpus the bench serves
    arch: str = "sm_90a"
    loads: tuple = (1, 16, 64, 256)      # requests in flight, each timed with as many requests served
    target: str = "decode"      # the steps the score is over: "decode", or "prefill" (every other step)
    slots: int = 4
    ncu: tuple = ("ncu",)
    scratch: Path | None = None    # build slots, built programs, checkouts; `work` when None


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
        self.scratch = s.scratch or s.work

    @contextmanager
    def slot(self):
        """A build slot no other thread or process holds."""
        root = self.scratch / "slots"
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

    def build(self, code: str, base: str | None = None) -> Path:
        """The directory holding the program's binary and kernel package; built once per program. Its A/B replays
        steps under the start's model file, or under the program `base`."""
        key = hashlib.sha256((code + "\0" + (base or "")).encode()).hexdigest()[:16]
        out = self.scratch / "built" / ("b-" + key)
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
            against = self.s.repo / MODEL
            if base:
                against = out / "base"
                against.mkdir()
                unpack(base, against)
            for argv, env in (
                    (["tools/build-kernels.sh", self.s.arch, out / "kernels"], {}),
                    (["cargo", "build", "-q", "--release"], {"INSYSTEM_AB_BASE": str(against)})):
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

    def bench(self, binary: Path, kernels: Path, load: int, *more) -> dict:
        """The bench's result on the corpus with `load` requests in flight."""
        rc, text = self.run([binary, "bench", "--model", self.s.weights, "--device", "cuda", "--kernels", kernels,
                             "--requests", self.s.requests, "--concurrency", load,
                             "--limit", load, "--max-num-seqs", max(load, 64), "--max-model-len", "8192",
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

    def quick(self, code: str, load: int | None = None) -> dict:
        """{metrics, artifacts} of `code` built and checked in the default mode and, with `load`, timed under that
        load alone: `speedup` on the target's steps, its interval, and the program's time per op of a step."""
        try:
            built = self.build(code)
        except ValueError as e:
            return {"metrics": {"correct": 0.0}, "artifacts": {"error": str(e)}}
        with self.gpu():
            why = self.check(built, QUICK)
            if why:
                return {"metrics": {"correct": 0.0}, "artifacts": {"error": why}}
            if load is None:
                return {"metrics": {"correct": 1.0}, "artifacts": {}}
            try:
                r = self.bench(built / "insystem", built / "kernels", load, "--ab", "--base-kernels", self.base)
            except ValueError as e:
                return {"metrics": {"correct": 0.0}, "artifacts": {"error": str(e)}}
        try:
            ab, other, rest = phases(r["ab"], self.s.target)
        except ValueError as e:
            return {"metrics": {"correct": 0.0}, "artifacts": {"error": str(e)}}
        return {"metrics": {"correct": 1.0, "load": load, "speedup": ab["speedup"], "ci95_low": ab["ci95"][0],
                            "ci95_high": ab["ci95"][1], "steps": ab["steps"],
                            **({f"{other}_speedup": rest["speedup"]} if rest else {})},
                "artifacts": {"times": json.dumps(r.get("times"))}}

    def baseline(self) -> dict:
        """The base's time per op of a decode step, by phase, under each load."""
        with self.gpu():
            return {n: self.bench(self.s.repo / BIN, self.base, n)["times"] for n in self.s.loads}

    def versus(self, code: str, base: str) -> dict:
        """`code` against the program `base` on the target's steps: the geometric mean of its speedups under the
        loads, the low end of its interval, and whether any load is slower beyond noise."""
        built, kernels = self.build(code, base), self.build(base) / "kernels"
        with self.gpu():
            abs_ = [phases(self.bench(built / "insystem", built / "kernels", n, "--ab", "--base-kernels", kernels)["ab"],
                           self.s.target)[0] for n in self.s.loads]
        return {"speedup": math.prod(ab["speedup"] for ab in abs_) ** (1 / len(abs_)), "score_low": score_low(abs_),
                "slower": float(any(ab["ci95"][1] < 1 for ab in abs_))}

    def stage(self, code: str, stage: int) -> dict:
        """{metrics, artifacts} of one of the judge's stages. A timed program's score is the geometric mean of
        its speedups on the target's steps under the loads; its interval runs from the lowest low end to the
        highest high end. Its speedups on the other steps are reported beside them, with whether any is slower
        beyond noise."""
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
                rs = {n: self.bench(built / "insystem", built / "kernels", n, "--ab", "--base-kernels", self.base)
                      for n in self.s.loads}
            except ValueError as e:
                return {"metrics": {"correct": 0.0}, "artifacts": {"error": str(e)}}
        try:
            split = {n: phases(r["ab"], self.s.target) for n, r in rs.items()}
        except ValueError as e:
            return {"metrics": {"correct": 0.0}, "artifacts": {"error": str(e)}}
        abs_ = {n: s[0] for n, s in split.items()}
        other = split[self.s.loads[0]][1]
        rest = {n: s[2] for n, s in split.items() if s[2]}
        return {"metrics": {"correct": 1.0,
                            "combined_score": math.prod(ab["speedup"] for ab in abs_.values()) ** (1 / len(abs_)),
                            "score_low": score_low(list(abs_.values())),
                            "ci95_low": min(ab["ci95"][0] for ab in abs_.values()),
                            "ci95_high": max(ab["ci95"][1] for ab in abs_.values()),
                            "slower": float(any(ab["ci95"][1] < 1 for ab in abs_.values())),
                            "steps": sum(ab["steps"] for ab in abs_.values()),
                            **{f"speedup_at_{n}": ab["speedup"] for n, ab in abs_.items()},
                            **{f"{other}_speedup_at_{n}": ab["speedup"] for n, ab in rest.items()},
                            **({f"{other}_slower": float(any(ab["ci95"][1] < 1 for ab in rest.values()))}
                               if rest else {})},
                "artifacts": {"decode_ms_by_batch": json.dumps({n: r["ab"].get("buckets") for n, r in rs.items()}),
                              "plans": json.dumps(rs[self.s.loads[0]].get("kernels"))}}
