"""One run: an arm's server started fresh, the schedule driven against it, raw rows and a manifest written."""
from __future__ import annotations

import asyncio
import gzip
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import open_loop_client, schedule


def start(arm: dict, cmd: str, log: Path) -> subprocess.Popen:
    """The arm's launch command, in its own process group, output to `log`."""
    cwd = arm.get("cwd") and Path(arm["cwd"]).expanduser()
    return subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=log.open("w"),
                            stderr=subprocess.STDOUT, start_new_session=True)


def wait_ready(proc: subprocess.Popen, url: str, timeout_s: float) -> None:
    """Poll the arm's readiness path until it answers 200."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"the server exited with {proc.returncode} before it was ready")
        try:
            if urllib.request.urlopen(url, timeout=2).status == 200:
                return
        except (urllib.error.URLError, OSError):
            time.sleep(0.2)
    raise RuntimeError(f"the server was not ready at {url} after {timeout_s} s")


def stop(proc: subprocess.Popen, arm: dict) -> None:
    """End the server: its process group, then the arm's own stop command (a container's removal)."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if proc.poll() is None:
            os.killpg(proc.pid, sig)
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                pass
    if arm.get("stop"):
        subprocess.run(arm["stop"], shell=True, capture_output=True)


def _out(cmd: str, cwd=None) -> str | None:
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    return (r.stdout or r.stderr).strip() or None


def environment(arm: dict) -> dict:
    """The engine's version and the machine: hardware and driver."""
    cwd = arm.get("cwd") and Path(arm["cwd"]).expanduser()
    return {"version": arm.get("version") and _out(arm["version"], cwd), "platform": platform.platform(),
            "python": platform.python_version(), "cpus": os.cpu_count(),
            "gpu": shutil.which("nvidia-smi") and _out(
                "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")}


def run(cfg_path: str | Path, arm_name: str, out: Path, phase_s: float, seed: int, rate: float = 1.0,
        shuffled: bool = False, sessions: str = "idle", only: str | None = None, train: bool = False,
        library: Path | None = None, port: int | None = None, args: str = "") -> dict:
    """One run in `out`: rows.jsonl.gz, manifest.json and server.log. A training run writes into `library`;
    any other run of a trained arm serves from a copy of it. `args` are added to the launch command and name the
    arm with it."""
    cfg = schedule.load(cfg_path)
    arm, seeds = cfg["arm"][arm_name], cfg["seeds"]
    if seed not in seeds["train" if train else "test"]:
        raise ValueError(f"seed {seed} is not a {'train' if train else 'test'} seed of {cfg_path}")
    out.mkdir(parents=True, exist_ok=True)
    lib = None
    if train:
        lib = Path(library)
        lib.mkdir(parents=True, exist_ok=True)
    elif arm.get("library"):
        lib = out / "library"
        shutil.rmtree(lib, ignore_errors=True)               # left by a run that did not finish
        if arm["library"] == "trained":
            shutil.copytree(library, lib)
        else:
            lib.mkdir()
    port = port or cfg["run"]["port"]
    url = f"http://127.0.0.1:{port}"
    sched = schedule.generate(cfg, phase_s, seed, rate, shuffled, sessions, only)
    opens, sess = open_loop_client.build(cfg, sched, url)              # every prompt is built before the clock starts
    fields = {**cfg["model"], "port": port, "library": lib and lib.resolve()}
    cmd = f"{arm['cmd'].format(**fields)} {args}".strip()
    proc = start(arm, cmd, out / "server.log")
    try:
        wait_ready(proc, url + arm["ready"], cfg["run"]["ready_s"])
        rows, wall = asyncio.run(open_loop_client.drive(url, opens, sess, cfg["run"]["timeout_s"]))
    finally:
        stop(proc, arm)
    with gzip.open(out / "rows.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    manifest = {"arm": f"{arm_name} {args}".strip(), "mode": "train" if train else "steady" if only else "shift", "seed": seed,
                "phase_s": phase_s, "rate": rate, "order": sched["order"], "sessions": sessions, "only": only,
                "wall_start": wall, "phases": sched["phases"], "launch": cmd,
                "environment": environment(arm), "headroom": open_loop_client.headroom(rows), "requests": len(rows),
                "config_sha256": hashlib.sha256(Path(cfg_path).read_bytes()).hexdigest(), "config": cfg}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return manifest


def sweep(cfg_path: str | Path, out: Path, arms: list[str] | None = None) -> None:
    """Every run of the config's factors for each arm, one after another; a run with a manifest is not repeated."""
    cfg = schedule.load(cfg_path)
    f, phases = cfg["factors"], schedule.order(cfg, False, 0)

    def once(arm, name, **kw):
        if not (out / arm / name / "manifest.json").exists():
            m = run(cfg_path, arm, out / arm / name, **kw)
            print(f"{arm}/{name}: {m['requests']} requests, client lag p99 {m['headroom'].get('lag_p99_ms')} ms", flush=True)

    for arm in arms or list(cfg["arm"]):
        lib = out / arm / "library"
        if cfg["arm"][arm].get("library") == "trained":
            for seed in cfg["seeds"]["train"]:
                once(arm, f"train-s{seed}", seed=seed, train=True, library=lib, **cfg["train"])
        for seed in cfg["seeds"]["test"]:
            for phase_s in f["phase_s"]:
                for rate in f["rate"]:
                    kw = {"phase_s": phase_s, "seed": seed, "rate": rate, "library": lib}
                    for p in phases:
                        once(arm, f"steady-{p}-p{phase_s}-r{rate}-s{seed}", only=p, **kw)
                    for order in f["order"]:
                        for mode in f["sessions"]:
                            once(arm, f"shift-p{phase_s}-{order}-r{rate}-{mode}-s{seed}", shuffled=order == "shuffled",
                                 sessions=mode, **kw)
