"""One config on this GPU host served by the space's launch command until the block ends (lab/engine_evaluator.py judges it)."""
from __future__ import annotations

import os
import signal
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from evals.targets import target_spec
from lab.configs.space import Config
from lab.configs.config_search_task import Task

POLL_S = 2.0


def get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read().decode()


class ServeError(RuntimeError):
    pass


class Server:
    """Serves configs of `task` for target `t`'s model."""

    def __init__(self, task: Task, t: target_spec.Target):
        self.task, self.t, self.space = task, t, task.space

    @contextmanager
    def serve(self, config: Config, work: Path, port: int = 8100):
        """The engine serving `config` until the block ends; yields its URL. Raises ServeError if it never serves."""
        from evals.baselines.engine_comparison import gpu_free
        work.mkdir(parents=True, exist_ok=True)
        if not gpu_free():
            raise RuntimeError("the GPU is still held by another process")
        cmd = self.space.command(config, self.t.model, port, self.t.max_model_len, self.task.image, self.task.fixed)
        (work / "launch.sh").write_text(cmd + "\n")
        url = f"http://127.0.0.1:{port}"
        with open(work / "serve.log", "a") as log:
            proc = subprocess.Popen(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                    env={**os.environ, **self.space.env(config)})
        try:
            t0 = time.monotonic()
            while True:
                if proc.poll() is not None:
                    raise ServeError(f"the engine exited with {proc.returncode}: {_tail(work / 'serve.log')}")
                if time.monotonic() - t0 > self.space.startup_timeout_s:
                    raise ServeError(f"the engine did not serve within {self.space.startup_timeout_s:.0f} s")
                try:
                    if get(url + self.space.health)[0] == 200:
                        break
                except OSError:
                    pass
                time.sleep(POLL_S)
            self.ready_s = time.monotonic() - t0        # launch to serving
            yield url
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
            if self.space.stop:
                subprocess.run(self.space.stop, shell=True, capture_output=True)
            gpu_free()


def _tail(path: Path, n: int = 2000) -> str:
    return path.read_text()[-n:] if path.exists() else ""
