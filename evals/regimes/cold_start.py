"""cold_start: process launch to first correct token with empty compile caches, plus the warm figure."""
import os
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from evals.loadgen.timed_chat_request import Request, send, wall_clock

PROBE = [{"role": "user", "content": "What is 17 + 25? Reply with the number only."}]


def run(url: str, model: str, cmd: str, expect: str = "42", timeout_s: float = 1800.0, poll_s: float = 0.25,
        warm: bool = True, log_dir: str | None = None) -> dict:
    """Launch `cmd` with empty compile caches, poll until a reply contains `expect`, report seconds from launch to it.
    With `warm`, relaunch on the now-filled caches and report that too."""
    cache = tempfile.mkdtemp(prefix="bg-coldstart-")
    env = {**os.environ, "VLLM_CACHE_ROOT": f"{cache}/vllm", "TORCHINDUCTOR_CACHE_DIR": f"{cache}/inductor",
           "TRITON_CACHE_DIR": f"{cache}/triton", "TORCH_EXTENSIONS_DIR": f"{cache}/torch_extensions",
           "CUDA_CACHE_PATH": f"{cache}/nv"}
    out = {"regime": "cold_start", "objective": "first_correct_token_s", "better": "lower", "cmd": cmd}
    try:
        for label in (("cold", "warm") if warm else ("cold",)):
            out[label] = _launch_once(url, model, cmd, env, expect, timeout_s, poll_s, log_dir, label)
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    out["value"] = out["cold"].get("first_correct_token_s")
    out["valid"] = out["value"] is not None
    out["invalid_reasons"] = [] if out["valid"] else [out["cold"].get("detail", "no correct token")]
    return out


def _launch_once(url, model, cmd, env, expect, timeout_s, poll_s, log_dir, label) -> dict:
    log = open(Path(log_dir) / f"cold_start_{label}.log", "w") if log_dir else subprocess.DEVNULL
    clock = wall_clock()
    proc = subprocess.Popen(cmd, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    attempts, res = 0, {"first_correct_token_s": None}
    try:
        while clock() < timeout_s:
            if proc.poll() is not None:
                res["detail"] = f"process exited with {proc.returncode} before a correct token"
                break
            attempts += 1
            t = clock()
            row = send(url, model, Request(f"cold-{label}-{attempts}", PROBE, 8), t, clock, timeout=30)
            if row.status == "ok" and expect in row.text:
                res = {"first_correct_token_s": row.ttft_s + t, "attempts": attempts, "answer": row.text}
                break
            if row.status == "ok":
                res["detail"] = f"server answered {row.text!r}, expected {expect!r}"
            time.sleep(poll_s)
        else:
            last = res.get("detail")
            res["detail"] = f"no correct token within {timeout_s:.0f} s" + (f"; last: {last}" if last else "")
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=60)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if log_dir:
            log.close()
    return res
