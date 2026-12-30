"""agentx: InferenceX's AgentX (coding-agent traces replayed by AIPerf), as insystem's bench/run.py runs it."""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from evals.loadgen import regime_measure as M

FACT = ("InferenceX's AgentX through AIPerf: recorded coding-agent sessions (long contexts, mostly cached, think time "
        "between turns) replayed closed loop by a number of agent clients for 900 s each; one client count at the "
        "min tier, three at full; `curve` has every count",
        "the highest output tokens/s over the client counts", "none")
SCENARIO, DATASET, SEED, DURATION_S = "inferencex-agentx-mvp", "semianalysis_cc_traces_weka_062126", 20260707, 900
USERS = {"min": (64,), "full": (16, 64, 256)}     # insystem's bench/grid.json: the quick AgentX grid


def aiperf() -> str | None:
    """The AIPerf binary: $AIPERF, on PATH, or where insystem's tools/gpu-setup.sh installs it."""
    return os.environ.get("AIPERF") or shutil.which("aiperf") or next(
        (str(p) for p in [Path.home() / "venvs/aiperf/bin/aiperf"] if p.exists()), None)


def level(d: dict, users: int) -> dict:
    """One client count's numbers from AIPerf's export (seconds, tokens/s)."""
    def get(key, stat="avg", scale=1.0):
        v = (d.get(key) or {}).get(stat)
        return None if v is None else v * scale
    reasons = list(d.get("runtime_submission_invalid_reasons") or [])
    return {"users": users, "n": get("request_count"), "error": get("error_request_count") or 0,
            "output_tok_per_s": get("output_token_throughput"), "total_tok_per_s": get("total_token_throughput"),
            "tok_per_s_per_user_p50": get("output_token_throughput_per_user", "p50"),
            "ttft_p50_s": get("time_to_first_token", "p50", 1e-3), "ttft_p99_s": get("time_to_first_token", "p99", 1e-3),
            "tpot_p50_s": get("inter_token_latency", "p50", 1e-3), "tpot_p99_s": get("inter_token_latency", "p99", 1e-3),
            "in_flight": get("effective_concurrency"), "cache_read_share": get("overall_usage_prompt_cache_read_pct", scale=0.01),
            "elapsed_s": DURATION_S, "valid": not reasons, "invalid_reasons": reasons}


def run(ctx: M.Ctx) -> dict:
    """AgentX at each of the tier's client counts; headline: the highest output tokens/s among the valid ones."""
    exe = aiperf()
    if exe is None:
        return M.result("agentx", "output_tok_per_s", None, "higher",
                        {"valid": False, "invalid_reasons": ["aiperf is not installed (pip install aiperf, or set AIPERF)"]})
    curve = []
    for users in USERS[ctx.tier]:
        out = Path(tempfile.mkdtemp(prefix=f"agentx-c{users}-"))
        r = subprocess.run([exe, "profile", "--scenario", SCENARIO, "--url", ctx.url.split("://")[-1], "--model", ctx.model,
                            "--tokenizer", ctx.model, "--endpoint-type", "chat", "--streaming", "--use-server-token-count",
                            "--public-dataset", DATASET, "--max-context-length", str(ctx.max_model_len),
                            "--concurrency", str(users), "--benchmark-duration", str(DURATION_S),
                            "--random-seed", str(SEED), "--ui", "simple", "--output-artifact-dir", str(out)],
                           capture_output=True, text=True)
        export = out / "profile_export_aiperf.json"
        if r.returncode or not export.exists():
            curve.append({"users": users, "valid": False,
                          "invalid_reasons": [f"aiperf exited {r.returncode}: {(r.stderr or r.stdout)[-500:]}"]})
        else:
            curve.append(level(json.loads(export.read_text()), users))
    good = [c for c in curve if c["valid"] and c["output_tok_per_s"] is not None]
    best = max(good, key=lambda c: c["output_tok_per_s"]) if good else curve[-1]
    return M.result("agentx", "output_tok_per_s", best["output_tok_per_s"] if good else None, "higher", best,
                    users=best["users"], curve=curve)
