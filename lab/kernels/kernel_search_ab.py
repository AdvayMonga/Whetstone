"""lab kernels ab --task T --shapes SHAPES.json --out DIR [--initial PROGRAM.py] [--evals N] [--budget USD]
                             [--model M] [--seeds K] [--device cuda] [--arms A,B]

The agents (`kernels.agents`, with --budget; the default), the evolutionary search (`kernels.evsearch`) and
OpenEvolve on one task, with the same shapes,
start, evaluator, model and promotion; each winner goes through `gate` and the per-arm summary is written to
<out>/ab.json. An arm dir with a result.json is reused. The arms read <out>/seen_shapes.json, which has no held-out
shape; every arm ends before any winner is gated, and the held-out shapes are in a file only while one is."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import torch


def _last_json(text: str) -> dict:
    lines = [x for x in text.splitlines() if x.startswith("{")]
    return json.loads(lines[-1]) if lines else {}


def _openevolve(a, out: Path, seed: int) -> dict:
    import yaml
    from lab.kernels.evolve import openevolve_run
    cfg = yaml.safe_load((openevolve_run.HERE / "config.yaml").read_text())
    cfg["llm"]["models"] = [{"name": a.model, "weight": 1.0}]
    cfg["random_seed"] = seed
    cfg["prompt"]["template_dir"] = str(openevolve_run.HERE / "prompts")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        openevolve_run.main(["run", "--task", a.task, "--shapes", a.shapes, "--out", str(out), "--iterations", str(a.evals - 1),
                  "--config", str(out / "config.yaml"), "--device", a.device,
                  *(["--initial", a.initial] if a.initial else [])])
    return _last_json(buf.getvalue())


def _search(a, out: Path, seed: int) -> dict:
    from lab.kernels.evsearch.__main__ import main
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        main(["--task", a.task, "--shapes", a.shapes, "--out", str(out), "--device", a.device, "--seed", str(seed),
              *(["--initial", a.initial] if a.initial else [])], namer=a.model, writer=a.model, retime_k=3, detector=None)
    return _last_json(buf.getvalue())


def _agents(a, out: Path, seed: int) -> dict:
    from lab.kernels.agents.kernel import main
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        main(["--task", a.task, "--shapes", a.shapes, "--out", str(out), "--device", a.device, "--budget",
              str(a.budget), *(["--initial", a.initial] if a.initial else [])])
    return _last_json(buf.getvalue())


ARMS = {"kernels.agents": _agents, "kernels.evsearch": _search, "openevolve": _openevolve}


def _gate(a, program: Path, shapes: Path) -> dict:
    from lab.kernels.evolve import openevolve_run
    from lab.kernels.eval.ship import gate_passed
    remote = os.environ.get("KERNEL_EVAL_SSH")
    if remote:                    # the GPU is where the evaluator runs: the gate runs there, on copies sent by stdin
        tar = io.BytesIO()
        with tarfile.open(fileobj=tar, mode="w") as t:
            t.add(shapes, "shapes.json")
            t.add(program, "best_program.py")
        cmd = ('d=$(mktemp -d) && tar -xf - -C "$d" && ' + os.environ.get("KERNEL_EVAL_REMOTE", "") +
               f' python -m lab.kernels.evolve gate --task {a.task} --shapes "$d/shapes.json"'
               f' --program "$d/best_program.py" --device {a.device}')
        text = subprocess.run(json.loads(remote) + [cmd], input=tar.getvalue(), capture_output=True).stdout.decode()
    else:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            openevolve_run.main(["gate", "--task", a.task, "--shapes", str(shapes), "--program", str(program), "--device", a.device])
        text = buf.getvalue()
    g = json.loads(text[text.index("{"):]) if "{" in text else {}       # gate prints one indented JSON object
    return {**g, "passed": gate_passed(g) if g else False}


def _cost(arm_dir: Path) -> dict:
    from whetstone.records import ledger
    rid = json.loads((arm_dir / "result.json").read_text()).get("ledger")
    rec = next((r for r in ledger.records(ledger.ROOT) if r.get("id") == rid), None) if rid else None
    return (rec or {}).get("cost") or {}


def main(argv: list[str] | None = None, sets: dict | None = None) -> int:
    """`sets`: the shape sets, in place of --shapes (then no file here holds the held-out shapes while an arm runs)."""
    from lab.kernels.tasks import shapes as shapes_mod
    ap = argparse.ArgumentParser(prog="lab kernels ab")
    ap.add_argument("--task", required=True)
    ap.add_argument("--shapes", required=sets is None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--initial")
    ap.add_argument("--evals", type=int, default=30)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--budget", type=float, default=10.0, help="dollars the kernels.agents arm spends on the task")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--arms", default="kernels.agents", help=f"comma-separated, of: {', '.join(ARMS)}")
    a = ap.parse_args(argv)
    arms = [x for x in a.arms.split(",") if x]
    unknown = [x for x in arms if x not in ARMS]
    if unknown:
        ap.error(f"unknown arms {unknown}; one of {list(ARMS)}")
    out, rows, done = Path(a.out), [], []
    out.mkdir(parents=True, exist_ok=True)
    full = sets or shapes_mod.read(a.shapes)
    a.shapes = str(shapes_mod.write(out / "seen_shapes.json", shapes_mod.seen_only(full)))
    for seed in range(a.seeds):
        for arm in arms:
            d = out / f"{arm}-{seed}"
            d.mkdir(parents=True, exist_ok=True)
            if (d / "result.json").exists():         # a finished arm from an earlier invocation is kept, not rerun
                res = json.loads((d / "result.json").read_text())
            else:
                res = ARMS[arm](a, d, seed)
                (d / "result.json").write_text(json.dumps(res, default=str))
            done.append((arm, seed, d, res))
    with tempfile.TemporaryDirectory() as tmp:
        held = shapes_mod.write(Path(tmp) / "shapes.json", full)
        for arm, seed, d, res in done:
            g = _gate(a, d / "best_program.py", held)
            (d / "gate.json").write_text(json.dumps(g, indent=1))       # what `lab.kernels.evolve ship --gate` reads
            c = _cost(d)
            m = (g.get("metrics") or {})
            rows.append({"arm": arm, "seed": seed, "seen_score": m.get("combined_score"),
                         "heldout_speedup": m.get("heldout_speedup"), "heldout_vs_seen": m.get("heldout_vs_seen"),
                         "gates_passed": g["passed"],
                         "usd": c.get("usd"), "model_calls": c.get("model_calls"), "evals": c.get("evals"),
                         "ledger": res.get("ledger")})
            (out / "ab.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
