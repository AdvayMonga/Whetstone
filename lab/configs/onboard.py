"""A customer's serving as a config search task: their serve command, GPU price, traffic and eval in, a target and a task
out, under local/customers/<name>/ (never in git).

  lab configs onboard --name NAME --serve "vllm serve MODEL [flags]" --gpu-usd-per-hour USD [--image IMAGE]
                      [--log LOG.jsonl] [--objective cost|goodput] [--regime R] [--chat-kwargs JSON]
                      [--eval CMD --eval-score KEY --eval-max-drop D]

Flags the space searches become the base config; the rest are served as they are (`fixed`), except the ones the
search's own launch sets (host, port, served name, API key), which only the exported command keeps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path

from lab.configs import space as S
from lab.targets import engine

CUSTOMERS = Path("local/customers")
SPACES = Path("lab/configs/spaces")
LAUNCH_OWNED = ("host", "port", "addr", "served-model-name", "api-key")     # the search's launch sets these itself
KEPT_ON_INSYSTEM = ("max-model-len", "served-model-name", "api-key")   # all another engine's command keeps on insystem
DEFAULT_MAX_MODEL_LEN = 32768

TARGET = """\
# {name}'s target: the model, its latency limits and the correctness reference (lab configs onboard).
# [engine] is the VM's Python tooling (the reference build); the engine searched is the task's space.

[model]
name = {model}
chat_kwargs = {chat_kwargs}
max_model_len = {max_model_len}

[engine]
repo = "../inference-server"
python = ".venv/bin/python"
launch = "python -m uvicorn inference_server.server:app --host 127.0.0.1 --port {{port}}"
test = "python -m pytest -q -p no:cacheprovider -m 'not heavy and not needs_host'"
lint = "python -m ruff check ."
deps = ["pyproject.toml", "uv.lock"]
build = '''uv sync --locked --extra dev --extra flashinfer --no-install-project && uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --reinstall "torch==$(awk '/^name = "torch"$/{{getline; sub(/version = "/,""); sub(/"/,""); print; exit}}' uv.lock)" --index-url https://download.pytorch.org/whl/cu130'''

[reference]
dir = {reference}

[limits]
interactive = {{ ttft_s = {ittft}, tpot_s = {itpot} }}
conversational = {{ ttft_s = {cttft}, tpot_s = {ctpot} }}
"""


@dataclass
class Serving:
    """A parsed serve command."""
    model: str
    env: dict[str, str] = field(default_factory=dict)
    flags: list[tuple[str, str | bool]] = field(default_factory=list)   # (name, value); True/False for bare flags
    engine: str = ""                                                    # the word before `serve`


def parse_serve(cmd: str) -> Serving:
    """`[NAME=VALUE ...] vllm serve MODEL [--flag [value] | --flag=value | --no-flag ...]`; `--model M` also names it."""
    toks, env = shlex.split(cmd), {}
    while toks and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", toks[0]):
        k, v = toks.pop(0).split("=", 1)
        env[k] = v
    if "serve" not in toks:
        raise ValueError(f"not a serve command: {cmd!r}")
    rest, model, flags = toks[toks.index("serve") + 1:], None, []
    if rest and not rest[0].startswith("-"):
        model = rest.pop(0)
    while rest:
        tok = rest.pop(0)
        if not tok.startswith("--"):
            raise ValueError(f"unexpected {tok!r} in the serve command")
        name, eq, val = tok[2:].partition("=")
        if eq:
            flags.append((name, val))
        elif rest and (not rest[0].startswith("-") or re.fullmatch(r"-[\d.]+", rest[0])):     # -1 is a value, -tp a flag
            flags.append((name, rest.pop(0)))
        elif name.startswith("no-"):
            flags.append((name[3:], False))
        else:
            flags.append((name, True))
    model = model or next((str(v) for k, v in flags if k == "model"), None)
    if not model:
        raise ValueError("the serve command names no model")
    i = toks.index("serve")
    return Serving(model, env, [(k, v) for k, v in flags if k != "model"], toks[i - 1] if i else "")


def to_insystem(serving: Serving) -> Serving:
    """Another engine's serving moved onto insystem: its model, limits and names, insystem's defaults for the rest."""
    f = dict(serving.flags)
    addr = f"{f.get('host', '0.0.0.0')}:{f.get('port', 8000)}"
    return Serving(serving.model, {}, [(k, v) for k, v in serving.flags if k in KEPT_ON_INSYSTEM] + [("addr", addr)],
                   "insystem")


def _coerce(knob: S.Knob, v):
    """A command-line value as the type of the knob's values."""
    kinds = {type(x) for x in knob.values}
    if bool in kinds:
        return v if isinstance(v, bool) else v.lower() in ("1", "true", "yes")
    if isinstance(v, bool):
        raise ValueError(f"--{knob.name} needs a value")
    return int(v) if int in kinds else float(v) if float in kinds else v


def split(serving: Serving, space: S.Space) -> tuple[dict, dict, list[str], list[str], int | None]:
    """The serving's base config, the knob values it adds, its fixed flags, the launch-owned ones, its max length."""
    base, values, fixed, owned, max_len = {}, {}, [], [], None
    for k, v in [*serving.flags, *serving.env.items()]:
        if v is False and f"no-{k}" in space.knobs:          # --no-X where the space's knob is named no-X
            k, v = f"no-{k}", True
        knob = space.knobs.get(k)
        if k == "max-model-len":
            max_len = int(v)
        elif knob is not None and knob.kind != "model":
            base[k] = _coerce(knob, v)
            if base[k] not in knob.values:
                values[k] = [*knob.values, base[k]]
        elif k in serving.env:
            raise ValueError(f"{k}={v}: the {space.name} space has no such variable")
        else:
            (owned if k in LAUNCH_OWNED else fixed).extend(_flag(k, v))
    return base, values, fixed, owned, max_len


def _flag(k: str, v) -> list[str]:
    return [f"--{k}"] if v is True else [f"--no-{k}"] if v is False else [f"--{k}", str(v)]


def _toml(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml(x) for x in v) + "]"
    return "{ " + ", ".join(f"{json.dumps(k)} = {_toml(x)}" for k, x in v.items()) + " }" if v else "{}"


def onboard(a, root: Path = engine.ENV_ROOT) -> Path:
    """The customer's dir with target.toml, task.toml and, from a log, traffic/; returns the task's path."""
    from evals.loadgen.runner import INTERACTIVE
    space_path = SPACES / f"{a.space}.toml"
    space = S.load(root / space_path)
    serving = parse_serve(a.serve)
    if space.name == "insystem" and serving.engine != "insystem":
        dropped = [k for k, _ in [*serving.flags, *serving.env.items()] if k not in KEPT_ON_INSYSTEM]
        print(f"onboard: from {serving.engine or 'their'} command onto insystem's defaults; dropped: {dropped}",
              file=sys.stderr)
        serving = to_insystem(serving)
    base, values, fixed, owned, max_len = split(serving, space)
    space.with_values(values).normalize(base)
    d = CUSTOMERS / a.name
    (root / d).mkdir(parents=True, exist_ok=True)
    chat_kwargs = json.loads(a.chat_kwargs or "{}")
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", serving.model)
    if chat_kwargs:                  # the reference's prompts depend on them: one reference per model and kwargs
        slug += "-" + hashlib.sha256(json.dumps(chat_kwargs, sort_keys=True).encode()).hexdigest()[:8]
    (root / d / "target.toml").write_text(TARGET.format(
        name=a.name, model=json.dumps(serving.model), chat_kwargs=_toml(chat_kwargs),
        max_model_len=max_len or DEFAULT_MAX_MODEL_LEN, reference=json.dumps(f"local/equiv/ref-{slug}"),
        ittft=INTERACTIVE.ttft_s, itpot=INTERACTIVE.tpot_s, cttft=a.ttft_s, ctpot=a.tpot_s))
    traffic = None
    if a.log:
        from evals.loadgen import logs
        traffic = d / "traffic"
        print(json.dumps(logs.build(a.log, root / traffic)), file=sys.stderr)
    regime = a.regime or ("realistic" if traffic else "shared_prefix_multi_turn")
    search = {"space": space_path.as_posix(), "target": (d / "target.toml").as_posix(), "objective": a.objective,
              "regime": regime, "gpu_usd_per_hour": a.gpu_usd_per_hour, "cost_weight": 1.0, "base": base,
              "values": values, "fixed": fixed, "deploy": owned, "image": a.image or space.image}
    lines = [f"# {a.name}'s config search (lab configs onboard): their serving today as the base.",
             f"# their serve command: {a.serve}", "", "[search]"]
    lines += [f"{k} = {_toml(v)}" for k, v in search.items() if v not in ({}, [], None)]
    if traffic:
        lines += ["", "[traffic]", f"dir = {_toml(traffic.as_posix())}"]
    if a.eval:
        lines += ["", "[benchmark]", f"cmd = {_toml(a.eval)}", f"score = {_toml(a.eval_score)}",
                  f"max_drop = {_toml(a.eval_max_drop)}"]
    task = d / "task.toml"
    (root / task).write_text("\n".join(lines) + "\n")
    return task


def main(argv: list[str] | None = None) -> int:
    from evals.loadgen.runner import CONVERSATIONAL
    ap = argparse.ArgumentParser(prog="lab configs onboard", description=__doc__.split("\n")[0])
    ap.add_argument("--name", required=True, help="the customer's directory name under local/customers/")
    ap.add_argument("--serve", required=True, help="their serve command, as they run it today")
    ap.add_argument("--gpu-usd-per-hour", type=float, required=True, help="what one of their GPUs costs them")
    ap.add_argument("--space", default="vllm", help="lab/configs/spaces/<space>.toml")
    ap.add_argument("--image", help="the engine image they serve (default: the space's)")
    ap.add_argument("--log", type=Path, help="their request log (see `lab traffic import`)")
    ap.add_argument("--objective", default="cost", choices=("cost", "goodput"))
    ap.add_argument("--regime", help="default: realistic with a log, else shared_prefix_multi_turn")
    ap.add_argument("--ttft-s", type=float, default=CONVERSATIONAL.ttft_s, help="their p99 time-to-first-token limit")
    ap.add_argument("--tpot-s", type=float, default=CONVERSATIONAL.tpot_s, help="their p99 time-per-token limit")
    ap.add_argument("--chat-kwargs", help="JSON chat_template_kwargs their requests send")
    ap.add_argument("--eval", help="their eval command with {url} and {model}; its last stdout line is JSON")
    ap.add_argument("--eval-score", default="score")
    ap.add_argument("--eval-max-drop", type=float, default=1.0)
    a = ap.parse_args(argv)
    try:
        task = onboard(a)
    except (ValueError, OSError, S.ConfigError) as e:
        print(f"lab configs onboard: {e}", file=sys.stderr)
        return 2
    print(f"wrote {task.parent}/: target.toml, task.toml{', traffic/' if a.log else ''}\n"
          f"next: lab configs run --task {task} --n loop --budget USD")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
