"""An engine's search space: how to serve it, the knobs it can be served with, and the groups they are tuned in.

A space TOML has [server] (image, launch, serve, stop, health, metrics, metrics_prefix, api, startup_timeout_s, flags,
reserved), [groups.<name>] (branch, hint), [knobs."<name>"] (kind, group, values, gpus) and [flag_groups] (the engine's
own flag group -> a group here). A config is {knob: value}; a knob it leaves out, or sets to DEFAULT, is the engine's
own default and is not passed. `flags` prints the engine's flags: on a run every flag in a mapped group is a knob.
"""
from __future__ import annotations

import re
import shlex
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

DEFAULT = "default"
KINDS = ("arg", "env", "model")

Config = dict


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Knob:
    name: str               # the engine's flag (without --) or environment variable
    kind: str               # arg: a command-line flag | env: an environment variable | model: the checkpoint served
    group: str
    values: tuple           # what it may be set to besides DEFAULT; empty: anything (a model knob: nothing)
    gpus: bool = False      # its value is the GPUs one replica uses
    help: str = ""          # the engine's own help for the flag


@dataclass(frozen=True)
class Group:
    name: str
    branch: bool            # a change here starts a branch; other groups are tuned within one
    hint: str               # how to estimate the most a branch could gain from this group


@dataclass(frozen=True)
class Space:
    path: Path
    image: str              # the engine's container image, unless a task names its own
    launch: str             # shell command; {image} {model} {port} {devices} {args} {env} {max_model_len} {served}
    serve: str              # the customer's own serve command; {model} {max_model_len} {args}
    stop: str               # shell command run after the launch's process group is killed
    health: str
    metrics: str            # GET path of the engine's Prometheus metrics
    metrics_prefix: str     # the metrics kept
    api: str                # the correctness gate's logprobs adapter: vllm | sglang | none
    startup_timeout_s: float
    groups: dict[str, Group]
    knobs: dict[str, Knob]
    flags: str = ""         # shell command printing the engine's flags by group; {image}
    reserved: tuple[str, ...] = ()              # flags the launch or the harness owns: never knobs
    flag_groups: tuple[tuple[str, str], ...] = ()   # (the engine's flag group, the group here its flags are tuned in)

    @property
    def name(self) -> str:
        return self.path.stem

    def with_values(self, values: dict) -> "Space":
        """This space with each named knob's values replaced, e.g. a customer's own checkpoints."""
        unknown = sorted(set(values) - set(self.knobs))
        if unknown:
            raise ConfigError(f"no knob {unknown} in {self.name}")
        return replace(self, knobs={**self.knobs, **{k: replace(self.knobs[k], values=tuple(v))
                                                     for k, v in values.items()}})

    def with_flags(self, text: str) -> "Space":
        """This space with every flag of the engine's help `text` in a mapped group as a knob of any value; the
        TOML's own knobs keep their group and kind and lose their value lists."""
        to, knobs, group, name = dict(self.flag_groups), {}, None, None
        for line in text.splitlines():
            head, flag = re.fullmatch(r"(\S[^:]*):", line), re.match(r"  --([a-z0-9-]+)", line)
            if head:
                group, name = to.get(head[1]), None
            elif flag:
                name = flag[1].removeprefix("no-") if flag[1] not in self.knobs else flag[1]
                old = self.knobs.get(name)
                if name in self.reserved or (old is None and group is None) or name in knobs:
                    name = None
                    continue
                knobs[name] = (replace(old, values=()) if old and old.kind != "model"
                               else old or Knob(name, "arg", group, ()))
            if name:
                knobs[name] = replace(knobs[name], help=(knobs[name].help + " " + line.strip()).strip())
        return replace(self, knobs={**self.knobs, **knobs})

    def normalize(self, config: Config) -> Config:
        """`config` checked against the space, its DEFAULTs dropped, its knobs in a stable order."""
        for k, v in config.items():
            if k not in self.knobs:
                raise ConfigError(f"no knob {k!r} in {self.name}")
            n = self.knobs[k]
            if v != DEFAULT and (n.values or n.kind == "model") and v not in n.values:
                raise ConfigError(f"{k} = {v!r} is not one of {[DEFAULT, *n.values]}")
        return {k: config[k] for k in sorted(config) if config[k] != DEFAULT}

    def branch(self, config: Config) -> tuple:
        """The branch `config` is on: its settings of the branch groups' knobs."""
        return tuple((k, v) for k, v in sorted(config.items()) if self.groups[self.knobs[k].group].branch)

    def changed(self, parent: Config, child: Config) -> set[str]:
        """The groups whose knobs differ between two configs."""
        return {self.knobs[k].group for k in set(parent) | set(child) if parent.get(k) != child.get(k)}

    def gpus(self, config: Config) -> int:
        """The GPUs one replica of `config` uses."""
        return next((int(config[k]) for k, n in self.knobs.items() if n.gpus and k in config), 1)

    def args(self, config: Config) -> list[str]:
        """`config`'s flags; a knob the space does not have is a flag of the engine's help (with_flags)."""
        out = []
        for k, v in config.items():
            if k in self.knobs and self.knobs[k].kind != "arg":
                continue
            out += [f"--{k}" if v else f"--no-{k}"] if isinstance(v, bool) else [f"--{k}", str(v)]
        return out

    def env(self, config: Config) -> dict[str, str]:
        return {k: (str(int(v)) if isinstance(v, bool) else str(v))
                for k, v in config.items() if k in self.knobs and self.knobs[k].kind == "env"}

    def checkpoint(self, config: Config, model: str) -> str:
        """The checkpoint `config` serves: its model knob, else the target's model."""
        return next((str(v) for k, v in config.items() if k in self.knobs and self.knobs[k].kind == "model"), model)

    def command(self, config: Config, model: str, port: int, max_model_len: int | None, image: str | None = None,
                fixed: tuple[str, ...] = ()) -> str:
        """The launch command for a task's `fixed` flags, then `config`'s (the later wins); {env} is `-e NAME` for each of its variables
        (set in the launch's env)."""
        return self.launch.format(image=image or self.image, model=shlex.quote(self.checkpoint(config, model)),
                                  served=shlex.quote(model), port=port,
                                  devices=",".join(map(str, range(self.gpus(config)))),
                                  args=shlex.join([*fixed, *self.args(config)]), max_model_len=_max_len(max_model_len),
                                  env=" ".join(f"-e {k}" for k in self.env(config)))

    def serve_command(self, config: Config, model: str, max_model_len: int | None, fixed: tuple[str, ...] = ()) -> str:
        """`config` as the customer's own serve command, its variables in front."""
        env = [f"{k}={shlex.quote(v)}" for k, v in self.env(config).items()]
        cmd = self.serve.format(model=shlex.quote(self.checkpoint(config, model)), max_model_len=_max_len(max_model_len),
                                args=shlex.join([*fixed, *self.args(config)]))
        return " ".join(env + [shlex.join(shlex.split(cmd))])     # split and joined: no empty slots, quoting kept


def _max_len(n: int | None) -> str:
    return f"--max-model-len {n}" if n else ""


def load(path: str | Path) -> Space:
    path = Path(path).resolve()
    raw = tomllib.loads(path.read_text())
    s = raw["server"]
    groups = {g: Group(g, bool(d.get("branch", False)), d.get("hint", "")) for g, d in raw["groups"].items()}
    knobs = {}
    for k, d in raw["knobs"].items():
        if d["kind"] not in KINDS:
            raise ConfigError(f"{path}: knob {k} has kind {d['kind']!r}; one of {KINDS}")
        if d["group"] not in groups:
            raise ConfigError(f"{path}: knob {k} is in no group of {sorted(groups)}")
        knobs[k] = Knob(k, d["kind"], d["group"], tuple(d.get("values") or ()), bool(d.get("gpus", False)))
    return Space(path, s["image"], s["launch"], s["serve"], s.get("stop", ""), s.get("health", "/health"), s.get("metrics", "/metrics"),
                 s.get("metrics_prefix", ""), s.get("api", "vllm"), float(s.get("startup_timeout_s", 1800)),
                 groups, knobs, s.get("flags", ""), tuple(s.get("reserved") or ()),
                 tuple((raw.get("flag_groups") or {}).items()))
