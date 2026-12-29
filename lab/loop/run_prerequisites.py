"""What a run needs on this machine before anything is started or billed, each missing thing with its fix."""
from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from whetstone.gpu import vm as gpu_vm
from whetstone.gpu.providers import ProviderError
from evals.targets import engine_paths


@dataclass(frozen=True)
class Problem:
    what: str
    fix: str


def engine_ref(repo: Path) -> tuple[dict, tuple[Problem, ...]]:
    """The engine's commit, branch and origin URL, and the problems when it is not committed and pushed."""
    def git(*a):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True)
    sha, out = engine_paths.commit(repo, clean=True), []
    branch = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    origin = git("remote", "get-url", "origin").stdout.strip()
    if sha is None:
        out.append(Problem(f"the engine repo {repo} has uncommitted changes", "commit them, or stash them"))
    if branch in ("", "HEAD"):
        out.append(Problem("the engine repo is not on a branch",
                           "check out the branch the run's pull requests should target"))
    elif sha and git("merge-base", "--is-ancestor", sha, f"origin/{branch}").returncode:
        out.append(Problem(f"the engine's {branch} is not pushed", f"git push the engine's {branch}"))
    if not origin:
        out.append(Problem("the engine repo has no origin", "add its GitHub remote as origin"))
    return {"commit": sha, "onto": branch, "origin": origin}, tuple(out)


def setup(v: gpu_vm.VM, env=os.environ, push: bool = True) -> tuple[Problem, ...]:
    """The problems with the target, model key, GitHub token (when wins are `push`ed), store, cloud login and the
    VM's account."""
    from whetstone.records.remote import NoRemote, open_remote
    out = []
    spec = env.get("LAB_TARGET")
    if not spec or not Path(spec).resolve().is_relative_to(engine_paths.ENV_ROOT):
        out.append(Problem("LAB_TARGET names no target spec inside this repo",
                           "set LAB_TARGET=evals/targets/<name>.toml in .env"))
    if not env.get("ANTHROPIC_API_KEY"):
        out.append(Problem("no model key", "set ANTHROPIC_API_KEY in .env"))
    if push and not env.get("GH_TOKEN"):
        out.append(Problem("no GitHub token: a win could not be pushed",
                           "set GH_TOKEN in .env to a token that may push branches and open pull requests on the "
                           "engine repo"))
    try:
        open_remote(env.get("LAB_STORE"))
    except NoRemote as e:
        out.append(Problem(f"no store: {e}", "set LAB_STORE (and its credentials) in .env"))
    try:
        v.provider.get(v.name)
    except ProviderError as e:
        return (*out, Problem(f"the cloud cannot be asked: {e}", "install the provider's CLI and log in"))
    try:
        v.provider.account()
    except ProviderError as e:
        out.append(Problem(f"no service account for the VM to stop itself as: {e}",
                           "log in as a user who may create service accounts, groups and access permits"))
    return tuple(out)
