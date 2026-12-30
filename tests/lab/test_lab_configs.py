"""The config search: its space, task, score, proposals, the evaluator's helpers, the search over fakes, and the graph."""
from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from lab.configs import export, graph, onboard, propose, branch_score, config_search
from lab.configs import space as S
from lab.configs.server import ServeError
from lab.configs.propose import ProposalError, Proposer, history, reply
from lab.configs.config_search_task import Task
from lab.configs.tree import Branch, Node, Tree
from lab.engine_evaluator import benchmark_score, engine_change, parse_metrics
from evals.regimes import saturated
from lab.goal import Benchmark, Goal
from lab.loop import record
from lab.loop.run_turns import plan
from whetstone.records.remote import DirRemote

ROOT = Path(__file__).resolve().parents[2]
VLLM = ROOT / "lab/configs/spaces/vllm.toml"
INSYSTEM = ROOT / "lab/configs/spaces/insystem.toml"
SPEC = '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4}'


@pytest.fixture
def space():
    return S.load(VLLM)


def task_file(tmp_path, objective="goodput", extra="", goal=""):
    p = tmp_path / "task.toml"
    p.write_text(f'[goal]\nregime = "shared_prefix_multi_turn"\nmetric = "{objective}"\ngpu_usd_per_hour = 2.0\n{goal}'
                 f'[configs]\nspace = "{VLLM.relative_to(ROOT)}"\ncost_weight = 0.0\n'
                 f'base = {{ "max-num-seqs" = 256 }}\n{extra}')
    return p


# space

def test_space_normalizes_checks_and_renders(space):
    c = space.normalize({"max-num-seqs": 512, "enable-prefix-caching": False, "kv-cache-dtype": S.DEFAULT,
                         "VLLM_USE_FLASHINFER_SAMPLER": True, "tensor-parallel-size": 2})
    assert "kv-cache-dtype" not in c and list(c) == sorted(c)
    assert space.args(c) == ["--no-enable-prefix-caching",
                             "--max-num-seqs", "512", "--tensor-parallel-size", "2"]
    assert space.env(c) == {"VLLM_USE_FLASHINFER_SAMPLER": "1"}
    assert space.gpus(c) == 2 and space.gpus({}) == 1
    cmd = space.command(c, "Qwen/Qwen3-30B-A3B", 8100, 32768)
    assert "device=0,1" in cmd and "--max-num-seqs 512" in cmd and "-e VLLM_USE_FLASHINFER_SAMPLER" in cmd
    with pytest.raises(S.ConfigError):
        space.normalize({"max-num-seqs": 3})
    with pytest.raises(S.ConfigError):
        space.normalize({"no-such-flag": 1})


def test_insystem_space_renders_ablations_as_its_no_flags():
    s = S.load(ROOT / "lab/configs/spaces/insystem.toml")
    c = s.normalize({"no-prefix-caching": True, "max-num-seqs": 128})
    assert s.args(c) == ["--max-num-seqs", "128", "--no-prefix-caching"]
    cmd = s.command(c, "openai/gpt-oss-20b", 8100, 32768)
    assert "serve --model openai/gpt-oss-20b --addr 127.0.0.1:8100" in cmd and "--adapt-every-s 0" in cmd
    assert s.serve_command(c, "openai/gpt-oss-20b", None) == \
        "insystem serve --model openai/gpt-oss-20b --adapt-every-s 0 --max-num-seqs 128 --no-prefix-caching"
    assert "--chat-template 'a  b' --max-num-seqs" in s.serve_command(c, "m", None, ("--chat-template", "a  b"))


def test_onboarding_splits_a_serve_command_into_base_values_fixed_and_deploy_flags(tmp_path):
    cmd = ("VLLM_USE_FLASHINFER_SAMPLER=1 vllm serve org/m --max-num-seqs 384 --enable-prefix-caching "
           "--gpu-memory-utilization=0.9 --trust-remote-code --port 9000 --api-key k --max-model-len 16384")
    sv = onboard.parse_serve(cmd)
    assert sv.model == "org/m" and sv.env == {"VLLM_USE_FLASHINFER_SAMPLER": "1"}
    base, values, fixed, owned, n = onboard.split(sv, S.load(VLLM))
    assert base == {"max-num-seqs": 384, "enable-prefix-caching": True, "gpu-memory-utilization": 0.9,
                    "VLLM_USE_FLASHINFER_SAMPLER": True}
    assert values == {"max-num-seqs": [64, 128, 256, 512, 1024, 384]} and n == 16384
    assert fixed == ["--trust-remote-code"] and owned == ["--port", "9000", "--api-key", "k"]
    assert onboard.parse_serve("python -m vllm.entrypoints.openai.api_server serve --model x --no-x").flags \
        == [("x", False)]
    with pytest.raises(ValueError):
        onboard.parse_serve("vllm serve")
    with pytest.raises(ValueError, match="-tp"):                        # never taken as --trust-remote-code's value
        onboard.parse_serve("vllm serve m --trust-remote-code -tp 2")
    ins = onboard.split(onboard.parse_serve("insystem serve --model m --no-prefix-caching"), S.load(INSYSTEM))
    assert ins[0] == {"no-prefix-caching": True} and ins[2] == []


def test_onboarding_writes_a_task_and_target_the_search_reads(tmp_path, monkeypatch):
    import shutil
    shutil.copytree(ROOT / "lab/configs/spaces", tmp_path / "lab/configs/spaces")
    a = argparse.Namespace(
        name="acme", serve="vllm serve org/m --max-num-seqs 384 --trust-remote-code --port 1", gpu_usd_per_hour=2.5,
        space="vllm", image=None, log=None, objective="cost", regime=None, ttft_s=2.0, tpot_s=0.1, chat_kwargs=None,
        eval="ev --url {url}", eval_score="acc", eval_max_drop=0.5)
    task = Task.parse(tmp_path / onboard.onboard(a, tmp_path), tmp_path)
    assert task.base == {"max-num-seqs": 384} and task.fixed == ("--trust-remote-code",)
    assert task.deploy == ("--port", "1") and task.image == "vllm/vllm-openai:v0.32.0"
    assert task.goal.benchmark.score == "acc" and task.goal.target == tmp_path / "local/customers/acme/target.toml"
    from evals.targets import target_spec
    monkeypatch.setenv("LAB_ENGINE_REPO", str(tmp_path))
    t = target_spec.parse(task.goal.target)
    assert t.model == "org/m" and t.max_model_len == 32768 and t.reference_dir.name == "ref-org-m"
    launch = task.space.command(task.base, t.model, 8100, t.max_model_len, task.image, task.fixed)
    assert "--max-model-len 32768 --trust-remote-code --max-num-seqs 384" in launch and "--port 1 " not in launch
    a.chat_kwargs, a.name = '{"reasoning_effort": "low"}', "acme-low"          # other kwargs, another reference
    t2 = target_spec.parse(Task.parse(tmp_path / onboard.onboard(a, tmp_path), tmp_path).goal.target)
    assert t2.reference_dir.name.startswith("ref-org-m-") and t2.chat_kwargs == {"reasoning_effort": "low"}


HELP = """usage: vllm serve [model_tag] [options]

Frontend:
  --host HOST           Host name.
  --api-key API_KEY     Not searched.

SchedulerConfig:
  --max-num-seqs MAX_NUM_SEQS
                        Maximum number of sequences. (default: 256)
  --scheduling-policy {fcfs,priority}
                        The policy.
  --enable-chunked-prefill, --no-enable-chunked-prefill
                        Chunk prefills.

ModelConfig:
  --model MODEL         The model.
  --max-model-len MAX_MODEL_LEN
                        Reserved.
"""


def test_flags_of_the_engines_help_become_knobs_of_any_value(space):
    f = space.with_flags(HELP)
    assert "host" not in f.knobs and "api-key" not in f.knobs and "max-model-len" not in f.knobs
    p = f.knobs["scheduling-policy"]
    assert (p.group, p.kind, p.values) == ("scheduler", "arg", ()) and "{fcfs,priority}" in p.help
    assert f.knobs["max-num-seqs"].group == "memory" and f.knobs["max-num-seqs"].values == ()   # the TOML's group kept
    assert f.knobs["model"].kind == "model" and f.knobs["enable-chunked-prefill"].group == "prefill"
    assert f.normalize({"max-num-seqs": 3000, "scheduling-policy": "priority"}) == \
        {"max-num-seqs": 3000, "scheduling-policy": "priority"}
    with pytest.raises(S.ConfigError):
        f.normalize({"model": "anything"})                 # a model knob takes only the task's checkpoints
    assert "--scheduling-policy priority" in space.serve_command({"scheduling-policy": "priority"}, "m", None)  # export: no help
    d = propose.described(f)["knobs"]
    assert d["scheduling-policy"]["values"] == "any" and "The policy." in d["scheduling-policy"]["help"]
    assert d["model"]["values"] == [S.DEFAULT]


def test_branches_groups_and_task_values(space):
    a, b = {"max-num-seqs": 256}, {"max-num-seqs": 512, "speculative-config": SPEC}
    assert space.branch(a) == () and space.branch(b) == (("speculative-config", SPEC),)
    assert space.changed(a, b) == {"memory", "speculation"}
    s2 = space.with_values({"model": ["org/model-FP8"]})
    assert s2.normalize({"model": "org/model-FP8"}) == {"model": "org/model-FP8"}
    assert "org/model-FP8" in s2.command({"model": "org/model-FP8"}, "org/model", 1, None)
    with pytest.raises(S.ConfigError):
        space.with_values({"nope": [1]})


def test_task_and_goal(tmp_path):
    t = Task.parse(task_file(tmp_path, "cost", '[benchmark]\ncmd = "x"\nscore = "acc"\nmax_drop = 1\n'), ROOT)
    assert t.base == {"max-num-seqs": 256} and t.goal.benchmark.score == "acc" and t.goal.traffic is None
    assert Task.parse(task_file(tmp_path, extra='[traffic]\ndir = "local/customers/acme"\n'), ROOT).goal.traffic \
        == ROOT / "local/customers/acme"
    o = t.goal
    r = {"valid": True, "value": 2.0, "summary": {"output_tok_per_s": 1000.0}}
    assert o.value(r, 2) == pytest.approx(2.0 * 2 / 3.6e6 * 1e6)
    assert o.gain_pct(10.0, 8.0) == pytest.approx(20.0)        # cheaper is better
    assert o.value({"valid": False, "value": 2.0}, 1) is None
    g = Goal("realistic", "goodput")
    assert g.value(r, 2) == 1.0 and g.gain_pct(1.0, 1.5) == pytest.approx(50.0)
    c = Goal("saturated", "curve")
    slow, fast = sorted(saturated.TARGETS)
    curve = [{"tok_per_s_per_user": fast, "output_tok_per_s": 400, "meets_limits": True},
             {"tok_per_s_per_user": slow, "output_tok_per_s": 1600, "meets_limits": True}]
    assert c.value({"valid": True, "curve": curve}, 2) == pytest.approx(400.0) and c.better == "higher"   # geomean / GPUs
    assert c.value({"valid": True, "curve": curve[1:]}, 1) is None         # never 33 tok/s per user
    assert c.value({"valid": False, "curve": curve}, 1) is None
    with pytest.raises(ValueError):
        Goal.parse({"goal": {"regime": "realistic", "metric": "curve"}}, tmp_path / "t.toml", ROOT)
    with pytest.raises(ValueError):
        Task.parse(_regime(tmp_path, "nope"), ROOT)
    assert Task.parse(_regime(tmp_path, "single_stream"), ROOT).goal.better == "lower"     # a latency


def _regime(tmp_path, name):
    p = tmp_path / "other.toml"
    p.write_text(task_file(tmp_path).read_text().replace("shared_prefix_multi_turn", name))
    return p


# score

def _tree(*branches):
    t = Tree()
    t.add(Node(0, None, (), {}, None, True, 10.0, 0.0, 0.1))
    for key, ceiling in branches:
        t.branches[key] = Branch(key, dict(key), ceiling, "")
    return t


def test_score_follows_the_gain_a_branch_can_still_reach():
    t = _tree(((), 20.0), ((("speculative-config", SPEC),), 40.0))
    t.add(Node(1, 0, (), {"max-num-seqs": 512}, "memory", True, 10.8, 8.0, 0.1))
    spec = (("speculative-config", SPEC),)
    assert branch_score.pick(t, 0.0, 0.1)[0] == spec                     # untried, high ceiling: 40 vs 8 + 12
    t.add(Node(2, 0, spec, dict(spec), None, True, 11.5, 15.0, 0.1))
    t.branches[spec].ceiling_pct = 15.0
    assert branch_score.pick(t, 0.0, 0.1)[0] == ()                       # spec capped at 15: main can still reach 20


def test_misses_cost_confidence_and_dead_or_converged_branches_close():
    spec = (("speculative-config", SPEC),)
    t = _tree(((), 30.0), (spec, 30.0))
    t.add(Node(1, 0, spec, {}, None, False, None, None, 0.1))     # the seed failed a gate: closed
    assert branch_score.score(t, spec, 0.0, 0.1).room_pct == 0.0
    t.add(Node(2, 0, (), {"a": 1}, "memory", True, 11.0, 10.0, 0.1, expect_pct=25.0))   # missed by 15
    s = branch_score.score(t, (), 0.0, 0.1)
    assert s.confidence == 0.5 and s.room_pct == 20.0 and s.score == pytest.approx(20.0)
    assert branch_score.score(t, (), 100.0, 0.1).score == pytest.approx(10.0)   # an hour of trial costs 100 %
    t.branches[()].ceiling_pct = 10.0
    assert branch_score.pick(t, 0.0, 0.1) is None                        # at its ceiling


# proposals

def test_reply_and_proposal_checks(space):
    assert reply('sure: {"a": 1} done') == {"a": 1}
    with pytest.raises(ProposalError):
        reply("no json")
    t = _tree(((), 30.0))
    best = {"max-num-seqs": 256}
    t.nodes[0] = Node(0, None, (), best, None, True, 10.0, 0.0, 0.1)

    def proposer(r):
        return Proposer(lambda s, u: (json.dumps(r), 0.01), space, {})
    ok = proposer({"reflect": "", "set": {"max-num-seqs": 512, "block-size": 32}, "hypothesis": "h",
                   "expect_pct": 5, "ceiling_pct": 25, "reason": "less KV room than thought"})
    p = ok.next(t, (), best, {})
    assert p.group == "memory" and p.settings == {"block-size": 32, "max-num-seqs": 512} and p.ceiling == (25.0, "less KV room than thought")
    assert ok.usd == 0.01
    for bad in ({"set": {"max-num-seqs": 512, "enable-prefix-caching": False}, "expect_pct": 1},   # two groups
                {"set": {"speculative-config": SPEC}, "expect_pct": 1},                           # a branch group
                {"set": {"max-num-seqs": 256}, "expect_pct": 1},                                  # no change
                {"set": {"max-num-seqs": 512}}):                                                  # no expectation
        with pytest.raises(ProposalError):
            proposer(bad).next(t, (), best, {})
    t.add(Node(1, 0, (), {"max-num-seqs": 512}, "memory", True, 10.0, 0.0, 0.1, "a hypothesis"))
    asked = []
    t.add(Node(2, 0, (), {"block-size": 32}, "memory", False, None, None, 0.1, "another", None, "unrecognized arguments"))
    Proposer(lambda s, u: (asked.append(u) or "{}", 0.0), space, {})._ask("", history(t))
    assert "a hypothesis" not in asked[0] and '"value": 10.0' in asked[0]      # the history is numbers only
    assert "unrecognized arguments" in asked[0]                                # and why a config did not serve
    with pytest.raises(ProposalError):
        proposer({"set": {"max-num-seqs": 512}, "expect_pct": 1}).next(t, (), best, {})   # already measured
    with pytest.raises(ProposalError):
        proposer({"main": {"ceiling_pct": 1, "reason": ""}, "branches": [{"set": {"max-num-seqs": 64},
                  "ceiling_pct": 1, "reason": ""}]}).open(best, {})


# the evaluator's helpers

def test_metrics_and_benchmark(tmp_path):
    page = lambda n, g: (f"# TYPE vllm:prefix_cache_hits counter\nvllm:prefix_cache_hits_total{{a=\"1\"}} {n}\n"
                         f"vllm:prefix_cache_hits_total{{a=\"2\"}} {n}\n# TYPE vllm:num_requests_waiting gauge\n"
                         f"vllm:num_requests_waiting {g}\nvllm:x_bucket{{le=\"1\"}} 3\nother_metric 9\n")
    before, after = parse_metrics(page(1, 4), "vllm:"), parse_metrics(page(6, 2), "vllm:")
    assert engine_change(before, after) == {"vllm:num_requests_waiting": 2.0, "vllm:prefix_cache_hits_total": 10.0}
    b = Benchmark("echo noise; echo '{\"acc\": 71.5, \"url\": \"{url}\"}'", "acc", 1.0, 30)
    assert benchmark_score(b, "http://h", "m", tmp_path / "b.log") == 71.5
    with pytest.raises(RuntimeError):
        benchmark_score(Benchmark("exit 3", "acc", 1.0, 30), "u", "m", tmp_path / "b.log")



def test_the_evaluator_measures_only_what_passes_its_checks(tmp_path, monkeypatch):
    from evals.targets import target_spec
    from lab.engine_evaluator import Evaluator
    ev = Evaluator(Goal("realistic", "goodput"), target_spec.Target.__new__(target_spec.Target), "vllm")
    measured = []
    monkeypatch.setattr(ev, "check", lambda url, base, work: {"passed": url == "ok", "kl": {}, "benchmark": None})
    monkeypatch.setattr(ev, "measure", lambda url: measured.append(url) or (
        {"valid": True, "value": 6.0, "invalid_reasons": [], "summary": {}}, {"m": 1.0}))
    bad = ev.evaluate("bad", 1, None, tmp_path)
    assert bad.pop("check_s") >= 0 and measured == []                       # timed, and never measured
    assert bad == {"passed": False, "gates": ev.check("bad", None, tmp_path), "value": None}
    r = ev.evaluate("ok", 2, None, tmp_path)
    assert r["passed"] and r["value"] == 3.0 and r["regime"]["value"] == 6.0 and r["engine"] == {"m": 1.0}
    assert r["check_s"] >= 0 and r["measure_s"] >= 0


# the search

class FakeBench:
    """The server and the evaluator: serves configs instantly; `values`: settings (JSON) -> regime headline;
    `failing`: the checks fail; `unserved`: never serves."""

    ready_s = 12.5

    def __init__(self, values, failing=(), unserved=()):
        self.values, self.failing, self.unserved, self.served = values, failing, unserved, []

    @staticmethod
    def key(c):
        return json.dumps(c, sort_keys=True)

    @contextmanager
    def serve(self, config, work):
        if self.key(config) in self.unserved:
            raise ServeError("exited with 1")
        self.cur = config
        self.served.append(config)
        yield "http://127.0.0.1:8100"

    def evaluate(self, url, gpus, base_score, work):
        gates = {"passed": self.key(self.cur) not in self.failing, "benchmark": None,
                 "kl": {"verdict": "pass", "accuracy": {"math": {"n": 200, "cand_correct": 150 + len(self.cur)}}}}
        if not gates["passed"]:
            return {"passed": False, "gates": gates, "value": None}
        v = self.values[self.key(self.cur)]
        return {"passed": True, "gates": gates, "value": v / gpus, "engine": {"vllm:waiting": 1.0},
                "regime": {"value": v, "valid": True, "invalid_reasons": [], "summary": {}}}


def _search(tmp_path, space, replies, values, n="4", goal="", **bench):
    task = Task.parse(task_file(tmp_path, goal=goal), ROOT)
    asked = iter(replies)
    prop = Proposer(lambda s, u: (json.dumps(next(asked)), 0.0), task.space, {})
    stopped = []
    fb = FakeBench(values, **bench)
    recs = config_search.run(plan("configs-1", n, None), task, config_search.Parts(fb, fb, prop, lambda: stopped.append(1)),
                      DirRemote(tmp_path / "store"), tmp_path / "work", tmp_path / "ledger")
    return recs, stopped


def test_search_stops_once_the_goals_gain_is_reached(tmp_path, space):
    k = FakeBench.key
    base, spec = {"max-num-seqs": 256}, {"max-num-seqs": 256, "speculative-config": SPEC}
    replies = [{"main": {"ceiling_pct": 10, "reason": ""},
                "branches": [{"set": {"speculative-config": SPEC}, "ceiling_pct": 40, "reason": ""}]}]
    recs, stopped = _search(tmp_path, space, replies, {k(base): 10.0, k(spec): 12.0}, n="5", goal="stop_at_pct = 15\n")
    assert stopped == [1] and [r["config"]["turn"] for r in recs] == [0, 1]         # +20% on turn 1: no turn 2
    assert record.status(DirRemote(tmp_path / "store"), "configs-1")["stopped"] == "the goal's 15% gain was reached"
    assert Task.parse(task_file(tmp_path), ROOT).goal.stop_at_pct is None


def test_search_seeds_branches_tunes_and_records(tmp_path, space):
    k = FakeBench.key
    base, spec = {"max-num-seqs": 256}, {"max-num-seqs": 256, "speculative-config": SPEC}
    tp2 = {"max-num-seqs": 256, "tensor-parallel-size": 2}
    values = {k(base): 10.0, k(spec): 12.0, k({**spec, "max-num-seqs": 512}): 14.0, k(tp2): 30.0}
    replies = [{"main": {"ceiling_pct": 10, "reason": "little KV pressure"},
                "branches": [{"set": {"speculative-config": SPEC}, "ceiling_pct": 40, "reason": "decode bound"},
                             {"set": {"tensor-parallel-size": 2}, "ceiling_pct": 40, "reason": "KV room"}]},
               {"reflect": "", "set": {"max-num-seqs": 512}, "hypothesis": "more rows", "expect_pct": 10,
                "ceiling_pct": None, "reason": ""}]
    recs, stopped = _search(tmp_path, space, replies, values, n="3", unserved={k(tp2)})
    assert stopped == [1] and [r["config"]["turn"] for r in recs] == [0, 1, 2, 3]
    base_v = recs[0]["result"]["value"]
    assert {r["result"].get("ready_s") for r in recs if not r["result"].get("unserved")} == {12.5}
    assert recs[0]["result"]["gpu"] is None                         # no GPU on this machine
    assert base_v == 10.0
    t1, t2, t3 = (r["result"] for r in recs[1:])
    assert recs[1]["config"]["group"] is None and t1["settings"] == spec and t1["best"]       # the spec seed: +19%
    assert recs[2]["config"]["group"] == "memory" and t2["gain_pct"] == pytest.approx((14 / base_v - 1) * 100)
    assert t2["best"] and recs[2]["config"]["parent"] == 1
    assert t3.get("unserved") and not t3["passed"] and not t3["best"]                        # tp=2 did not serve
    report = config_search.report("configs-1", recs)
    assert "new best" in report and "did not serve" in report
    svg = graph.svg(recs)
    assert svg.startswith("<svg") and svg.count("<circle") == 3 and 'class="best"' in svg
    task = Task.parse(task_file(tmp_path), ROOT)
    cmd, text = export.report("configs-1", recs, task, "org/m", 8192)
    assert cmd == f"vllm serve org/m --max-model-len 8192 --max-num-seqs 512 --speculative-config '{SPEC}'"
    assert [r["config"]["turn"] for r in export.lineage(recs, 2)] == [0, 1, 2]
    assert "math 75.5% -> 76.0%" in text                    # the gate's answers correct, today's config and the best
    assert "+40.0%" in text and "turn 2, memory" in text and "3 configs tried" in text


def test_the_autotune_grid_is_measured_against_the_baseline_without_the_proposer(tmp_path):
    task, grid = config_search.autotune(Task.parse(task_file(tmp_path), ROOT))
    assert len(grid) == 8 and {"max-num-seqs": 128, "max-num-batched-tokens": 512} in grid
    k = FakeBench.key
    values = {k({"max-num-seqs": 256}): 10.0, **{k(c): 10.0 + c["max-num-batched-tokens"] / 1024 for c in grid}}
    prop = Proposer(lambda s, u: pytest.fail("the grid asks no model"), task.space, {})
    fb = FakeBench(values)
    recs = config_search.run(plan("configs-1", None, None), task, config_search.Parts(fb, fb, prop, lambda: None),
                      DirRemote(tmp_path / "store"), tmp_path / "work", tmp_path / "ledger", grid=grid)
    assert [r["config"]["turn"] for r in recs] == list(range(9))
    assert {r["config"]["group"] for r in recs[1:]} == {"auto_tune"} and recs[1]["config"]["parent"] == 0
    assert [r["result"]["settings"] for r in recs[1:]] == grid
    assert export.best(recs)["result"]["settings"]["max-num-batched-tokens"] == 4096        # +40%, the grid's best
    assert "--max-num-batched-tokens 512" in task.space.serve_command(grid[0], "m", None)
    assert export.by_run(reversed(recs))["configs-1"] == recs
    _, text = export.report("configs-1", recs[:1], task, "m", None, grid=recs)       # a search that found nothing
    assert "auto_tune grid (8 configs, measured the same way): best 14" in text and "is -28.6% against it" in text
    near = [*recs[:-1], {**recs[-1], "result": {**recs[-1]["result"], "value": 14.2, "best": False}}]
    _, text = export.report("configs-1", recs[:1], task, "m", None, grid=near)
    assert "best 14.2 " in text


def test_search_stops_when_proposals_keep_failing_and_when_converged(tmp_path, space):
    k = FakeBench.key
    values = {k({"max-num-seqs": 256}): 10.0}
    bad = {"set": {"max-num-seqs": 3}, "expect_pct": 1}
    recs, _ = _search(tmp_path, space, [{"main": {"ceiling_pct": 50, "reason": ""}, "branches": []}, bad, bad, bad],
                      values, n="9")
    assert [bool(r["result"].get("error")) for r in recs[1:]] == [True, True, True]
    (tmp_path / "b").mkdir()
    recs, _ = _search(tmp_path / "b", space, [{"main": {"ceiling_pct": 0, "reason": ""}, "branches": []}], values)
    assert len(recs) == 1                                   # at its ceiling from the start


def test_search_fails_when_the_served_config_fails_its_gates(tmp_path, space):
    k = FakeBench.key
    with pytest.raises(RuntimeError, match="fails the checks"):
        _search(tmp_path, space, [], {k({"max-num-seqs": 256}): 10.0}, failing={k({"max-num-seqs": 256})})
