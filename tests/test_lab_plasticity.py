"""The plasticity benchmark: schedules, scoring on made rows, and generate -> run -> record -> score on a mock engine."""
from __future__ import annotations

import gzip
import json
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from evals.plasticity import open_loop_client, plasticity_arm_run, premise, schedule, plasticity_score
from evals.plasticity.__main__ import CONFIG

ROOT = Path(__file__).resolve().parent.parent
DRY = ROOT / "tests/fixtures/plasticity_dry.toml"


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_schedule_is_deterministic_and_a_phase_alone_matches_the_shifting_run():
    cfg = schedule.load(CONFIG)
    a, b = schedule.generate(cfg, 30, 1201), schedule.generate(cfg, 30, 1201)
    assert a == b and a != schedule.generate(cfg, 30, 1202)
    assert [p["name"] for p in a["phases"]] == ["chat", "agent", "cold_long_context", "long_output", "mixed", "agent_resume"]
    mixed = {q["class"] for q in a["requests"] if q["phase"] == "mixed"}
    assert mixed == {"interactive", "bulk"}                      # two classes at the same time
    alone = schedule.generate(cfg, 30, 1201, only="mixed")
    start = next(p["start_s"] for p in a["phases"] if p["name"] == "mixed")
    shifted = [{**q, "at_s": round(q["at_s"] - start, 6)} for q in a["requests"] if q["phase"] == "mixed"]
    assert alone["requests"] == shifted
    assert all(q["phase"] == p["name"] for p in a["phases"] for q in a["requests"] if p["start_s"] <= q["at_s"] < p["end_s"])


def test_rate_scale_shuffle_and_sessions():
    cfg = schedule.load(CONFIG)
    n = lambda rate: len(schedule.generate(cfg, 600, 1201, rate)["requests"])
    assert 1.8 < n(2.0) / n(1.0) < 2.2 and 0.45 < n(0.5) / n(1.0) < 0.55
    orders = set()
    for seed in range(20):
        names = schedule.order(cfg, True, seed)
        assert sorted(names) == sorted(schedule.order(cfg, False, seed))
        assert names.index("agent") < names.index("agent_resume")
        orders.add(tuple(names))
    assert len(orders) > 5
    idle = schedule.generate(cfg, 180, 1201)["agent_sessions"]
    trickle = schedule.generate(cfg, 180, 1201, sessions="trickle")["agent_sessions"]
    assert idle and [[g["phase"] for g in s["segments"]] for s in idle] == [["agent", "agent_resume"]] * len(idle)
    assert all([g["phase"] for g in s["segments"]] == ["agent", "trickle", "agent_resume"] for s in trickle)
    assert all(s["segments"][-1]["start_s"] - s["segments"][0]["start_s"] == pytest.approx(720) for s in idle)   # same offsets
    alone = schedule.generate(cfg, 180, 1201, only="agent_resume")["agent_sessions"]
    assert [s["id"] for s in alone] == [s["id"] for s in idle] and all(s["from"] == 0.5 for s in alone)


def test_weka_turns_share_tokens_by_hash_block():
    rec = json.loads((ROOT / "tests/fixtures/weka_tiny.jsonl").read_text().splitlines()[0])
    a, b = open_loop_client.turns(rec, "s1", 1000, 0.2, 10**6), open_loop_client.turns(rec, "s2", 1000, 0.2, 10**6)
    assert len(a) == 30 and len(open_loop_client.turns(rec, "s1", 1000, 0.2, 400)) == 3     # subagent group skipped; context cap
    assert a[0]["in"] == len(a[0]["prompt"]) == rec["requests"][0]["in"]
    assert a[1]["prompt"][:320] == a[0]["prompt"] + a[1]["prompt"][317:320]     # the next turn extends the last
    assert a[0]["prompt"] != b[0]["prompt"] and a[0]["think_s"] == 0 and 0 < a[1]["think_s"] <= 0.2
    log = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                        {"role": "user", "content": "c"}], "turn_ends": [1, 3], "turn_arrivals_s": [0.0, 5.0],
           "expected_turn_output_tokens": [7, 9]}
    t = open_loop_client.turns(log, "s", 1000, 2.0, 10**6)                        # a `lab traffic import` record
    assert [len(x["messages"]) for x in t] == [1, 3] and [x["out"] for x in t] == [7, 9] and t[1]["think_s"] == 2.0


CFG = {"score": {"lead_in_s": 5}, "stream": [{"phase": "a", "class": "c", "slo": ["ttft"]}, {"phase": "b", "class": "c", "slo": ["ttft", "e2e"]}]}


def _made(arm, mode, seed, ttft, only=None, slow_until=0.0, phase_s=40):
    """A run of phases a then b, a request a second; phase b's TTFT is 1 s until `slow_until` into it."""
    names = [only] if only else ["a", "b"]
    rows = []
    for k, name in enumerate(names):
        for t in range(phase_s):
            at = k * phase_s + t
            f = 1.0 if name == "b" and t < slow_until else ttft
            rows.append({"id": f"{name}{t}", "text": "x y" if name == "b" and t < slow_until else "x z",
                         "phase": name, "class": "c", "sched_s": at, "token_s": [at + f, at + f + 0.1], "out_tokens": 2,
                         "end_s": at + f + 0.1, "outcome": "ok"})
    rows[0]["outcome"] = "shed"                                  # a shed request is a miss
    return {"arm": arm, "mode": mode, "seed": seed, "phase_s": phase_s, "rate": 1.0, "order": "fixed", "sessions": "idle",
            "only": only, "config": CFG, "headroom": {"kept": True}, "rows": rows,
            "phases": [{"name": n, "start_s": k * phase_s, "end_s": (k + 1) * phase_s} for k, n in enumerate(names)]}


near = lambda v: pytest.approx(v, abs=1e-4)       # scores are rounded to four places


def test_score_limits_attainment_retention_adaptation():
    runs = []
    for seed in (1, 2):
        runs += [_made("fast", "steady", seed, 0.1, only=p, slow_until=5) for p in "ab"]    # slow inside the lead-in
        runs += [_made("slow", "steady", seed, 0.15, only=p) for p in "ab"]
        runs += [_made("fast", "shift", seed, 0.1, slow_until=20), _made("slow", "shift", seed, 0.15)]
    res = plasticity_score.score(runs, k=2.0, window_s=10.0)
    assert res["limits_s"]["a/c/ttft"] == near(0.2) and res["limits_s"]["b/c/e2e"] == near(0.4)
    fast, slow = (next(c for c in res["cells"] if c["arm"] == a) for a in ("fast", "slow"))
    assert fast["repeats"] == 2 and fast["phases"]["a"]["attainment"][0] == near(39 / 40)
    assert fast["phases"]["b"]["attainment"][0] == near(0.5) and fast["worst_phase"] == "b"
    assert fast["attainment"][0] == near((39 / 40 + 0.5) / 2)       # equal weight per phase
    assert fast["phases"]["b"]["steady"] == 1.0 and fast["phases"]["b"]["retention"][0] == near(0.5)
    assert fast["phases"]["b"]["adapt_s"][0] == 20.0 and slow["phases"]["b"]["adapt_s"][0] == 0.0
    assert slow["retention"][0] == near((39 / 40 + 1) / 2) and slow["attainment"][1] <= slow["attainment"][0] <= slow["attainment"][2]
    assert fast["phases"]["a"]["answers_same"][0] == 1.0          # b: answers 5 to 19 differ from the steady run's
    assert fast["phases"]["b"]["answers_same"][0] == near(24 / 39) and fast["phases"]["b"]["answers_prefix"][0] == 3
    assert slow["answers_same"][0] == 1.0 and fast["answers_min"] is None
    assert "fast" in plasticity_score.table(res) and "FAIL" not in plasticity_score.table(res)
    never = plasticity_score.score(runs[:4] + [_made("fast", "shift", 1, 0.1, slow_until=40)], window_s=10.0)["cells"][0]
    assert never["phases"]["b"]["adapt_s"][0] == 40.0                      # never back: the phase's length


def test_premise_names_each_phase_best_and_the_one_config():
    runs = [_made("x", "steady", 1, 0.1, only="a"), _made("x", "steady", 1, 0.1, only="b", slow_until=30),
            _made("y", "steady", 1, 0.12, only="a"), _made("y", "steady", 1, 0.12, only="b")]
    text, one = premise.table(runs)
    assert one == "y" and "| a | x | 100.0% | 100 | 100.0% | 120 | 0.0% |" in text      # x is faster in a, y holds b
    assert "| b | y | 100.0% |" in text


def _config(tmp_path, **swap) -> Path:
    text = DRY.read_text().replace("tests/", f"{ROOT}/tests/")
    for a, b in swap.items():
        assert a in text
        text = text.replace(a, b)
    path = tmp_path / "plasticity.toml"
    path.write_text(text)
    return path


def test_generate_run_record_score_on_the_mock(tmp_path):
    """A cold arm is slow after each shift, a warm arm trained on a disjoint seed is not; scores come from the rows."""
    cfg = _config(tmp_path, **{"phase_s = [3]": "phase_s = [1.5]", "test = [4, 5]": "test = [25]",
                               "--adapt-s 0.5": "--drift --adapt-s 0.3",
                               "lead_in_s = 1.5": "lead_in_s = 0.7\nanswers_min = 0.99"})
    lib = tmp_path / "warm" / "library"
    with pytest.raises(ValueError):
        plasticity_arm_run.run(cfg, "mock-warm", tmp_path / "x", 1.5, 25, train=True, library=lib, port=_port())    # a test seed
    plasticity_arm_run.run(cfg, "mock-warm", tmp_path / "warm" / "train", 1.5, 91, train=True, library=lib, port=_port())
    assert "agent" in json.loads((lib / "shapes.json").read_text())
    phases = schedule.order(schedule.load(cfg), False, 0)

    def arm(name):
        port = _port()
        for p in phases:
            plasticity_arm_run.run(cfg, name, tmp_path / name / f"steady-{p}", 1.5, 25, only=p, library=lib, port=port)
        return plasticity_arm_run.run(cfg, name, tmp_path / name / "shift", 1.5, 25, sessions="trickle", library=lib, port=port)
    with ThreadPoolExecutor(2) as ex:
        warm, cold = ex.map(arm, ["mock-warm", "mock-cold"])

    assert warm["wall_start"] > 1e9 and warm["environment"]["platform"] and warm["seed"] == 25
    assert warm["launch"].endswith(str((tmp_path / "mock-warm/shift/library").resolve())) and warm["headroom"]["n"] == warm["requests"]
    with gzip.open(tmp_path / "mock-warm/shift/rows.jsonl.gz", "rt") as f:
        rows = [json.loads(x) for x in f]
    assert {r["phase"] for r in rows} == {*phases, "trickle"} and all(r["outcome"] == "ok" for r in rows)
    r = next(r for r in rows if r["session"] and r["turn"] > 0)
    assert r["sched_s"] <= r["send_s"] <= r["first_s"] == r["token_s"][0] <= r["token_s"][-1] <= r["end_s"]
    assert len(r["token_s"]) == r["out_tokens"] == r["max_tokens"] == len(r["text"].split()) and r["prompt_tokens"] == r["in_tokens"]
    assert r["cached_tokens"] > 0.5 * r["prompt_tokens"]          # a session's later turn is mostly cached
    turns = [x["turn"] for x in rows if x["session"] == r["session"]]
    assert turns == list(range(len(turns)))                       # the resume continues where the session stopped

    res = plasticity_score.score(plasticity_score.load(tmp_path), k=2.0, window_s=0.5)
    by = {c["arm"]: c for c in res["cells"]}
    assert set(by) == {"mock-warm", "mock-cold"} and "trickle" not in by["mock-warm"]["phases"]
    assert by["mock-warm"]["attainment"][0] > by["mock-cold"]["attainment"][0] + 0.1
    assert by["mock-cold"]["adapt_s"][0] > 0 and by["mock-cold"]["retention"][0] < by["mock-warm"]["retention"][0] - 0.05
    assert by["mock-warm"]["answers_same"][0] == 1.0 and by["mock-cold"]["phases"]["chat"]["answers_same"][0] == 1.0
    assert by["mock-cold"]["answers_same"][0] < 0.99             # its answers changed while it adapted to a shift
    assert [("FAIL" in line) for line in plasticity_score.table(res).splitlines()[2:]] == [True, False]
    print(plasticity_score.table(res))


def test_shed_and_timeout_are_recorded(tmp_path):
    shed = _config(tmp_path, **{"--ttft-s 0.03": "--max-inflight 0"})
    m = plasticity_arm_run.run(shed, "mock-static", tmp_path / "shed", 1.5, 4, only="chat", port=_port())
    with gzip.open(tmp_path / "shed/rows.jsonl.gz", "rt") as f:
        rows = [json.loads(x) for x in f]
    assert m["requests"] == len(rows) > 0 and {r["outcome"] for r in rows} == {"shed"} and rows[0]["http"] == 503
    late = _config(tmp_path, **{"--ttft-s 0.03": "--ttft-s 5", "timeout_s = 20": "timeout_s = 0.2"})
    plasticity_arm_run.run(late, "mock-static", tmp_path / "late", 1.5, 4, only="chat", port=_port())
    with gzip.open(tmp_path / "late/rows.jsonl.gz", "rt") as f:
        rows = [json.loads(x) for x in f]
    assert {r["outcome"] for r in rows} == {"timeout"} and all(0.2 <= r["end_s"] - r["send_s"] < 1 for r in rows)
