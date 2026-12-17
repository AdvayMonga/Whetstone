"""The engine judge (lab/kernels/agents/engine) with a fake engine and the insystem target's commands: pack/unpack, build once, check then time, a failed build or check."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lab.kernels.agents.engine import board, finish  # noqa: E402
from lab.kernels.agents.engine.judge import Judge, Settings  # noqa: E402
from lab.kernels.agents.engine.program import pack, unpack  # noqa: E402
from lab.kernels.evaluate import CHECK, COUNTERS, PRECHECK, TIMED, Evaluator  # noqa: E402
from evals.targets import target  # noqa: E402

ENGINE = target.parse(Path(__file__).resolve().parents[1] / "evals/targets/insystem.toml").raw["agents"]
SUFFIXES = ENGINE["suffixes"]


def _repo(root: Path) -> Path:
    repo = root / "repo"
    (repo / "models/gpt_oss/kernels").mkdir(parents=True)
    (repo / "models/gpt_oss/forward.rs").write_text("fn forward() {}\n")
    (repo / "models/gpt_oss/kernels/moe.cu").write_text("void k() {}\n")
    return repo


def _judge(root: Path, calls: list, fail: str = "", scored: str = "decode", prefill: dict | None = None) -> Judge:
    def run(argv, cwd, env):
        argv = [str(a) for a in argv]
        calls.append(argv)
        if argv[0] == "cargo":
            (cwd / "target/release").mkdir(parents=True, exist_ok=True)
            (cwd / "target/release/insystem").write_text("bin")
            return (1, "error[E0308]") if "BROKEN" in (cwd / "models/gpt_oss/forward.rs").read_text() else (0, "")
        if argv[0] == "ncu":
            head = '"ID","Kernel Name","gpu__time_duration.sum"'
            return 0, "\n".join([head, '"0","moe_down","5"', '"1","moe_gate_up","9"', '"2","moe_gate_up","8"'])
        if argv[1:2] == ["check"]:
            return (1, "logprob diff") if fail == "check" else (0, '{"pass":true}')
        if argv[1:2] == ["bench"]:
            n = int(argv[argv.index("--concurrency") + 1])
            return 0, json.dumps({"ab": {"speedup": 1.1 * n / 4, "ci95": [1.05 * n / 4, 1.15 * n / 4], "steps": 90,
                                         "buckets": {}, "prefill": prefill or {"steps": 0}}})
        return 0, ""
    repo = _repo(root)
    return Judge(Settings(repo, root / "work", root / "w", root / "ref.json", root / "req.jsonl", ENGINE, target=scored,
                          loads=(4, 16)), run)


def test_pack_round_trips():
    with tempfile.TemporaryDirectory() as d:
        model = _repo(Path(d)) / "models/gpt_oss"
        code = pack(model, SUFFIXES)
        (model / "kernels/moe.cu").write_text("changed")
        (model / "kernels/extra.cu").write_text("x")
        unpack(code, model, SUFFIXES)
        assert pack(model, SUFFIXES) == code and not (model / "kernels/extra.cu").exists()
        try:
            unpack("//=== ../x.rs\nfn x() {}\n", model, SUFFIXES)
            raise AssertionError("a path outside the model was written")
        except ValueError:
            pass


def test_stages():
    with tempfile.TemporaryDirectory() as d:
        calls = []
        j = _judge(Path(d), calls)
        code = pack(j.s.repo / "models/gpt_oss", SUFFIXES)
        assert j.stage(code, PRECHECK)["metrics"] == {"correct": 1.0}
        r = j.stage(code, TIMED)
        m = r["metrics"]
        assert abs(m["combined_score"] - 2.2) < 1e-9 and m["ci95_low"] == 1.05 and m["ci95_high"] == 4.6
        assert m["speedup_at_4"] == 1.1 and m["speedup_at_16"] == 4.4 and m["steps"] == 180
        assert sum(c[0] == "cargo" for c in calls) == 1
        assert sum(c[1:2] == ["check"] for c in calls) == 1
        assert j.stage(code, CHECK)["metrics"] == {"correct": 1.0}
        assert sum(c[1:2] == ["check"] for c in calls) == 8
        top = json.loads(j.stage(code, COUNTERS)["artifacts"]["ncu"])["kernels"]
        assert [(k["name"], k["launches"], k["total_ns"]) for k in top] == [("moe_gate_up", 2, 17.0), ("moe_down", 1, 5.0)]
        bad = j.stage(code.replace("fn forward() {}", "BROKEN"), PRECHECK)
        assert bad["metrics"]["correct"] == 0.0 and "E0308" in bad["artifacts"]["precheck"]


def test_a_prefill_target_is_scored_on_the_steps_that_prefill():
    from lab.kernels.agents.engine.judge import wins
    with tempfile.TemporaryDirectory() as d:
        pre = {"speedup": 2.0, "ci95": [1.8, 2.2], "steps": 12, "tokens": 5000}
        j = _judge(Path(d), [], scored="prefill", prefill=pre)
        code = pack(j.s.repo / "models/gpt_oss", SUFFIXES)
        m = j.stage(code, TIMED)["metrics"]
        assert (m["combined_score"], m["ci95_low"], m["steps"], m["speedup_at_16"]) == (2.0, 1.8, 24, 2.0)
        assert m["decode_speedup_at_4"] == 1.1 and m["decode_slower"] == 0.0 and wins(m)
        assert not wins({**m, "decode_slower": 1.0}) and not wins({**m, "score_low": 0.99}) and not wins({**m, "slower": 1.0})
        q = j.quick(code, 4)["metrics"]
        assert (q["speedup"], q["decode_speedup"]) == (2.0, 1.1)
        m = _judge(Path(d) / "x", [], prefill=pre).stage(code, TIMED)["metrics"]
        assert m["speedup_at_4"] == 1.1 and m["prefill_speedup_at_4"] == 2.0 and m["prefill_slower"] == 0.0
        none = _judge(Path(d) / "y", [], scored="prefill").stage(code, TIMED)
        assert none["metrics"] == {"correct": 0.0} and "no prefill step" in none["artifacts"]["error"]


def test_evaluator_refuses_a_failed_check():
    with tempfile.TemporaryDirectory() as d:
        j = _judge(Path(d), [], fail="check")
        code = pack(j.s.repo / "models/gpt_oss", SUFFIXES)
        r = Evaluator(j.stage).evaluate([code])[0]
        assert not r.examined and r.fate == "failed correctness"


def test_board_keeps_judged_programs_and_posts():
    with tempfile.TemporaryDirectory() as d:
        j = _judge(Path(d), [])
        board.save(j.s)
        assert board.load(j.s.work) == j.s
        code = pack(j.s.repo / "models/gpt_oss", SUFFIXES)
        row = board.judged(j, code, "a1", "the start")
        board.add(j.s.work, {"agent": "a2", "text": "hello"})
        got = board.rows(j.s.work)
        assert abs(got[0]["metrics"]["combined_score"] - 2.2) < 1e-9 and got[1]["text"] == "hello"
        assert (j.s.work / "programs" / row["program"]).read_text() == code
        assert row["best"] and board.best(j.s.work)["program"] == row["program"]
        again = board.judged(j, code + "//=== kernels/new.cu\nvoid n() {}\n", "a2", "no faster")
        assert "best" not in again and board.best(j.s.work)["program"] == row["program"]


def test_a_new_best_is_timed_against_the_best():
    with tempfile.TemporaryDirectory() as d:
        calls = []
        j = _judge(Path(d), calls)
        board.save(j.s)
        code = pack(j.s.repo / "models/gpt_oss", SUFFIXES)
        first = board.judged(j, code, "a1", "the start")
        best = json.loads((j.s.work / board.BEST).read_text())
        best["metrics"]["combined_score"] = 2.0
        (j.s.work / board.BEST).write_text(json.dumps(best))
        new = code + "//=== kernels/new.cu\nvoid n() {}\n"
        row = board.judged(j, new, "a2", "faster")
        assert row["best"] and row["over_best"]["score_low"] > 1 and board.best(j.s.work)["program"] != first["program"]
        base = [c[c.index("--base-kernels") + 1] for c in calls if "--base-kernels" in c][-1]
        assert base == str(j.build(code) / "kernels") and (j.build(new, code) / "base/forward.rs").exists()


def test_finish_names_the_winner():
    with tempfile.TemporaryDirectory() as d:
        j = _judge(Path(d), [])
        code = pack(j.s.repo / "models/gpt_oss", SUFFIXES)
        ok = {"correct": 1.0, "combined_score": 1.1, "score_low": 1.05, "ci95_low": 1.05, "ci95_high": 1.15}
        programs = [{"code": code, "metrics": ok}, {"code": code + "x", "metrics": {"correct": 0.0}}]
        (Path(d) / "a").mkdir()
        r = finish.finish(j, Path(d) / "a", programs, 12.345)
        assert r["winner"] == ok and r["judged"] == 2 and r["correct"] == 1 and r["faster_beyond_noise"] == 1
        assert (Path(d) / "a/best_program.txt").read_text() == code and r["usd"] == 12.35
        assert finish.finish(j, Path(d) / "a", programs, 1.0, lambda c, row: "flagged")["winner"] is None


def test_agents_share_one_budget_and_go_on_after_a_stop():
    import asyncio
    from types import SimpleNamespace as Msg

    from lab.kernels.agents.engine import agents
    with tempfile.TemporaryDirectory() as d:
        j, logs, asked = _judge(Path(d), []), Path(d) / "logs", []
        logs.mkdir()
        lib = Path(d) / "lib"
        (lib / "moe_ref").mkdir(parents=True)

        def ask(stop_at=None):
            total = [0.0]

            async def messages(prompt, options):
                asked.append((prompt.split(".")[0], options["resume"], options["max_budget_usd"]))
                yield Msg(data={"session_id": "s1"})
                if len(asked) == stop_at:
                    raise RuntimeError("the machine stopped")
                total[0] += 4.0                              # the session's cost so far
                yield Msg(session_id="s1", total_cost_usd=total[0])
            return messages
        pool = agents.Pool(9.0)
        got = asyncio.run(agents.agent("a1", j.s, logs, "facts", pool, lib, ask()))
        assert [x[2] for x in asked] == [9.0, 5.0, 1.0] and asked[0][1] is None and asked[1][:2] == ("Your turn ended", "s1")
        assert got["usd"] == 12.0 and got["uncounted"] == 0 and pool.left == -3.0
        assert "reference/` holds public implementations: moe_ref" in agents.ASK.format(model="m", budget=1, library="\n`reference/` holds public implementations: moe_ref.")
        ws = j.s.work / "agents/a1"
        assert (ws / "reference/moe_ref").is_dir() and all((ws / c).exists() for c in ("judge", "check", "time", "board"))
        asked.clear()
        try:
            asyncio.run(agents.agent("a2", j.s, logs, "facts", agents.Pool(9.0), None, ask(stop_at=1)))
        except RuntimeError:
            pass
        assert json.loads((logs / "a2.json").read_text())["open"]
        again = asyncio.run(agents.agent("a2", j.s, logs, "facts", agents.Pool(4.0), None, ask()))
        assert again["uncounted"] == 1 and asked[1][:2] == ("This machine stopped and started again", "s1")


def test_a_try_goes_on_the_board_and_news_is_what_others_added():
    with tempfile.TemporaryDirectory() as d:
        j = _judge(Path(d), [])
        board.save(j.s)
        code = pack(j.s.repo / "models/gpt_oss", SUFFIXES)
        assert board.tried(j, code, "a1", "builds", None)["quick"] == {"correct": 1.0}
        row = board.tried(j, code, "a1", "at 16", 16)
        assert row["quick"]["load"] == 16 and row["quick"]["speedup"] == 4.4
        board.add(j.s.work, {"agent": "a2", "text": "hello"})
        assert [r.get("note") for r in board.news(j.s.work, "a2")] == ["builds", "at 16"]
        assert board.news(j.s.work, "a2") == [] and [r["text"] for r in board.news(j.s.work, "a1")] == ["hello"]
        assert all("metrics" not in r for r in board.rows(j.s.work))


if __name__ == "__main__":
    test_a_prefill_target_is_scored_on_the_steps_that_prefill()
    test_agents_share_one_budget_and_go_on_after_a_stop()
    test_a_try_goes_on_the_board_and_news_is_what_others_added()
    test_finish_names_the_winner()
    test_board_keeps_judged_programs_and_posts()
    test_pack_round_trips()
    test_stages()
    test_evaluator_refuses_a_failed_check()
    print("ok")
