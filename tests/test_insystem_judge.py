"""The insystem judge with a fake engine: pack/unpack, build once, check then time, a failed build or check."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lab.kernels.insystem import board, finish  # noqa: E402
from lab.kernels.insystem.judge import Judge, Settings  # noqa: E402
from lab.kernels.insystem.program import pack, unpack  # noqa: E402
from lab.kernels.search.evaluate import CHECK, COUNTERS, PRECHECK, TIMED, Evaluator  # noqa: E402


def _repo(root: Path) -> Path:
    repo = root / "repo"
    (repo / "models/gpt_oss/kernels").mkdir(parents=True)
    (repo / "models/gpt_oss/forward.rs").write_text("fn forward() {}\n")
    (repo / "models/gpt_oss/kernels/moe.cu").write_text("void k() {}\n")
    return repo


def _judge(root: Path, calls: list, fail: str = "") -> Judge:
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
                                         "buckets": {}}})
        return 0, ""
    repo = _repo(root)
    return Judge(Settings(repo, root / "work", root / "w", root / "ref.json", root / "req.jsonl"), run)


def test_pack_round_trips():
    with tempfile.TemporaryDirectory() as d:
        model = _repo(Path(d)) / "models/gpt_oss"
        code = pack(model)
        (model / "kernels/moe.cu").write_text("changed")
        (model / "kernels/extra.cu").write_text("x")
        unpack(code, model)
        assert pack(model) == code and not (model / "kernels/extra.cu").exists()
        try:
            unpack("//=== ../x.rs\nfn x() {}\n", model)
            raise AssertionError("a path outside the model was written")
        except ValueError:
            pass


def test_stages():
    with tempfile.TemporaryDirectory() as d:
        calls = []
        j = _judge(Path(d), calls)
        code = pack(j.s.repo / "models/gpt_oss")
        assert j.stage(code, PRECHECK)["metrics"] == {"correct": 1.0}
        r = j.stage(code, TIMED)
        m = r["metrics"]
        assert abs(m["combined_score"] - 2.2) < 1e-9 and m["ci95_low"] == 1.05 and m["ci95_high"] == 4.6
        assert m["speedup_at_4"] == 1.1 and m["speedup_at_16"] == 4.4 and m["steps"] == 180
        assert sum(c[0] == "cargo" for c in calls) == 1
        assert sum(c[1:2] == ["check"] for c in calls) == 1
        assert j.stage(code, CHECK)["metrics"] == {"correct": 1.0}
        assert sum(c[1:2] == ["check"] for c in calls) == 7
        top = json.loads(j.stage(code, COUNTERS)["artifacts"]["ncu"])["kernels"]
        assert [(k["name"], k["launches"], k["total_ns"]) for k in top] == [("moe_gate_up", 2, 17.0), ("moe_down", 1, 5.0)]
        bad = j.stage(code.replace("fn forward() {}", "BROKEN"), PRECHECK)
        assert bad["metrics"]["correct"] == 0.0 and "E0308" in bad["artifacts"]["precheck"]


def test_evaluator_refuses_a_failed_check():
    with tempfile.TemporaryDirectory() as d:
        j = _judge(Path(d), [], fail="check")
        code = pack(j.s.repo / "models/gpt_oss")
        r = Evaluator(j.stage).evaluate([code])[0]
        assert not r.examined and r.fate == "failed correctness"


def test_board_keeps_judged_programs_and_posts():
    with tempfile.TemporaryDirectory() as d:
        j = _judge(Path(d), [])
        board.save(j.s)
        assert board.load(j.s.work) == j.s
        code = pack(j.s.repo / "models/gpt_oss")
        row = board.judged(j, code, "a1", "the start")
        board.add(j.s.work, {"agent": "a2", "text": "hello"})
        got = board.rows(j.s.work)
        assert abs(got[0]["metrics"]["combined_score"] - 2.2) < 1e-9 and got[1]["text"] == "hello"
        assert (j.s.work / "programs" / row["program"]).read_text() == code
        assert row["best"] and board.best(j.s.work)["program"] == row["program"]
        again = board.judged(j, code + "//=== kernels/new.cu\nvoid n() {}\n", "a2", "no faster")
        assert "best" not in again and board.best(j.s.work)["program"] == row["program"]


def test_finish_names_the_winner_and_tables_two_runs():
    with tempfile.TemporaryDirectory() as d:
        j = _judge(Path(d), [])
        code = pack(j.s.repo / "models/gpt_oss")
        ok = {"correct": 1.0, "combined_score": 1.1, "ci95_low": 1.05, "ci95_high": 1.15}
        programs = [{"code": code, "metrics": ok}, {"code": code + "x", "metrics": {"correct": 0.0}}]
        (Path(d) / "a").mkdir()
        r = finish.finish(j, Path(d) / "a", "search", programs, 12.345)
        assert r["winner"] == ok and r["judged"] == 2 and r["correct"] == 1 and r["faster_beyond_noise"] == 1
        assert finish.finish(j, Path(d) / "a", "agents", programs, 1.0, lambda c, row: "flagged")["winner"] is None
        head = finish.versus(j, code, code)
        text = finish.table(r, {**r, "arm": "agents", "winner": None}, head)
        assert "| Winner's speedup over the start | 1.1000 | none |" in text and "2.2000 (1.0500 to 4.6000)" in text


def test_an_agent_goes_on_with_its_session_and_ends_once():
    import asyncio
    from types import SimpleNamespace as Msg

    from lab.kernels.insystem import agents
    with tempfile.TemporaryDirectory() as d:
        j, logs, asked = _judge(Path(d), []), Path(d) / "logs", []
        logs.mkdir()

        def ask(end):
            async def messages(prompt, options):
                asked.append((prompt.split(".")[0], options["resume"]))
                yield Msg(data={"session_id": "s1"})
                if end:
                    yield Msg(session_id="s1", total_cost_usd=3.5)
                else:
                    raise RuntimeError("the machine stopped")
            return messages
        try:
            asyncio.run(agents.agent("a1", j.s, logs, "facts", 5.0, ask(False)))
        except RuntimeError:
            pass
        assert json.loads((logs / "a1.json").read_text()) == {"uncounted": 0, "session": "s1"}
        got = asyncio.run(agents.agent("a1", j.s, logs, "facts", 5.0, ask(True)))
        assert got == {"uncounted": 1, "session": "s1", "usd": 3.5} and asked[1] == ("This machine stopped and started again", "s1")
        assert asyncio.run(agents.agent("a1", j.s, logs, "facts", 5.0, ask(True))) == got and len(asked) == 2
        assert (j.s.work / "agents/a1/judge").exists()


if __name__ == "__main__":
    test_an_agent_goes_on_with_its_session_and_ends_once()
    test_finish_names_the_winner_and_tables_two_runs()
    test_board_keeps_judged_programs_and_posts()
    test_pack_round_trips()
    test_stages()
    test_evaluator_refuses_a_failed_check()
    print("ok")
