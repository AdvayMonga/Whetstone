"""calibrate, measure and gaps with a fake worker: the baseline evaluated once and profiled, a failed check
skipping the profile, the layers ranked by recoverable time."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from lab.goal import Goal
from lab.loop.run_calibration import calibrate
from lab.loop.gaps import gaps
from lab.loop.candidate_measure import measure
from lab.loop.types import Candidate, Measurement

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab_fixtures import make_repo  # noqa: E402
from loop_fakes import FakeWorker, make_peaks, make_target  # noqa: E402

TASK, GOAL = "lab/tasks/t.toml", Goal("saturated", "goodput")


def _calibrated(tmp_path, wk, **kw):
    t = make_target(tmp_path, make_repo(tmp_path), **kw)
    return t, calibrate(t, TASK, GOAL, wk, tmp_path / "work", tmp_path / "ledger", make_peaks(tmp_path))


def test_calibrate_evaluates_the_baseline_once_and_profiles_it(tmp_path):
    wk = FakeWorker()
    t, cal = _calibrated(tmp_path, wk)
    assert [j for j, _, _ in wk.calls] == ["evaluate", "profile"]
    assert wk.calls[0][2] == {"task": TASK, "base_score": None, "jailed": True, "workbench": None}
    assert cal.baseline.value == 100.0 and cal.baseline.correct and cal.goal == GOAL
    assert cal.baseline.profile["layers"]["kernels"]["share"] == pytest.approx(0.4)
    assert cal.peaks.source == "measured" and len(cal.commit) == 40
    assert (tmp_path / "ledger" / cal.baseline.profile["bundle"] / "meta.json").exists()


def test_calibrate_builds_a_missing_reference_first(tmp_path):
    wk = FakeWorker()
    t, _ = _calibrated(tmp_path, wk, reference=False)
    assert wk.calls[0][0] == "reference" and (t.reference_dir / "meta.json").exists()


def test_calibrate_refuses_without_peaks_a_passing_check_or_a_valid_load(tmp_path):
    t = make_target(tmp_path, make_repo(tmp_path))
    with pytest.raises(RuntimeError, match="no peaks"):
        calibrate(t, TASK, GOAL, FakeWorker(), tmp_path / "w1", tmp_path / "ledger", tmp_path / "none")
    with pytest.raises(RuntimeError, match="fails the checks"):
        calibrate(t, TASK, GOAL, FakeWorker(failing=("base",)), tmp_path / "w2", tmp_path / "ledger",
                  make_peaks(tmp_path))

    class Invalid(FakeWorker):
        def evaluate(self, inputs, args, out):
            return {**super().evaluate(inputs, args, out), "value": None,
                    "regime": {"valid": False, "invalid_reasons": ["no level met the limits"]}}
    with pytest.raises(RuntimeError, match="no level met the limits"):
        calibrate(t, TASK, GOAL, Invalid(), tmp_path / "w3", tmp_path / "ledger", tmp_path / "peaks")


def test_measure_evaluates_a_passing_candidate_and_profiles_it(tmp_path):
    wk = FakeWorker({"fast": 150.0})
    t, cal = _calibrated(tmp_path, wk)
    wk.calls.clear()
    (tmp_path / "fast").mkdir()
    m = measure(Candidate(tmp_path / "fast"), cal, t, wk, tmp_path / "turn", tmp_path / "ledger")
    assert [j for j, _, _ in wk.calls] == ["evaluate", "profile"] and wk.calls[0][2]["task"] == TASK
    assert m.correct and m.value == 150.0 and m.profile["layers"]


def test_measure_stops_at_a_failed_check(tmp_path):
    wk = FakeWorker(failing=("wrong",))
    t, cal = _calibrated(tmp_path, wk)
    wk.calls.clear()
    (tmp_path / "wrong").mkdir()
    m = measure(Candidate(tmp_path / "wrong"), cal, t, wk, tmp_path / "turn", tmp_path / "ledger")
    assert [j for j, _, _ in wk.calls] == ["evaluate"]
    assert not m.correct and m.gates["kl"]["reasons"] == ["kl too high"] and m.value is None


def test_a_failed_profile_leaves_the_measurement_standing(tmp_path):
    class NoProfile(FakeWorker):
        def profile(self, inputs, args, out):
            raise RuntimeError("nsys missing")
    wk = NoProfile()
    _, cal = _calibrated(tmp_path, wk)
    assert cal.baseline.value and "nsys missing" in cal.baseline.profile["error"] and gaps(cal.baseline) == ()


def test_gaps_rank_the_layers_by_recoverable_time():
    layers = {"kernels": {"share": 0.5, "pct_of_ceiling": 90.0}, "model_execution": {"share": 0.3, "pct_of_ceiling": 50.0},
              "runtime": {"share": 0.1, "pct_of_ceiling": None}, "serving": {"share": None}}
    got = gaps(Measurement(True, {}, profile={"layers": layers}))
    assert [(g.layer, round(g.pct_of_time), g.pct_of_roofline, round(g.recoverable_pct)) for g in got] == [
        ("model_execution", 30, 50.0, 15), ("runtime", 10, None, 10), ("kernels", 50, 90.0, 5)]
