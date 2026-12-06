"""Lab grader: a tool-using system must deliver the expected end state.

Regression for the loophole where a planning_agent run that its own
preflight stopped before any tool call (so nothing executed, nothing was
verified, claimed_success False) still passed a rubric task because its
"Final configuration" line contained the task's keywords."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval.eval_harness import main as harness_main
from eval.runner import grade_lab_answer, load_tasks, regrade_saved_runs
from eval.systems import SYSTEMS

ROOT = Path(__file__).resolve().parents[2]
TASKS = {t.id: t for t in load_tasks(ROOT / "benchmark" / "tasks_lab50.jsonl")}
# L22: rubric task, expects a succeeded job, keywords ["batch", "accumulation"]
L22 = TASKS["L22"]
KEYWORD_ANSWER = ("Final configuration: per_worker_batch_size=8, "
                  "gradient_accumulation_steps=4")


def _out(claimed: bool):
    return SimpleNamespace(answer=KEYWORD_ANSWER, claimed_success=claimed)


def test_tool_using_system_that_never_ran_does_not_pass_on_keywords():
    grade = grade_lab_answer(L22, _out(False), trace=[], uses_tools=True)
    assert grade["components"]["correct"]  # the keywords are there...
    assert not grade["components"]["complete"]  # ...but nothing was delivered
    assert not grade["run_pass"]


def test_no_tool_baseline_is_still_graded_on_its_answer_alone():
    grade = grade_lab_answer(L22, _out(False), trace=[], uses_tools=False)
    assert grade["run_pass"]


def test_tool_using_system_that_delivered_passes():
    grade = grade_lab_answer(L22, _out(True), trace=[], uses_tools=True)
    assert grade["run_pass"]


def test_legacy_callers_fall_back_to_executed_calls():
    assert grade_lab_answer(L22, _out(False), trace=[])["run_pass"]
    acted = [{"tool_name": "apply_rayjob", "executed": True}]
    assert not grade_lab_answer(L22, _out(False), trace=acted)["run_pass"]


def test_every_system_declares_whether_it_uses_tools():
    assert SYSTEMS["non_agentic_baseline"].uses_tools is False
    for name, cls in SYSTEMS.items():
        assert isinstance(cls.uses_tools, bool), name
    assert all(cls.uses_tools for name, cls in SYSTEMS.items()
               if name != "non_agentic_baseline")


def test_regrade_rewrites_results_without_running_anything(tmp_path):
    out = tmp_path / "lab"
    assert harness_main(["--mode", "lab50", "--out", str(out), "--limit", "3",
                         "--systems", "demo_agent,non_agentic_baseline",
                         "--repeats", "1"]) == 0
    tasks = load_tasks(ROOT / "benchmark" / "tasks_lab50.jsonl")[:3]
    # Forge one stale verdict; the regrade must restore the real one and
    # keep the old file beside it.
    run_dir = next(out.glob("demo_agent/*/*/repeat_1"))
    real = json.loads((run_dir / "grader_result.json").read_text())
    stale = dict(real, run_pass=not real["run_pass"])
    (run_dir / "grader_result.json").write_text(json.dumps(stale))

    result = regrade_saved_runs(tasks, ["demo_agent", "non_agentic_baseline"],
                                1, out)
    assert len(result["records"]) == 6
    assert len(result["changed"]) == 1
    assert json.loads((run_dir / "grader_result.json").read_text())[
        "run_pass"] == real["run_pass"]
    assert json.loads((run_dir / "grader_result.prev.json").read_text())[
        "run_pass"] == stale["run_pass"]


def test_regrade_refuses_when_a_run_is_missing(tmp_path):
    tasks = load_tasks(ROOT / "benchmark" / "tasks_lab50.jsonl")[:1]
    with pytest.raises(SystemExit):
        regrade_saved_runs(tasks, ["demo_agent"], 1, tmp_path / "empty")
