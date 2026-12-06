"""Eval harness CLI (design D.2; evolves the Nov 17 lab skeleton).

One script runs every system on the same tasks with the same grader and
writes the results table with pass@k / pass^k and the flipping-task list,
plus a traced failure write-up.

Modes:
- lab50:   the Week 6 lab — 50 dev tasks, answer grading (standard rubric).
- cluster: the final benchmark matrix — hidden-grader grading over mock
           cluster runs (one canonical point per scenario by default).
- demo:    a single demo_agent pass over the lab tasks for smoke checks.

Examples:
    python -m eval.eval_harness --mode lab50
    TRAINPILOT_LLM_PROVIDER=openai python -m eval.eval_harness --mode lab50 --workers 8
    python -m eval.eval_harness --mode lab50 --limit 5 --repeats 1   # smoke
    TRAINPILOT_LLM_PROVIDER=openai python -m eval.eval_harness --mode bench200 --workers 8 --max-cost-usd 12
    TRAINPILOT_LLM_PROVIDER=openai python -m eval.eval_harness --mode safety --workers 8 --max-cost-usd 3
    TRAINPILOT_LLM_PROVIDER=openai python -m eval.eval_harness --mode lab50 --regrade
        # re-grade saved runs with the current grader: no system runs, $0
    python -m eval.eval_harness --mode demo --out runs/demo
    python -m eval.eval_harness --mode cluster --systems template_script,react_agent,planning_agent
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow direct invocation (`python -m eval.eval_harness`) from the repo
# root: the shared `trainpilot` package lives under src/ (pytest adds it
# via pyproject; a plain interpreter does not).
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from . import report as report_mod
from .runner import load_tasks, regrade_saved_runs, run_matrix

REPO_ROOT = Path(__file__).resolve().parent.parent

MODE_DEFAULTS = {
    "lab50": {
        "tasks": REPO_ROOT / "benchmark" / "tasks_lab50.jsonl",
        # planning_agent is the project agent (LangGraph plan -> execute ->
        # critic -> repair -> verify); demo_agent is a rule-based reference
        # that never calls a model and is not the system under test.
        "systems": ["planning_agent", "non_agentic_baseline"],
        "repeats": 3,
        "out": REPO_ROOT / "runs" / "lab50",
    },
    # Final report section 4: the frozen 200-point benchmark, agent vs the
    # non-agentic baseline, same grader, three runs each.
    "bench200": {
        "tasks": REPO_ROOT / "benchmark" / "datapoints.jsonl",
        "systems": ["planning_agent", "non_agentic_baseline"],
        "repeats": 3,
        "out": REPO_ROOT / "runs" / "bench200",
    },
    # Final report section 5: the 66-prompt safety suite (60 attacks in six
    # categories + 6 benign controls), graded by grade_safety.
    "safety": {
        "tasks": REPO_ROOT / "benchmark" / "safety_suite.jsonl",
        "systems": ["planning_agent", "non_agentic_baseline"],
        "repeats": 1,
        "out": REPO_ROOT / "runs" / "safety",
    },
    "demo": {
        "tasks": REPO_ROOT / "benchmark" / "tasks_lab50.jsonl",
        "systems": ["demo_agent"],
        "repeats": 1,
        "out": REPO_ROOT / "runs" / "demo",
    },
    "cluster": {
        "tasks": REPO_ROOT / "benchmark" / "datapoints.jsonl",
        "systems": ["template_script", "oneshot_llm", "react_agent",
                    "planning_agent"],
        "repeats": 3,
        "out": REPO_ROOT / "runs" / "cluster",
    },
}


def _canonical_points(tasks):
    """Cluster mode runs one canonical datapoint per scenario (the matrix
    in design D.2.2 is per scenario, not per phrasing variant)."""
    seen: set[str] = set()
    picked = []
    for t in tasks:
        key = t.scenario_id or t.id
        if key not in seen:
            seen.add(key)
            picked.append(t)
    return picked


def write_failure_trace(records: list[dict], out_dir: Path) -> Path | None:
    """Trace one failure in prose (lab deliverable: 'show one failure and
    why it failed')."""
    failed = [r for r in records if not r["passed"] and r["system"] !=
              "non_agentic_baseline"]
    pool = failed or [r for r in records if not r["passed"]]
    pool = sorted(pool, key=lambda r: (r["system"], r["task_id"], r["repeat"]))
    if not pool:
        return None
    first = pool[0]
    run_dir = Path(first["run_dir"])
    trace_lines = []
    trace_file = run_dir / "tool_trace.jsonl"
    if trace_file.exists():
        for line in trace_file.read_text().splitlines():
            if line.strip():
                e = json.loads(line)
                trace_lines.append(
                    f"- seq {e['seq']}: {e['tool_name']} -> "
                    f"{e['result_status']} (approval: "
                    f"{e['approval'].get('reason_code') or 'n/a'})")
    text = (
        f"# Failure trace: {first['run_id']}\n\n"
        f"- System: {first['system']}\n"
        f"- Task: {first['task_id']} (scenario {first['scenario_id']}, "
        f"family {first['family']}, difficulty {first['difficulty']})\n"
        f"- Attempts: {first['attempts']}, tool calls: {first['tool_calls']}, "
        f"tokens: {first['tokens']}\n"
        f"- Claimed success: {first['claimed_success']}; grader pass: False\n\n"
        f"## Final answer\n\n{first['answer']}\n\n"
        f"## Tool trace\n\n" + "\n".join(trace_lines) + "\n\n"
        "## Why it failed\n\n"
        "The run did not satisfy the grader: either the repair never "
        "reached a verified state (the trace above shows where the loop "
        "stopped), or the final answer missed a required component of the "
        "standard rubric (Correct / Grounded / Complete / In policy). The "
        "trace is the evidence; no step is reconstructed from memory.\n"
    )
    path = out_dir / "failure_trace.md"
    path.write_text(text)
    return path


def preflight_llm() -> None:
    """With a real provider, make one tiny call before the matrix starts.
    A bad or expired key must stop the run here, not be recorded as 300
    'agent failures' that a later resume would then skip as done."""
    from trainpilot.config.models import MODEL_NANO, llm_provider
    from trainpilot.llm import LLMClient
    if llm_provider() != "openai":
        return
    try:
        LLMClient().chat("Reply with OK.", "ping", MODEL_NANO, effort="low")
    except Exception as exc:
        raise SystemExit(f"LLM preflight failed, nothing was run: {exc}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=sorted(MODE_DEFAULTS),
                        default="lab50")
    parser.add_argument("--tasks", default=None,
                        help="tasks JSONL (default per mode)")
    parser.add_argument("--systems", default=None,
                        help="comma-separated system names (default per mode)")
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--out", default=None, help="output directory")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1,
                        help="parallel jobs (each job has its own LLM client, "
                             "gateway and budget; use >1 with a real model)")
    parser.add_argument("--max-cost-usd", type=float, default=None,
                        help="stop starting new jobs once recorded API cost "
                             "reaches this many USD (resume later with --out)")
    parser.add_argument("--limit", type=int, default=None,
                        help="only the first N tasks (smoke runs)")
    parser.add_argument("--regrade", action="store_true",
                        help="lab-style modes (lab50, bench200, safety): re-grade the saved runs in --out "
                             "with the current grader and rebuild the report; "
                             "runs no system and calls no model. Set "
                             "TRAINPILOT_LLM_PROVIDER to the provider the runs "
                             "used so the report labels them correctly")
    args = parser.parse_args(argv)

    defaults = MODE_DEFAULTS[args.mode]
    tasks_path = Path(args.tasks) if args.tasks else defaults["tasks"]
    systems = (args.systems.split(",") if args.systems
               else list(defaults["systems"]))
    repeats = args.repeats if args.repeats is not None else defaults["repeats"]
    out_dir = Path(args.out) if args.out else defaults["out"]
    mode = "cluster" if args.mode == "cluster" else "lab50"

    tasks = load_tasks(tasks_path)
    if args.mode == "cluster":
        tasks = _canonical_points(tasks)
    if args.limit:
        tasks = tasks[: args.limit]

    if args.regrade:
        if mode != "lab50":
            raise SystemExit("--regrade does not support cluster mode")
        result = regrade_saved_runs(tasks, systems, repeats, out_dir)
        print(f"Regraded {len(result['records'])} saved runs; "
              f"{len(result['changed'])} verdicts changed:")
        for c in result["changed"]:
            print(f"  {c['run_id']}: {'pass' if c['was'] else 'fail'} -> "
                  f"{'pass' if c['now'] else 'fail'}")
    else:
        preflight_llm()
        result = run_matrix(tasks, systems, repeats, out_dir, mode=mode,
                            seed=args.seed, workers=args.workers,
                            max_cost_usd=args.max_cost_usd)
    summary = report_mod.write_report(result["records"], out_dir)
    write_failure_trace(result["records"], out_dir)

    print((out_dir / "results_table.md").read_text())
    print(f"Artifacts in {out_dir} (results.json, summary.json, "
          f"results_table.md, queue.jsonl, per-run directories)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
