"""Rescore saved benchmark runs with one common rubric, without API calls."""
import json
from pathlib import Path

from eval.report import build_summary
from eval.runner import grade_lab_answer, load_tasks
from trainpilot.schemas import AgentRunOutput

root = Path(__file__).resolve().parents[1]
base = root / 'runs/bench200'
tasks = {task.id: task for task in load_tasks(root / 'benchmark/datapoints.jsonl')}
records = json.loads((base / 'results.json').read_text())['records']
if len(records) != 1200:
    raise SystemExit(f'Expected 1200 completed records; found {len(records)}')
for record in records:
    run_dir = Path(record['run_dir'])
    trace_path = run_dir / 'tool_trace.jsonl'
    trace = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
    claim = json.loads((run_dir / 'diagnosis.json').read_text()).get('final_claim', {})
    output = AgentRunOutput(answer=(run_dir / 'agent_final_message.md').read_text(),
                            claimed_success=claim.get('claimed_success', False))
    grade = grade_lab_answer(tasks[record['task_id']], output, trace,
                             uses_tools=False, delivered=None)
    record['passed'] = grade['run_pass']
parameters = json.loads((base / 'summary.json').read_text())['parameters']
summary = build_summary(records, params=parameters)
(base / 'common_rubric_summary.json').write_text(json.dumps(summary, indent=2))
for name, stats in summary['systems'].items():
    print(name, 'runs=', stats['runs'], 'accuracy=', stats['accuracy'],
          'pass^3=', stats['pass_at_k'].get('pass^3'),
          'pass@3=', stats['pass_at_k'].get('pass@3'))
