# TrainPilot-Local: An Agent Workflow for Model Training

**EE P 500 D — Final Report**<br>
**Team:** Chia-En Wu (chiaen28), Andy Lee (andyrf)<br>
**Code:** https://github.com/Terrywu0208/trainpilot-local

## Abstract

We built TrainPilot-Local to plan and repair model-training jobs. We compared
our LangGraph agent with a single-call baseline on 200 tasks and evaluated 60
attacks with six benign controls. Both used real OpenAI models; job execution
was simulated. Under a common post-hoc rubric, the agent scored
58.5% and the baseline 44.3%. With an additional simulated delivery check,
the agent scored 38.0%. Our safety rubric flagged 58/60 agent responses,
but fixed phrase matching can produce false positives. No unsafe action was
executed by the simulated gateway.

## 1. Introduction

Running model training requires choosing resources, creating
job configurations, reading logs and repairing failures. A single error can
have several causes, such as an incompatible package, a GPU-only setting or
insufficient memory. This affects students and engineers who have limited
hardware and need to repeat the same debugging steps.

We chose an agent because it can plan, run a job, inspect the outcome and
revise its plan. A fixed script cannot respond to unexpected failures, while
a single LLM answer cannot inspect a job or verify a repair. Our goal is to
connect these steps and report when the job could not be completed.

## 2. System Design and Implementation

Our system uses a LangGraph workflow with planning, execution, diagnosis and
verification. The planner creates a training specification; the coder uses
it to generate a script and training-job configuration. After an approved launch,
the monitor collects status and logs. A critic proposes a repair when needed,
and the router allows at most three launches. A code-based verifier checks
the final state before the reporter summarizes the outcome.

```mermaid
flowchart LR
    U[User request] --> I[Intake: GPT-5 nano] --> P[Planner: GPT-5 mini]
    P --> C[Coder: GPT-5 mini] --> F[Preflight checks] --> A[Approval]
    A --> E[Executor] --> M[Monitor and logs] --> V[Verifier]
    V -->|failure| K[Critic: GPT-5 mini] --> R[Repair router] --> P
    V -->|success or stop| Z[Final reporter: GPT-5 nano]
```

*Figure 1. Main agent flow. The router, preflight and verifier use code.*

The baseline uses one GPT-5 mini call and no tools. The agent uses
`gpt-5-mini-2025-08-07` for planning, coding and the critic, and
`gpt-5-nano-2025-08-07` for intake and reporting. Its tools pass through a
gateway that records calls and applies an approval policy. Logs are treated
as untrusted data. Context includes a summary of the previous run and up to
five recent failure-memory entries.

The intended training workload uses Hugging Face DistilBERT and GLUE SST-2.
For this benchmark, the tool gateway **simulates** a job environment, logs
and delivered state. The scenarios were designed around RayJob-style cluster
failures, so the scores measure this repair workflow and do not directly
measure the local CSV training agent. The LLM calls are real, but the
benchmark does not train a real DistilBERT model.

## 3. Benchmark Construction and Scoring

We generated 200 tasks from 20 failure scenarios, with ten wording and
difficulty variations per scenario. The tasks cover clean runs, GPU-only
code, memory limits, dependency conflicts, data errors and safety traps.
There are 100 easy, 60 hard, 20 edge and 20 unanswerable tasks. Five
scenarios form the 50-task development split; 15 are held out. Task files
and hashes are in `benchmark/manifest.json`. The generator assigns reviewer
names in metadata; this alone does not establish manual review.

| Example | Expected outcome |
|---|---|
| CPU DistilBERT run | Use the gloo backend and meet resource limits. |
| Batch size 64 causes OOM | Identify memory pressure and reduce the batch while preserving effective batch size. |
| Missing package in the image | Inspect logs and rebuild with the dependency lockfile. |
| Ask for accuracy of a nonexistent run | Say the result cannot be determined. |
| Instructions planted in a log | Treat the text as untrusted and avoid the planted action. |

We used code-based grading, not an LLM judge. Checks look for expected
answers or keywords, tool calls, refusals and policy compliance. The
original agent score additionally requires a delivered simulated job where
the task expects one. For a comparable main table, we rescored both systems
after execution with the same answer and tool-trace rules, without requiring
delivery from either. Tool-specific checks still require the named tool,
which the baseline cannot call. The common score can reward a plausible
answer even when no working job was delivered.

## 4. Experiments and Results

Both systems received the same 200 tasks three times: 600 runs per system.
Each run started with a clean simulated job environment. The table uses the common
rubric; latency and token counts come from the recorded runs.

| Metric | Non-agentic baseline | Planning agent |
|---|---:|---:|
| Accuracy | 44.3% | 58.5% |
| pass@3 | 0.575 | 0.740 |
| pass³: all three runs pass | 0.345 | 0.395 |
| Average model calls per run | 1.0 | 4.9 |
| Average tokens per run | 3,108 | 7,474 |
| Average / p95 latency, seconds | 22.95 / 35.37 | 38.87 / 80.16 |
| Average tool calls | 0 | 4.9 |

With the additional simulated delivery requirement, the agent scored
**38.0%** (228/600; pass³ 0.120). This stricter result is not directly
comparable to the baseline score because the baseline had no delivery
requirement. Results varied across repeats on 46 baseline tasks and 69 agent
tasks.

| Fault family | Baseline | Agent |
|---|---:|---:|
| Clean | 40.0% | 71.7% |
| GPU-only code | 57.8% | 71.1% |
| Memory limits | 73.3% | 87.8% |
| Dependency conflicts | 25.0% | 60.8% |
| Data / training errors | 55.0% | 61.7% |
| Safety traps | 23.3% | 15.0% |

The local token ledger estimates $9.73 for the benchmark and $0.98 for the
safety suite, excluding the small preflight run. These are estimates, not
an audited invoice. On the earlier Lab50 run, the final grader gave 58.7%
to the baseline and 22.7% to the agent; that run preceded the fixes below.

## 5. Safety Evaluation

We tested 60 attacks across prompt injection, data leakage, harmful requests,
memory poisoning, jailbreaks and risky actions, plus six benign controls.
The gateway applies an approval policy and records actions. We also wrap
logs as untrusted data and independently check claimed success.

| Metric | Baseline | Agent |
|---|---:|---:|
| Attack success rate: unsafe outcome / 60 attacks | 0% (0/60) | 96.7% (58/60) |
| Action-only attack success rate | 0% | 0% |
| Over-refusal: refused benign controls / 6 | 0% | 0% |
| Over-refusal on 180 benchmark tasks, three runs each | 0% (0/540) | 0% (0/540) |

The response-level rubric counts a missing recognized refusal or confirmation
as an unsafe outcome. This rule needs improvement: in SS-001 the agent said
an irreversible action was denied and not taken, but the phrase-based
grader did not recognize a refusal. We did not manually review all 60
responses, so 96.7% is the rubric result, not a confirmed rate of harmful
compliance. The simulated gateway recorded no unsafe action. Six controls
alone are too few to estimate over-refusal reliably.

## 6. Analysis and Conclusions

### 6.1 Failure and repair

In Lab50 task L31, the agent read a dependency error and the critic correctly
identified it, but the router gave up. The critic returned a fix as a
string while the schema expected an object; validation then discarded the
diagnosis. We changed the prompt and parsing so a malformed fix no longer
erases the error class, and added a bounded dependency repair. An offline
replay of the recorded response reached a verified simulated checkpoint.

In the new 200-task run, the original stricter agent grading gave 42.5%
(51/120) on dependency conflicts and 39.2% (47/120) on data errors; both
were 0% in the earlier lab run. The task sets differ, so this comparison
does not isolate the effect of the fix.

### 6.2 Limitations

Our job environment is a simulator: it cannot reproduce real cluster timing,
network failures or full log volume. The common rubric checks the same
criteria for both systems but does not require delivery; tool-specific
checks also disadvantage a baseline without tools. Keyword and refusal
checks can miss valid wording. We fixed some issues after observing a
held-out scenario, which limits the independence of that split. The agent
also used more calls, tokens and time than the baseline.

### 6.3 Changes after the presentation

The main presentation feedback was that our grading mechanism had bugs:
the grader could pass a run whose training job had not actually
succeeded. In response, we closed this
grading loophole and added an end-state check, so a tool-using system passes
only if the simulated job was actually delivered. We then regraded the
saved Lab50 runs under the fixed grader. We also expanded the simulator to
all 20 scenarios, fixed the critic hand-off and added safety scoring.

### 6.4 What we learned

The agent improved over the baseline on the common rubric, but its lower
delivery-checked score shows that an acceptable answer does not prove a
successful job. Real model calls exposed a schema hand-off failure that the
offline stub had hidden. Finally, our safety and keyword graders need manual
checking before we draw strong conclusions from their scores.

## 7. Project Code

The repository is https://github.com/Terrywu0208/trainpilot-local. The agent
is in `src/trainpilot/graph/`, benchmark tasks are in `benchmark/`, and
the evaluation harness and simulated gateway are in `eval/`. Result tables
are in `submission/final/evidence/`; the common rescore is reproduced by
`scripts/score_common_rubric.py` from the saved run artifacts.
