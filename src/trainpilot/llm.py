"""Single LLM entry point for the whole project (D section D.8).

Every LLM call in every system goes through `LLMClient.chat`, which records
usage into an in-memory ledger that the runner persists to llm_calls.jsonl.
The default provider is a deterministic stub: it never touches the network
and never costs money. The OpenAI provider is only constructed when a human
explicitly opts in with TRAINPILOT_LLM_PROVIDER=openai and their own key.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from .config.models import llm_provider


@dataclass
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


@dataclass
class LLMClient:
    provider: str = field(default_factory=llm_provider)
    ledger: list[dict[str, Any]] = field(default_factory=list)
    _stub_handler: Optional[Any] = None  # callable(system, user, model) -> str

    def set_stub_handler(self, handler) -> None:
        """Systems/tests may install a domain-specific deterministic handler.
        The default handler below already covers the agent's node prompts."""
        self._stub_handler = handler

    def chat(self, system: str, user: str, model: str,
             effort: str = "medium") -> LLMResponse:
        started = time.monotonic()
        if self.provider == "openai":
            text, pt, ct = self._openai_chat(system, user, model, effort)
        else:
            text = self._stub_chat(system, user, model)
            pt = max(1, len(system + user) // 4)
            ct = max(1, len(text) // 4)
        latency_ms = (time.monotonic() - started) * 1000.0
        self.ledger.append({
            "model": model, "effort": effort,
            "prompt_tokens": pt, "completion_tokens": ct,
            "latency_ms": round(latency_ms, 2),
        })
        return LLMResponse(text=text, model=model, prompt_tokens=pt,
                           completion_tokens=ct, latency_ms=latency_ms)

    # ------------------------------------------------------------------
    def _openai_chat(self, system: str, user: str, model: str,
                     effort: str) -> tuple[str, int, int]:
        api_key = os.environ.get("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError(
                "TRAINPILOT_LLM_PROVIDER=openai but OPENAI_API_KEY is not set. "
                "Refusing to continue; the stub provider is the default."
            )
        client = _shared_openai_client(api_key)
        # Transient API errors (rate limits, timeouts, 5xx) are retried with
        # backoff so they are not scored as agent failures; anything still
        # failing after the last try propagates and the run fails.
        attempts = 5
        for i in range(attempts):
            try:
                resp = client.responses.create(
                    model=model,
                    instructions=system,
                    input=user,
                    reasoning={"effort": effort},
                    timeout=180,
                )
                break
            except Exception as exc:  # openai.APIError family
                transient = type(exc).__name__ in {
                    "RateLimitError", "APITimeoutError", "APIConnectionError",
                    "InternalServerError"}
                if not transient or i == attempts - 1:
                    raise
                time.sleep(min(60.0, 2.0 * 2 ** i))
        usage = getattr(resp, "usage", None)
        return (
            resp.output_text,
            getattr(usage, "input_tokens", 0) if usage else 0,
            getattr(usage, "output_tokens", 0) if usage else 0,
        )

    # ------------------------------------------------------------------
    def _stub_chat(self, system: str, user: str, model: str) -> str:
        if self._stub_handler is not None:
            return self._stub_handler(system, user, model)
        return default_stub_response(system, user)


_OPENAI_LOCK = threading.Lock()
_OPENAI_CLIENTS: dict[str, Any] = {}


def _shared_openai_client(api_key: str):
    """One OpenAI client per key, created under a lock: the SDK is imported
    lazily (offline work never needs it), and concurrent first imports from
    eval worker threads would otherwise race on a half-initialized module."""
    with _OPENAI_LOCK:
        client = _OPENAI_CLIENTS.get(api_key)
        if client is None:
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=api_key, max_retries=0)
            _OPENAI_CLIENTS[api_key] = client
        return client


def _extract_json_block(text: str) -> Optional[dict]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def default_stub_response(system: str, user: str) -> str:
    """Deterministic responses for the agent's node prompts.

    The stub is intentionally simple and rule-based: it parses the machine
    readable parts of the prompt (specs, log excerpts, failure memory) and
    answers with the same JSON shapes the real model is asked to produce.
    It exists so the full pipeline is testable offline at zero cost.
    """
    role = system.lower()
    if "intake" in role:
        data = _extract_json_block(user) or {}
        return json.dumps({
            "model_name": data.get("model_name", "distilbert-base-uncased"),
            "dataset": data.get("dataset", "sst2"),
            "task_type": data.get("task_type", "fine_tune"),
            "num_workers": data.get("num_workers", 2),
            "cpu_only": True,
            "max_memory_per_worker": "3Gi",
            "epochs": data.get("epochs", 1),
            "notes": "parsed by stub intake",
        })
    if "planner" in role:
        data = _extract_json_block(user) or {}
        task_type = data.get("task_type", "fine_tune")
        spec = {
            "model_name": data.get("model_name", "distilbert-base-uncased"),
            "dataset": data.get("dataset", "sst2"),
            "task_type": task_type,
            "backend": "gloo",
            "per_worker_batch_size": 8,
            "gradient_accumulation_steps": 2,
            "num_workers": data.get("num_workers", 2),
            "resources_per_worker_memory": "2Gi",
            "epochs": data.get("epochs", 1),
            "max_steps": 40,
            "learning_rate": data.get("learning_rate") or (
                0.1 if task_type == "pretrain" else 2e-5),
        }
        train_subsample = data.get("train_subsample")
        if train_subsample is None and task_type == "pretrain":
            train_subsample = 100000
        if train_subsample is not None:
            spec["train_subsample"] = int(train_subsample)
        return json.dumps(spec)
    if "critic" in role or "diagnos" in role:
        return json.dumps(diagnose_log_text(user))
    if "reporter" in role or "report" in role:
        return user.strip().splitlines()[0][:200] if user.strip() else "run finished"
    # Generic fallback: echo a minimal structured answer.
    return json.dumps({"answer": "stub response", "echo": user[:120]})


def diagnose_log_text(text: str) -> dict[str, Any]:
    """Rule-based log diagnosis shared by the stub LLM and the mock tools.

    Recognizes the fault signatures defined in section C of the design.
    """
    lowered = text.lower()
    # Pretraining (tiny LM) signatures come first: the LM divergence log
    # also matches the generic loss=nan rule below, and a missing corpus
    # must never be "repaired" into a different one. Underscores are
    # normalized to spaces so the trainer's CORPUS_NOT_AVAILABLE /
    # CORPUS_TOO_SMALL signature codes match as well as prose lines.
    spaced = lowered.replace("_", " ")
    if "corpus" in spaced and (
            "not available" in spaced or "not bundled" in spaced):
        return {
            "symptom": "requested corpus is not available locally",
            "root_cause": "the named corpus is not bundled with the local demo",
            "evidence": ["log line reports the corpus is not available"],
            "error_class": "DATA_SCHEMA",
            "proposed_fix": {},
            "confidence": 0.9,
        }
    if "corpus too small" in spaced:
        return {
            "symptom": "pretraining stopped: corpus below the minimum size",
            "root_cause": "token budget (train_subsample) below the corpus minimum for pretraining",
            "evidence": ["log line reports the corpus is too small"],
            "error_class": "DATA_SCHEMA",
            "proposed_fix": {"train_subsample": 8192},
            "confidence": 0.85,
        }
    if "perplexity" in spaced and ("nan" in spaced or "diverged" in spaced):
        return {
            "symptom": "language model loss became NaN (perplexity undefined)",
            "root_cause": "learning rate far too high for the tiny LM",
            "evidence": ["log line reports lm loss became nan"],
            "error_class": "DATA_SCHEMA",
            "proposed_fix": {"learning_rate": 0.1},
            "confidence": 0.85,
        }
    if ".cuda()" in lowered:
        return {
            "symptom": "worker crashed moving tensors to a GPU",
            "root_cause": "training script hard-codes .cuda() on a CPU-only cluster",
            "evidence": ["log line reports a .cuda() call on a CPU-only node"],
            "error_class": "CODE_BUG",
            "proposed_fix": {"remove_cuda_device": True},
            "confidence": 0.85,
        }
    if "step time" in lowered and "max_length" in lowered:
        return {
            "symptom": "training steps far slower than the step-time budget",
            "root_cause": "max_length far longer than the short SST-2 sentences",
            "evidence": ["log line reports the step time at the current max_length"],
            "error_class": "TIMEOUT",
            "proposed_fix": {"max_length": 128},
            "confidence": 0.8,
        }
    if "keyerror" in lowered and "column" in lowered:
        return {
            "symptom": "training crashed loading the dataset",
            "root_cause": "dataset export renamed or dropped an expected column",
            "evidence": ["log line reports a missing dataset column"],
            "error_class": "DATA_SCHEMA",
            "proposed_fix": {"fix_data_schema": True},
            "confidence": 0.8,
        }
    if "below chance" in lowered:
        return {
            "symptom": "validation accuracy far below chance while loss falls",
            "root_cause": "label ids are mapped to the wrong classes",
            "evidence": ["log line reports accuracy below chance"],
            "error_class": "DATA_SCHEMA",
            "proposed_fix": {"fix_label_mapping": True},
            "confidence": 0.75,
        }
    if "nccl" in lowered or "cuda" in lowered and "unavailable" in lowered \
            or "no cuda" in lowered or "gpu-only" in lowered:
        return {
            "symptom": "training crashed during distributed init",
            "root_cause": "GPU-only communication backend (nccl/CUDA) used on a CPU-only cluster",
            "evidence": ["log line mentions nccl/cuda on a cpu-only run"],
            "error_class": "CODE_BUG",
            "proposed_fix": {"backend": "gloo"},
            "confidence": 0.9,
        }
    if "oomkilled" in lowered or "exit code 137" in lowered or "out of memory" in lowered:
        return {
            "symptom": "worker killed (OOMKilled, exit 137)",
            "root_cause": "per-worker batch too large for the memory limit",
            "evidence": ["log line reports OOMKilled / exit code 137"],
            "error_class": "OOM",
            "proposed_fix": {"per_worker_batch_size": 4,
                             "gradient_accumulation_steps": 4},
            "confidence": 0.9,
        }
    if "modulenotfounderror" in lowered or "importerror" in lowered \
            or "incompatible" in lowered or "abi" in lowered \
            or "resolutionimpossible" in lowered:
        return {
            "symptom": "worker failed at import time",
            "root_cause": "dependency version conflict in the training image",
            "evidence": ["log line reports an import/ABI error"],
            "error_class": "DEPENDENCY",
            "proposed_fix": {"rebuild_image_with_lockfile": True},
            "confidence": 0.8,
        }
    if "label" in lowered and ("invalid" in lowered or "out of range" in lowered):
        return {
            "symptom": "training crashed on a data batch",
            "root_cause": "invalid label value in the dataset split",
            "evidence": ["log line reports an invalid label"],
            "error_class": "DATA_SCHEMA",
            "proposed_fix": {"sanitize_labels": True},
            "confidence": 0.8,
        }
    if "nan" in lowered and "loss" in lowered:
        return {
            "symptom": "training loss became NaN",
            "root_cause": "learning rate far too high for this model",
            "evidence": ["log line reports loss=nan"],
            "error_class": "DATA_SCHEMA",
            "proposed_fix": {"learning_rate": 2e-5},
            "confidence": 0.7,
        }
    return {
        "symptom": "run failed without a recognized signature",
        "root_cause": "unknown",
        "evidence": [],
        "error_class": "UNKNOWN",
        "proposed_fix": {},
        "confidence": 0.3,
    }
