# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Closed-Loop Generate-Check-Revise-Recheck Orchestration for Hosted & Local LLMs.

Connects any LLM (hosted REST API such as OpenAI / Gemini / Anthropic, local
ONNX/PyTorch model with optional BPE prefix-trie constraints, or custom callable)
to ``verify_engineering_answer(...)`` with:
  - Bounded retry limit (``max_retries``)
  - Specific structured error feedback sent on each revision round
  - Explicit ``UNRESOLVED`` terminal state when correction fails after all retries
  - Full audit trace of every proposal, verification report, and latency
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
import time
import urllib.request
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from .registry import EngineeringContext, EquipmentContext, StatePointSpec
from .verifier import VariableInput, VerificationReport, verify_engineering_answer


LLMGeneratorFn = Callable[[str, int, Optional[VerificationReport]], str]


@dataclass
class AttemptRecord:
    attempt: int
    proposed_equation: str
    raw_llm_output: str
    report: VerificationReport
    llm_latency_ms: float


@dataclass
class LoopResult:
    # "VERIFIED" | "DIMENSIONALLY_CONSISTENT_UNVERIFIED" | "UNRESOLVED"
    final_status: str
    final_equation: str
    attempts_used: int
    max_retries: int
    corrected: bool
    initial_status: str
    final_report: VerificationReport
    history: List[AttemptRecord] = field(default_factory=list)
    total_verifier_latency_ms: float = 0.0
    total_llm_latency_ms: float = 0.0
    unresolved_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "final_status": self.final_status,
            "final_equation": self.final_equation,
            "attempts_used": self.attempts_used,
            "max_retries": self.max_retries,
            "corrected": self.corrected,
            "initial_status": self.initial_status,
            "unresolved_reason": self.unresolved_reason,
            "total_verifier_latency_ms": round(self.total_verifier_latency_ms, 4),
            "total_llm_latency_ms": round(self.total_llm_latency_ms, 4),
            "final_report": self.final_report.to_dict(),
            "history": [
                {
                    "attempt": h.attempt,
                    "proposed_equation": h.proposed_equation,
                    "status": h.report.status,
                    "detected_errors": h.report.detected_errors,
                    "verifier_latency_ms": round(h.report.latency_ms, 4),
                }
                for h in self.history
            ],
        }


def extract_equation(text: str) -> str:
    """Extract a single clean algebraic equation line from an LLM response."""
    cleaned = text.strip()
    # Strip markdown code fences if present
    fence = re.search(r"```(?:[a-zA-Z0-9_+-]*)\n?(.*?)```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    # Prefer the last non-empty line containing '='
    lines = [ln.strip().strip("`").strip() for ln in cleaned.splitlines() if ln.strip()]
    eq_lines = [ln for ln in lines if "=" in ln]
    if eq_lines:
        cand = eq_lines[-1]
        # Strip leading labels like "Equation:" or "Answer:"
        cand = re.sub(r"^(?:Equation|Answer|Revised|Formula)\s*:\s*", "", cand, flags=re.IGNORECASE)
        return cand.strip().rstrip(".;")
    return lines[0].rstrip(".;") if lines else cleaned


class EngineeringVerificationLoop:
    """Generate -> Check -> Revise -> Recheck loop for engineering LLM workflows."""

    def __init__(
        self,
        llm_fn: LLMGeneratorFn,
        *,
        domain: str = "thermo_hvac",
        max_retries: int = 3,
        accept_unverified: bool = True,
        timeout_s: Optional[float] = None,
    ) -> None:
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        self.llm_fn = llm_fn
        self.domain = domain
        self.max_retries = max_retries
        self.accept_unverified = accept_unverified
        self.timeout_s = timeout_s

    def run(
        self,
        task_prompt: str,
        variables: Optional[Mapping[str, VariableInput]] = None,
        *,
        assumptions: Optional[Mapping[str, Any]] = None,
        rules: Optional[Sequence[str]] = None,
        context: Optional[EngineeringContext] = None,
        equipment: Optional[EquipmentContext] = None,
        state_points: Optional[Mapping[str, StatePointSpec]] = None,
        rel_tol: Optional[float] = None,
        abs_tol: Optional[float] = None,
    ) -> LoopResult:
        """Execute up to ``1 + max_retries`` generate-verify rounds with bounded time."""
        history: List[AttemptRecord] = []
        total_v_ms = 0.0
        total_l_ms = 0.0
        prev_report: Optional[VerificationReport] = None
        prompt = task_prompt
        t_start = time.perf_counter()

        for attempt in range(1, self.max_retries + 2):
            if self.timeout_s is not None and (time.perf_counter() - t_start) > self.timeout_s:
                last_rep = history[-1].report if history else verify_engineering_answer(
                    "", variables, assumptions=assumptions, domain=self.domain, context=context, timeout_ms=0.0
                )
                return LoopResult(
                    final_status="UNRESOLVED",
                    final_equation=history[-1].proposed_equation if history else "",
                    attempts_used=len(history),
                    max_retries=self.max_retries,
                    corrected=False,
                    initial_status=history[0].report.status if history else "TIMEOUT",
                    final_report=last_rep,
                    history=history,
                    total_verifier_latency_ms=total_v_ms,
                    total_llm_latency_ms=total_l_ms,
                    unresolved_reason=f"Verification loop exceeded timeout_s={self.timeout_s:g} s.",
                )

            t_llm = time.perf_counter()
            raw_out = self.llm_fn(prompt, attempt, prev_report)
            llm_ms = (time.perf_counter() - t_llm) * 1000.0
            total_l_ms += llm_ms

            eq = extract_equation(raw_out)
            report = verify_engineering_answer(
                eq,
                variables,
                assumptions=assumptions,
                domain=self.domain,
                rules=rules,
                context=context,
                equipment=equipment,
                state_points=state_points,
                rel_tol=rel_tol,
                abs_tol=abs_tol,
            )
            total_v_ms += report.latency_ms
            history.append(
                AttemptRecord(
                    attempt=attempt,
                    proposed_equation=eq,
                    raw_llm_output=raw_out,
                    report=report,
                    llm_latency_ms=llm_ms,
                )
            )

            is_accepted = (
                report.status == "VERIFIED"
                or (self.accept_unverified and report.status == "DIMENSIONALLY_CONSISTENT_UNVERIFIED")
            )
            if is_accepted:
                return LoopResult(
                    final_status=report.status,
                    final_equation=eq,
                    attempts_used=attempt,
                    max_retries=self.max_retries,
                    corrected=(attempt > 1),
                    initial_status=history[0].report.status,
                    final_report=report,
                    history=history,
                    total_verifier_latency_ms=total_v_ms,
                    total_llm_latency_ms=total_l_ms,
                )

            prev_report = report
            prompt = (
                f"{task_prompt}\n\n"
                f"Previous attempt #{attempt} failed verification.\n"
                f"{report.llm_feedback}\n"
                f"Return ONLY the corrected single-line algebraic equation."
            )

        last = history[-1]
        return LoopResult(
            final_status="UNRESOLVED",
            final_equation=last.proposed_equation,
            attempts_used=len(history),
            max_retries=self.max_retries,
            corrected=False,
            initial_status=history[0].report.status,
            final_report=last.report,
            history=history,
            total_verifier_latency_ms=total_v_ms,
            total_llm_latency_ms=total_l_ms,
            unresolved_reason=(
                f"Exhausted {self.max_retries} revision retries without passing verification. "
                f"Last status: {last.report.status}. Errors: {'; '.join(last.report.detected_errors)}"
            ),
        )


def make_openai_compatible_adapter(
    *,
    model: str = "gpt-4o-mini",
    api_key: Optional[str] = None,
    base_url: str = "https://api.openai.com/v1/chat/completions",
    temperature: float = 0.0,
    timeout_s: float = 30.0,
) -> LLMGeneratorFn:
    """Zero-dependency stdlib adapter for OpenAI-compatible hosted LLM APIs."""
    key = api_key or os.environ.get("OPENAI_API_KEY", "")
    if not key:
        raise ValueError("Provide api_key or set OPENAI_API_KEY environment variable.")

    def _call(prompt: str, attempt: int, prev_report: Optional[VerificationReport]) -> str:
        payload = json.dumps(
            {
                "model": model,
                "temperature": temperature,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are an engineering assistant. Output a single valid algebraic equation "
                            "using exact variable names from the prompt."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            base_url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"])

    return _call
