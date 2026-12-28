# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Runtime check at the calculation step.

Verifies each equation of an (AI-written) engineering calculation with the ACTUAL input values, the
computed result and their declared units, before the result is used downstream. This is where the
verifier is strongest: every quantity has a value and a unit, so the numeric stage can confirm the
whole equation, including literal unit-conversion factors.

Each step is checked in two passes:

1. **Structure pass (units only, no values).** The declared equation is verified from its units alone:
   syntax, dimensions, and whether the literal unit-conversion factors match the declared units
   (seeded numeric-value check). This pass must not use the computed result: at run time the output
   value comes from the same code, so a value-based check alone would only confirm that the code agrees
   with its own (possibly wrong) equation. A degF difference used as kelvin, or a forgotten /1000, is
   caught here.
2. **Value pass (actual inputs and computed result).** The same equation with the real numbers: an
   implementation that drifts from its declared equation fails the numeric stage, and domain rules are
   applied to the actual values. An optional governing law is checked here.

A step is rejected if either pass rejects it.

Outcomes per step:

* ``verified``     status VERIFIED: the result may be used.
* ``needsReview``  status DIMENSIONALLY_CONSISTENT_UNVERIFIED: not wrong, but something could not be
                   confirmed (listed in ``unverifiedAspects``); used, and flagged for the reviewing engineer.
* ``rejected``     any other status: by default raises :class:`PhysGuardRejection` so the bad number
                   never reaches the next step.

Example::

    calc = CalcSession("AHU-3 cooling coil", domain="thermo_hvac")
    qSens = V_air * 0.00047194745 * rho_air * cp_air * (T_return - T_supply) * 5 / 9
    calc.check(
        "sensibleLoad",
        "Q_sens = V_air * 0.00047194745 * rho_air * cp_air * (T_return - T_supply) * 5 / 9",
        inputs={"V_air": (V_air, "cfm"), "rho_air": (rho_air, "kg/m^3"), "cp_air": (cp_air, "J/(kg*K)"),
                "T_return": (T_return, "degF"), "T_supply": (T_supply, "degF")},
        output=("Q_sens", qSens, "W"),
    )
    calc.writeBundle("calcRecord/")   # JSON log, Markdown report, one HTML certificate per step
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import functools
import hashlib
import inspect
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .verifier import VariableSpec, VerificationReport, verify_engineering_answer

QuantityInput = Tuple[float, str]          # (value, unit)
OutputSpec = Tuple[str, float, str]        # (name, computedValue, unit)

OUTCOME_VERIFIED = "verified"
OUTCOME_NEEDS_REVIEW = "needsReview"
OUTCOME_REJECTED = "rejected"


class PhysGuardRejection(Exception):
    """Raised when a calculation step fails verification (default ``onReject="raise"``)."""

    def __init__(self, record: "CalcStepRecord", report: VerificationReport) -> None:
        self.record = record
        self.report = report
        errs = "; ".join(record.errors) or record.status
        super().__init__(f"Calculation step '{record.stepName}' rejected ({record.status}): {errs}")


@dataclass
class CalcStepRecord:
    stepName: str
    equation: str
    domain: str
    inputs: Dict[str, Dict[str, Any]]
    output: Dict[str, Any]
    status: str
    outcome: str
    errors: List[str]
    unverifiedAspects: List[str]
    structureStatus: str
    unitConventionMatched: Optional[str]
    governingLaw: Optional[str]
    rulesetVersion: str
    rulesetSha256: str
    latencyMs: float
    timestampUtc: str
    certificateFile: Optional[str] = None

    def toDict(self) -> Dict[str, Any]:
        return asdict(self)


def _safeName(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("_") or "step"


@dataclass
class CalcSession:
    """Collects verified calculation steps for one calculation run (one project, one design case)."""

    project: str
    domain: str = "thermo_hvac"
    unitConvention: str = "numeric_value"
    onReject: str = "raise"                  # "raise" or "record"
    rejectNeedsReview: bool = False          # True: treat needsReview as rejected
    records: List[CalcStepRecord] = field(default_factory=list)
    _reports: Dict[int, VerificationReport] = field(default_factory=dict, repr=False)
    _variables: Dict[int, Dict[str, VariableSpec]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if self.onReject not in ("raise", "record"):
            raise ValueError("onReject must be 'raise' or 'record'")

    # ------------------------------------------------------------------ core check
    def check(
        self,
        stepName: str,
        equation: str,
        *,
        inputs: Mapping[str, QuantityInput],
        output: OutputSpec,
        domain: Optional[str] = None,
        governingLaw: Optional[str] = None,
        lawSymbolMap: Optional[Mapping[str, str]] = None,
        assumptions: Optional[Mapping[str, Any]] = None,
    ) -> float:
        """Verify one step with its actual values; return the computed result if it may be used."""
        outName, outValue, outUnit = output
        variables: Dict[str, VariableSpec] = {}
        for name, spec in inputs.items():
            value, unit = spec
            if value is None:
                raise ValueError(f"Input '{name}' of step '{stepName}' has no value; the calculation step needs all values.")
            variables[name] = VariableSpec(unit, value=float(value))
        if outName in variables:
            raise ValueError(f"Output '{outName}' of step '{stepName}' is also listed as an input.")
        variables[outName] = VariableSpec(outUnit, value=float(outValue))

        dom = domain or self.domain
        t0 = time.perf_counter()
        # Pass 1: structure from units only (independent of the computed result).
        structure = verify_engineering_answer(
            equation,
            {n: VariableSpec(v.unit) for n, v in variables.items()},
            domain=dom,
            assumptions=assumptions,
            unit_convention=self.unitConvention,
        )
        # Pass 2: actual inputs and computed result.
        report = verify_engineering_answer(
            equation,
            variables,
            domain=dom,
            assumptions=assumptions,
            governing_law=governingLaw,
            law_symbol_map=lawSymbolMap,
            unit_convention=self.unitConvention,
        )
        latencyMs = (time.perf_counter() - t0) * 1000.0

        errors = [f"structure: {e}" for e in structure.detected_errors] if not structure.passed else []
        errors += list(report.detected_errors)
        if not structure.passed:
            outcome = OUTCOME_REJECTED
        elif report.status == "VERIFIED":
            outcome = OUTCOME_VERIFIED
        elif report.status == "DIMENSIONALLY_CONSISTENT_UNVERIFIED" and not self.rejectNeedsReview:
            outcome = OUTCOME_NEEDS_REVIEW
        else:
            outcome = OUTCOME_REJECTED

        record = CalcStepRecord(
            stepName=stepName,
            equation=equation,
            domain=dom,
            inputs={n: {"value": float(v), "unit": u} for n, (v, u) in inputs.items()},
            output={"name": outName, "value": float(outValue), "unit": outUnit},
            status=report.status,
            outcome=outcome,
            errors=errors,
            unverifiedAspects=list(report.unverified_aspects),
            structureStatus=structure.status,
            unitConventionMatched=report.unit_convention_matched,
            governingLaw=governingLaw,
            rulesetVersion=report.ruleset_version,
            rulesetSha256=report.ruleset_sha256,
            latencyMs=round(latencyMs, 3),
            timestampUtc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        idx = len(self.records)
        self.records.append(record)
        self._reports[idx] = report
        self._variables[idx] = variables

        if outcome == OUTCOME_REJECTED and self.onReject == "raise":
            raise PhysGuardRejection(record, report)
        return float(outValue)

    # ------------------------------------------------------------------ decorator form
    def equation(
        self,
        equation: str,
        *,
        units: Mapping[str, str],
        output: Tuple[str, str],
        stepName: Optional[str] = None,
        governingLaw: Optional[str] = None,
        lawSymbolMap: Optional[Mapping[str, str]] = None,
        domain: Optional[str] = None,
    ) -> Callable[[Callable[..., float]], Callable[..., float]]:
        """Decorate a function that computes one equation; every call is checked with its actual arguments.

        The function's parameter names must match the equation's input variable names.
        """
        outName, outUnit = output

        def deco(fn: Callable[..., float]) -> Callable[..., float]:
            sig = inspect.signature(fn)
            missing = [p for p in sig.parameters if p not in units]
            if missing:
                raise ValueError(f"No unit declared for parameter(s) {missing} of '{fn.__name__}'.")

            @functools.wraps(fn)
            def wrapper(*args: Any, **kwargs: Any) -> float:
                bound = sig.bind(*args, **kwargs)
                bound.apply_defaults()
                result = fn(*bound.args, **bound.kwargs)
                return self.check(
                    stepName or fn.__name__,
                    equation,
                    inputs={n: (bound.arguments[n], units[n]) for n in sig.parameters},
                    output=(outName, result, outUnit),
                    domain=domain,
                    governingLaw=governingLaw,
                    lawSymbolMap=lawSymbolMap,
                )

            return wrapper

        return deco

    # ------------------------------------------------------------------ results
    def summary(self) -> Dict[str, Any]:
        n = len(self.records)
        count = lambda o: sum(1 for r in self.records if r.outcome == o)  # noqa: E731
        return {
            "project": self.project,
            "steps": n,
            "verified": count(OUTCOME_VERIFIED),
            "needsReview": count(OUTCOME_NEEDS_REVIEW),
            "rejected": count(OUTCOME_REJECTED),
            "unitConvention": self.unitConvention,
            "totalVerifierMs": round(sum(r.latencyMs for r in self.records), 3),
        }

    def toMarkdown(self) -> str:
        s = self.summary()
        lines = [
            f"# Calculation verification record: {self.project}",
            "",
            f"Steps: {s['steps']} · verified {s['verified']} · needs review {s['needsReview']} · rejected {s['rejected']}"
            f" · unit convention `{self.unitConvention}` · verifier time {s['totalVerifierMs']} ms",
            "",
            "| # | Step | Equation | Result | Outcome | Notes |",
            "| ---: | :--- | :--- | :--- | :--- | :--- |",
        ]
        for i, r in enumerate(self.records, 1):
            notes = "; ".join(r.errors or r.unverifiedAspects).replace("|", "/")[:300]
            res = f"{r.output['name']} = {r.output['value']:.6g} {r.output['unit']}"
            lines.append(f"| {i} | {r.stepName} | `{r.equation}` | {res} | {r.outcome} | {notes} |")
        lines += ["", "Every step was checked with its actual input values and computed result.",
                  "`needsReview` steps are dimensionally consistent but carry something the verifier could not confirm;",
                  "the reviewing engineer decides on them."]
        return "\n".join(lines) + "\n"

    def writeBundle(self, outDir: Union[str, Path]) -> Path:
        """Write ``calcLog.json``, ``calcReport.md`` and one HTML certificate per step, plus a SHA-256 manifest."""
        out = Path(outDir)
        certDir = out / "certificates"
        certDir.mkdir(parents=True, exist_ok=True)
        for idx, rec in enumerate(self.records):
            html = self._reports[idx].to_certificate_html(variables=self._variables[idx])
            fname = f"{idx + 1:02d}_{_safeName(rec.stepName)}.html"
            (certDir / fname).write_text(html, encoding="utf-8")
            rec.certificateFile = f"certificates/{fname}"
        log = {"summary": self.summary(), "steps": [r.toDict() for r in self.records]}
        (out / "calcLog.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
        (out / "calcReport.md").write_text(self.toMarkdown(), encoding="utf-8")
        manifest = {
            str(p.relative_to(out)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.rglob("*")) if p.is_file() and p.name != "manifest.sha256.json"
        }
        (out / "manifest.sha256.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return out


__all__ = [
    "CalcSession",
    "CalcStepRecord",
    "PhysGuardRejection",
    "OUTCOME_VERIFIED",
    "OUTCOME_NEEDS_REVIEW",
    "OUTCOME_REJECTED",
]
