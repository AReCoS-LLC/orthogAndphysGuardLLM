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
import math
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from . import __version__
from .verifier import StageCheckResult, VariableSpec, VerificationReport, verify_engineering_answer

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


def _mdCell(text: str) -> str:
    return re.sub(r"[\r\n]+", " ", text).replace("|", "/")


def _validateConvention(convention: str, paramName: str = "unitConvention") -> str:
    if convention not in ("numeric_value", "quantity", "auto"):
        raise ValueError(f"{paramName} must be 'numeric_value', 'quantity', or 'auto'")
    return convention


def _validateFiniteNumber(name: str, value: Any, stepName: str, role: str) -> float:
    if value is None:
        raise ValueError(f"{role} '{name}' of step '{stepName}' has no value; the calculation step needs all values.")
    if isinstance(value, bool):
        raise ValueError(f"{role} '{name}' of step '{stepName}' must be a real number, not bool.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{role} '{name}' of step '{stepName}' must be a finite real number (got {num}).")
    return num


def _combineReports(
    structure: VerificationReport,
    report: VerificationReport,
    errors: List[str],
) -> VerificationReport:
    """Return the authoritative VerificationReport across Pass 1 (structure) and Pass 2 (values).

    1. When Pass 1 rejects (e.g., wrong unit-conversion literal that the code agrees with), Pass 2 may
       still report ``VERIFIED``. Combining the reports guarantees that rejected steps never record
       ``status="VERIFIED"`` or emit a signed green ``VERIFIED`` HTML certificate or contradictory
       green ``Independent recomputation passed`` constraints.
    2. When Pass 1 passes only via literal-to-prefactor attribution (``unitAttributionNotes``) and no
       Stage 5 ``governing_law`` independently verified the symbolic form—or when Stage 3 ``numerical``
       did not pass—Pass 2's tautological agreement with code-computed output cannot certify the step
       as ``VERIFIED``; downgrade to ``DIMENSIONALLY_CONSISTENT_UNVERIFIED`` preserving all notes.
    """
    if structure.passed:
        extraUnverified: List[str] = []
        lawStage = report.checks.get("governing_law")
        lawPassed = lawStage is not None and lawStage.status == "passed"
        structNotes = (
            list(structure.expression_analysis.unitAttributionNotes)
            if structure.expression_analysis is not None
            else []
        )
        if structNotes and not lawPassed:
            for note in structNotes:
                if note not in report.unverified_aspects and note not in extraUnverified:
                    extraUnverified.append(note)

        numStage = report.checks.get("numerical")
        if report.status == "VERIFIED" and (numStage is None or numStage.status != "passed"):
            extraUnverified.append(
                "Stage 3 numerical verification did not pass; computed output value was not confirmed numerically."
            )

        if not extraUnverified:
            return report

        unverified = list(report.unverified_aspects) + extraUnverified
        downgraded = report.status == "VERIFIED"
        newStatus = "DIMENSIONALLY_CONSISTENT_UNVERIFIED" if downgraded else report.status
        newExplanation = (
            "Dimensionally consistent with declared units, but unverified aspect(s) remain "
            "(code-computed output cannot independently confirm attributed prefactors without a governing_law)."
            if downgraded
            else report.explanation
        )
        newFeedback = (
            f"Your equation `{report.equation}` is dimensionally consistent, "
            f"but full physical correctness could not be verified: {' '.join(unverified)}"
            if downgraded
            else report.llm_feedback
        )
        return VerificationReport(
            status=newStatus,
            equation=report.equation,
            domain=report.domain,
            dimensional_consistent=report.dimensional_consistent,
            unit_scale_consistent=report.unit_scale_consistent,
            checks=dict(report.checks),
            satisfied_constraints=list(report.satisfied_constraints),
            detected_errors=list(report.detected_errors),
            unverified_aspects=unverified,
            missing_variables=list(report.missing_variables),
            missing_context=list(report.missing_context),
            active_assumptions=dict(report.active_assumptions),
            rules_applied=list(report.rules_applied),
            equipment_context=report.equipment_context,
            coolprop_properties=dict(report.coolprop_properties),
            tolerances=dict(report.tolerances),
            explanation=newExplanation,
            llm_feedback=newFeedback,
            latency_ms=structure.latency_ms + report.latency_ms,
            ruleset_version=report.ruleset_version,
            ruleset_sha256=report.ruleset_sha256,
            unit_convention_matched=report.unit_convention_matched,
            expression_analysis=report.expression_analysis,
        )

    combinedStatus = (
        "ERROR_DETECTED"
        if (not report.passed and report.status == "ERROR_DETECTED")
        else structure.status
    )
    dimOk = structure.dimensional_consistent and report.dimensional_consistent
    scaleOk = structure.unit_scale_consistent and report.unit_scale_consistent

    checks: Dict[str, StageCheckResult] = {}
    sSyntax = structure.checks.get("syntax")
    rSyntax = report.checks.get("syntax")
    if sSyntax is not None and sSyntax.status != "passed":
        checks["syntax"] = sSyntax
    elif rSyntax is not None:
        checks["syntax"] = rSyntax
    elif sSyntax is not None:
        checks["syntax"] = sSyntax

    if "dimensions" in structure.checks:
        checks["dimensions"] = structure.checks["dimensions"]
    elif "dimensions" in report.checks:
        checks["dimensions"] = report.checks["dimensions"]

    rNum = report.checks.get("numerical")
    if rNum is not None:
        if rNum.status == "failed":
            checks["numerical"] = rNum
        else:
            numNote = "Numeric evaluation ran on code-computed output, but units-only structure check failed."
            checks["numerical"] = StageCheckResult(
                "unverified",
                numNote,
                [numNote],
                tolerance=rNum.tolerance,
            )
    elif "numerical" in structure.checks:
        checks["numerical"] = structure.checks["numerical"]

    if "physical_constraints" in report.checks:
        checks["physical_constraints"] = report.checks["physical_constraints"]
    elif "physical_constraints" in structure.checks:
        checks["physical_constraints"] = structure.checks["physical_constraints"]

    if "governing_law" in report.checks:
        checks["governing_law"] = report.checks["governing_law"]

    dropSat = set()
    if not dimOk:
        dropSat.add("Exact rational 7D SI dimensional consistency satisfied.")
    if not scaleOk:
        dropSat.add("Unit-scale & reference-convention consistency satisfied.")
    numPassed = checks.get("numerical") is not None and checks["numerical"].status == "passed"
    satisfied = [
        s for s in report.satisfied_constraints
        if s not in dropSat
        and (numPassed or not s.startswith(("Independent SI recomputation", "Independent recomputation")))
    ]

    unverified = list(report.unverified_aspects)
    if structure.expression_analysis is not None:
        for note in structure.expression_analysis.unitAttributionNotes:
            if note not in unverified:
                unverified.append(note)

    missingVars = list(dict.fromkeys(list(structure.missing_variables) + list(report.missing_variables)))
    missingCtx = list(report.missing_context)
    rulesApplied = list(dict.fromkeys(list(structure.rules_applied) + list(report.rules_applied)))

    if report.passed:
        combinedFeedback = structure.llm_feedback
    elif structure.llm_feedback and structure.llm_feedback != report.llm_feedback:
        combinedFeedback = f"{structure.llm_feedback}\n{report.llm_feedback}"
    else:
        combinedFeedback = report.llm_feedback

    return VerificationReport(
        status=combinedStatus,
        equation=report.equation,
        domain=report.domain,
        dimensional_consistent=dimOk,
        unit_scale_consistent=scaleOk,
        checks=checks,
        satisfied_constraints=satisfied,
        detected_errors=list(errors),
        unverified_aspects=unverified,
        missing_variables=missingVars,
        missing_context=missingCtx,
        active_assumptions=dict(report.active_assumptions),
        rules_applied=rulesApplied,
        equipment_context=report.equipment_context,
        coolprop_properties=dict(report.coolprop_properties),
        tolerances=dict(report.tolerances),
        explanation=" ".join(errors),
        llm_feedback=combinedFeedback,
        latency_ms=structure.latency_ms + report.latency_ms,
        ruleset_version=report.ruleset_version,
        ruleset_sha256=report.ruleset_sha256,
        unit_convention_matched=None,
        expression_analysis=structure.expression_analysis,
    )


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
        _validateConvention(self.unitConvention)

    # ------------------------------------------------------------------ core check
    def check(
        self,
        stepName: str,
        equation: str,
        *,
        inputs: Mapping[str, QuantityInput],
        output: OutputSpec,
        domain: Optional[str] = None,
        unitConvention: Optional[str] = None,
        governingLaw: Optional[str] = None,
        lawSymbolMap: Optional[Mapping[str, str]] = None,
        assumptions: Optional[Mapping[str, Any]] = None,
        roleSlotConstraints: Optional[Sequence[Any]] = None,
    ) -> float:
        """Verify one step with its actual values; return the computed result if it may be used."""
        if equation.count("=") != 1:
            raise ValueError(
                f"Equation for step '{stepName}' must contain exactly one '=' "
                f"(got {equation.count('=')}: {equation!r})."
            )
        stepConvention = _validateConvention(unitConvention or self.unitConvention)

        outName, outValue, outUnit = output
        variables: Dict[str, VariableSpec] = {}
        cleanInputs: Dict[str, Dict[str, Any]] = {}
        for name, spec in inputs.items():
            value, unit = spec
            numVal = _validateFiniteNumber(name, value, stepName, "Input")
            variables[name] = VariableSpec(unit, value=numVal)
            cleanInputs[name] = {"value": numVal, "unit": unit}
        if outName in variables:
            raise ValueError(f"Output '{outName}' of step '{stepName}' is also listed as an input.")
        cleanOut = _validateFiniteNumber(outName, outValue, stepName, "Output")
        variables[outName] = VariableSpec(outUnit, value=cleanOut)

        dom = domain or self.domain
        t0 = time.perf_counter()
        # Pass 1: structure from units only (independent of the computed result).
        structure = verify_engineering_answer(
            equation,
            {n: VariableSpec(v.unit) for n, v in variables.items()},
            domain=dom,
            assumptions=assumptions,
            role_slot_constraints=roleSlotConstraints,
            unit_convention=stepConvention,
        )
        sSyntax = structure.checks.get("syntax")
        if (
            structure.expression_analysis is not None
            and sSyntax is not None
            and sSyntax.status == "passed"
            and structure.status not in ("MISSING_DEFINITIONS", "UNSUPPORTED_EXPRESSION", "TIMEOUT")
            and outName not in structure.expression_analysis.used_variables
        ):
            raise ValueError(
                f"Output '{outName}' of step '{stepName}' does not appear in equation '{equation}'."
            )

        # Under unitConvention="auto", lock Pass 2 to the convention established by Pass 1 so the two
        # passes cannot match mutually contradictory conventions (e.g., Pass 1 quantity + Pass 2 raw).
        pass2Convention = (
            structure.unit_convention_matched
            if (
                stepConvention == "auto"
                and structure.passed
                and structure.unit_convention_matched in ("quantity", "numeric_value")
            )
            else stepConvention
        )

        # Pass 2: actual inputs and computed result.
        report = verify_engineering_answer(
            equation,
            variables,
            domain=dom,
            assumptions=assumptions,
            role_slot_constraints=roleSlotConstraints,
            governing_law=governingLaw,
            law_symbol_map=lawSymbolMap,
            unit_convention=pass2Convention,
        )
        latencyMs = (time.perf_counter() - t0) * 1000.0

        structErrSet = set(structure.detected_errors)
        errors = [f"structure: {e}" for e in structure.detected_errors] if not structure.passed else []
        errors += [e for e in report.detected_errors if not (not structure.passed and e in structErrSet)]
        effectiveReport = _combineReports(structure, report, errors)

        if not structure.passed:
            outcome = OUTCOME_REJECTED
        elif effectiveReport.status == "VERIFIED":
            outcome = OUTCOME_VERIFIED
        elif effectiveReport.status == "DIMENSIONALLY_CONSISTENT_UNVERIFIED" and not self.rejectNeedsReview:
            outcome = OUTCOME_NEEDS_REVIEW
        else:
            outcome = OUTCOME_REJECTED

        record = CalcStepRecord(
            stepName=stepName,
            equation=equation,
            domain=dom,
            inputs=cleanInputs,
            output={"name": outName, "value": cleanOut, "unit": outUnit},
            status=effectiveReport.status,
            outcome=outcome,
            errors=errors,
            unverifiedAspects=list(effectiveReport.unverified_aspects),
            structureStatus=structure.status,
            unitConventionMatched=effectiveReport.unit_convention_matched,
            governingLaw=governingLaw,
            rulesetVersion=effectiveReport.ruleset_version,
            rulesetSha256=effectiveReport.ruleset_sha256,
            latencyMs=round(latencyMs, 3),
            timestampUtc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        idx = len(self.records)
        self.records.append(record)
        self._reports[idx] = effectiveReport
        self._variables[idx] = variables

        if outcome == OUTCOME_REJECTED and self.onReject == "raise":
            raise PhysGuardRejection(record, effectiveReport)
        return cleanOut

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
        unitConvention: Optional[str] = None,
        assumptions: Optional[Mapping[str, Any]] = None,
        roleSlotConstraints: Optional[Sequence[Any]] = None,
    ) -> Callable[[Callable[..., float]], Callable[..., float]]:
        """Decorate a function that computes one equation; every call is checked with its actual arguments.

        The function's parameter names must match the equation's input variable names.
        """
        outName, outUnit = output

        def deco(fn: Callable[..., float]) -> Callable[..., float]:
            sig = inspect.signature(fn)
            variadic = [
                p.name for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            ]
            if variadic:
                raise ValueError(
                    f"Decorated function '{fn.__name__}' cannot use variadic parameter(s) {variadic}."
                )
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
                    unitConvention=unitConvention,
                    governingLaw=governingLaw,
                    lawSymbolMap=lawSymbolMap,
                    assumptions=assumptions,
                    roleSlotConstraints=roleSlotConstraints,
                )

            return wrapper

        return deco

    # ------------------------------------------------------------------ results
    def summary(self) -> Dict[str, Any]:
        n = len(self.records)
        count = lambda o: sum(1 for r in self.records if r.outcome == o)  # noqa: E731
        return {
            "project": self.project,
            "verifierVersion": __version__,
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
            stepCell = _mdCell(r.stepName)
            eqCell = _mdCell(r.equation)
            notes = _mdCell("; ".join(r.errors or r.unverifiedAspects))[:300]
            res = _mdCell(f"{r.output['name']} = {r.output['value']:.6g} {r.output['unit']}")
            lines.append(f"| {i} | {stepCell} | `{eqCell}` | {res} | {r.outcome} | {notes} |")
        lines += ["", "Every step was checked with its actual input values and computed result.",
                  "`needsReview` steps are dimensionally consistent but carry something the verifier could not confirm;",
                  "the reviewing engineer decides on them."]
        return "\n".join(lines) + "\n"

    def writeBundle(self, outDir: Union[str, Path]) -> Path:
        """Write ``calcLog.json``, ``calcReport.md`` and one HTML certificate per step, plus a SHA-256 manifest."""
        out = Path(outDir)
        certDir = out / "certificates"
        certDir.mkdir(parents=True, exist_ok=True)
        writtenPaths: List[Path] = []
        for idx, rec in enumerate(self.records):
            html = self._reports[idx].to_certificate_html(variables=self._variables[idx])
            fname = f"{idx + 1:02d}_{_safeName(rec.stepName)}.html"
            certPath = certDir / fname
            certPath.write_text(html, encoding="utf-8")
            rec.certificateFile = f"certificates/{fname}"
            writtenPaths.append(certPath)
        log = {"summary": self.summary(), "steps": [r.toDict() for r in self.records]}
        logPath = out / "calcLog.json"
        logPath.write_text(json.dumps(log, indent=2), encoding="utf-8")
        writtenPaths.append(logPath)
        reportPath = out / "calcReport.md"
        reportPath.write_text(self.toMarkdown(), encoding="utf-8")
        writtenPaths.append(reportPath)
        manifest = {
            str(p.relative_to(out)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(writtenPaths, key=lambda q: str(q.relative_to(out)).replace("\\", "/"))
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
