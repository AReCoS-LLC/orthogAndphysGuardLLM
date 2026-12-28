# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unified Plug-In Verification API for LLM-Generated Engineering Answers.

Accepts an LLM's proposed equation, structured variable/assumption registry
(``EngineeringContext`` or plain mapping), tolerances, and timeout budget, and
returns a JSON/Markdown-exportable ``VerificationReport`` separating four
explicit verification stages:
  1. ``syntax`` (passed | failed | unverified)
  2. ``dimensions`` (passed | failed | unverified)
  3. ``numerical`` (passed | failed | unverified, with exposed rel_tol & abs_tol)
  4. ``physical_constraints`` (passed | failed | unverified — HVAC-R laws, regime, CoolProp)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import html as _html
import json
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from .domains import RULESET_VERSION, get_domain_package, get_ruleset_manifest
from .expr_engine import ExpressionAnalysis, VariableSpec, analyze_expression
from .law_verifier import verify_governing_law
from .registry import EngineeringContext, EquipmentContext, StatePointSpec
from .role_binding import OrthogonalStructureStore, RoleSlotConstraint


VariableInput = Union[VariableSpec, str, Mapping[str, Any]]


@dataclass(frozen=True)
class StageCheckResult:
    """Individual verification stage outcome: 'passed', 'failed', or 'unverified'."""

    status: str  # "passed" | "failed" | "unverified"
    summary: str
    details: List[str] = field(default_factory=list)
    tolerance: Optional[Dict[str, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "status": self.status,
            "summary": self.summary,
            "details": list(self.details),
        }
        if self.tolerance is not None:
            out["tolerance"] = dict(self.tolerance)
        return out


def _coerce_variables(
    raw_vars: Mapping[str, VariableInput],
    *,
    p_atm_pa: float = 101325.0,
) -> Dict[str, VariableSpec]:
    out: Dict[str, VariableSpec] = {}
    for sym, spec in raw_vars.items():
        if isinstance(spec, VariableSpec):
            out[sym] = spec
        elif isinstance(spec, str):
            out[sym] = VariableSpec(unit=spec, p_atm_pa=p_atm_pa)
        elif isinstance(spec, Mapping):
            if "unit" not in spec:
                raise ValueError(f"Variable '{sym}' mapping must contain a 'unit' field.")
            out[sym] = VariableSpec(
                unit=str(spec["unit"]),
                value=None if spec.get("value") is None else float(spec["value"]),
                description=str(spec.get("description", "")),
                min_si=None if spec.get("min_si") is None else float(spec["min_si"]),
                max_si=None if spec.get("max_si") is None else float(spec["max_si"]),
                role=str(spec.get("role", "")),
                reference_convention=str(spec.get("reference_convention", "absolute")),
                p_atm_pa=float(spec.get("p_atm_pa", p_atm_pa)),
            )
        else:
            raise TypeError(f"Unsupported variable definition type for '{sym}': {type(spec).__name__}")
    return out


@dataclass
class VerificationReport:
    """Structured, reviewable engineering verification result."""

    # Overall status:
    # - "VERIFIED"
    # - "DIMENSIONALLY_CONSISTENT_UNVERIFIED"
    # - "ERROR_DETECTED"
    # - "MISSING_DEFINITIONS"
    # - "UNSUPPORTED_EXPRESSION"
    # - "TIMEOUT"
    status: str
    equation: str
    domain: str
    dimensional_consistent: bool
    unit_scale_consistent: bool
    checks: Dict[str, StageCheckResult] = field(default_factory=dict)
    satisfied_constraints: List[str] = field(default_factory=list)
    detected_errors: List[str] = field(default_factory=list)
    unverified_aspects: List[str] = field(default_factory=list)
    missing_variables: List[str] = field(default_factory=list)
    missing_context: List[str] = field(default_factory=list)
    active_assumptions: Dict[str, Any] = field(default_factory=dict)
    rules_applied: List[str] = field(default_factory=list)
    equipment_context: Optional[Dict[str, Any]] = None
    coolprop_properties: Dict[str, Dict[str, float]] = field(default_factory=dict)
    tolerances: Dict[str, float] = field(default_factory=lambda: {"rel_tol": 1e-3, "abs_tol": 1e-9})
    explanation: str = ""
    llm_feedback: str = ""
    latency_ms: float = 0.0
    ruleset_version: str = RULESET_VERSION
    ruleset_sha256: str = ""
    unit_convention_matched: Optional[str] = None
    expression_analysis: Optional[ExpressionAnalysis] = None

    @property
    def passed(self) -> bool:
        return self.status in ("VERIFIED", "DIMENSIONALLY_CONSISTENT_UNVERIFIED")

    @property
    def fully_verified(self) -> bool:
        return self.status == "VERIFIED"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "equation": self.equation,
            "domain": self.domain,
            "dimensional_consistent": self.dimensional_consistent,
            "unit_scale_consistent": self.unit_scale_consistent,
            "checks": {k: v.to_dict() for k, v in self.checks.items()},
            "satisfied_constraints": list(self.satisfied_constraints),
            "detected_errors": list(self.detected_errors),
            "unverified_aspects": list(self.unverified_aspects),
            "missing_variables": list(self.missing_variables),
            "missing_context": list(self.missing_context),
            "active_assumptions": dict(self.active_assumptions),
            "rules_applied": list(self.rules_applied),
            "equipment_context": self.equipment_context,
            "coolprop_properties": self.coolprop_properties,
            "tolerances": dict(self.tolerances),
            "explanation": self.explanation,
            "llm_feedback": self.llm_feedback,
            "latency_ms": round(self.latency_ms, 4),
            "ruleset_version": self.ruleset_version,
            "ruleset_sha256": self.ruleset_sha256,
            "unit_convention_matched": self.unit_convention_matched,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        """Render a human-reviewable engineering verification report."""
        lines = [
            f"## Engineering Verification Report — `{self.status}`",
            "",
            f"- **Equation:** `{self.equation}`",
            f"- **Domain Package:** `{self.domain}` · **Ruleset:** `{self.ruleset_version}` (`{self.ruleset_sha256[:12]}`)",
            f"- **Unit Convention Matched:** `{self.unit_convention_matched or 'none'}`",
            f"- **Tolerances:** `rel_tol={self.tolerances.get('rel_tol')}`, `abs_tol={self.tolerances.get('abs_tol')}`",
            f"- **Latency:** `{self.latency_ms:.3f} ms`",
            "",
            "### Stage-by-Stage Results",
            "| Stage | Status | Summary |",
            "| :--- | :---: | :--- |",
        ]
        for stage in ("syntax", "dimensions", "numerical", "physical_constraints", "governing_law"):
            if stage in self.checks:
                sc = self.checks[stage]
                lines.append(f"| `{stage}` | **{sc.status.upper()}** | {sc.summary} |")
        if self.active_assumptions:
            lines.extend(["", "### Active Assumptions", f"`{json.dumps(self.active_assumptions)}`"])
        if self.rules_applied:
            lines.extend(["", "### Rules Applied", ", ".join(f"`{r}`" for r in self.rules_applied)])
        if self.detected_errors:
            lines.extend(["", "### Detected Errors"])
            lines.extend(f"- {e}" for e in self.detected_errors)
        if self.satisfied_constraints:
            lines.extend(["", "### Satisfied Constraints"])
            lines.extend(f"- {s}" for s in self.satisfied_constraints)
        if self.unverified_aspects or self.missing_context:
            lines.extend(["", "### Unverified Aspects & Open Questions"])
            lines.extend(f"- {u}" for u in self.unverified_aspects)
            lines.extend(f"- {m}" for m in self.missing_context)
        if self.coolprop_properties:
            lines.extend(["", "### CoolProp Computed Properties", f"```json\n{json.dumps(self.coolprop_properties, indent=2)}\n```"])
        return "\n".join(lines)

    def to_certificate_html(
        self,
        *,
        variables: Optional[Mapping[str, Any]] = None,
        component_bindings: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> str:
        """Render a self-contained, print-to-PDF ready Verification Certificate with SHA-256 digest."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        canonical_json = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        payload_for_hash = canonical_json.encode("utf-8")
        full_digest = hashlib.sha256(payload_for_hash).hexdigest()
        digest = full_digest[:16].upper()
        safe_embedded_json = canonical_json.replace("</", "<\\/")
        badge_bg, badge_fg = (
            ("#ECFDF3", "#067647") if self.status == "VERIFIED"
            else ("#FEF3F2", "#B42318") if self.status == "ERROR_DETECTED"
            else ("#FFFAEB", "#B54708")
        )
        esc = _html.escape
        stage_rows = []
        for stage in ("syntax", "dimensions", "numerical", "physical_constraints", "governing_law"):
            if stage in self.checks:
                sc = self.checks[stage]
                s_col = "#067647" if sc.status == "passed" else "#B42318" if sc.status == "failed" else "#B54708"
                stage_rows.append(
                    f"<tr><td><code>{esc(stage)}</code></td>"
                    f"<td style='font-weight:700;color:{s_col};'>{esc(sc.status.upper())}</td>"
                    f"<td>{esc(sc.summary)}</td></tr>"
                )
        var_section = ""
        if variables:
            vrows = []
            for sym, spec in variables.items():
                if isinstance(spec, VariableSpec):
                    u, val = spec.unit, spec.value
                elif isinstance(spec, Mapping):
                    u, val = spec.get("unit", ""), spec.get("value", "")
                else:
                    u, val = str(spec), ""
                vrows.append(f"<tr><td><code>{esc(str(sym))}</code></td><td><code>{esc(str(u))}</code></td><td>{esc(str(val))}</td></tr>")
            var_section = (
                "<h2>Declared Variables &amp; Units</h2>"
                "<table><thead><tr><th>Symbol</th><th>Unit</th><th>Value</th></tr></thead>"
                f"<tbody>{''.join(vrows)}</tbody></table>"
            )
        bind_section = ""
        if component_bindings:
            brows = "".join(
                f"<tr><td><code>{esc(str(b.get('component', '')))}</code></td>"
                f"<td><code>{esc(str(b.get('role', '')))}</code></td>"
                f"<td><code>{esc(str(b.get('symbol', '')))}</code></td>"
                f"<td><code>{esc(str(b.get('unit', '')))}</code></td></tr>"
                for b in component_bindings
            )
            bind_section = (
                "<h2>Clifford Cl(N,0) Component-Role Bindings</h2>"
                "<table><thead><tr><th>Component</th><th>Role</th><th>Symbol</th><th>Unit</th></tr></thead>"
                f"<tbody>{brows}</tbody></table>"
            )
        err_html = (
            "<h2>Detected Errors</h2><ul>" + "".join(f"<li style='color:#B42318;'>{esc(e)}</li>" for e in self.detected_errors) + "</ul>"
            if self.detected_errors else ""
        )
        sat_html = (
            "<h2>Satisfied Constraints</h2><ul>" + "".join(f"<li style='color:#067647;'>{esc(s)}</li>" for s in self.satisfied_constraints) + "</ul>"
            if self.satisfied_constraints else ""
        )
        unv_items = list(self.unverified_aspects) + list(self.missing_context)
        if not unv_items:
            unv_items = ["Unstated physical assumptions outside the declared domain rules remain the engineer's responsibility."]
        unv_html = "<h2>Unverified Aspects &amp; Scope Boundaries</h2><ul>" + "".join(f"<li>{esc(u)}</li>" for u in unv_items) + "</ul>"
        return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>Orthog-PhysGuard Verification Certificate ({digest})</title>
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;color:#14212A;max-width:860px;margin:32px auto;padding:0 24px;line-height:1.55;}}
.hdr{{display:flex;justify-content:space-between;align-items:flex-start;border-bottom:2px solid #0F2744;padding-bottom:14px;margin-bottom:20px;}}
.badge{{display:inline-block;padding:6px 14px;border-radius:999px;font-weight:800;font-size:13px;background:{badge_bg};color:{badge_fg};}}
.eq{{font-family:Consolas,monospace;font-size:16px;font-weight:700;background:#F7FAFC;border:1px solid #CBD5E1;padding:12px 16px;border-radius:8px;margin:12px 0;}}
h1{{font-size:21px;color:#0F2744;margin:0 0 4px;}} h2{{font-size:15px;color:#0F2744;margin:20px 0 8px;}}
table{{width:100%;border-collapse:collapse;font-size:13.5px;margin-bottom:12px;}}
th,td{{border-bottom:1px solid #E2E8EE;padding:8px 10px;text-align:left;}} th{{background:#F7FAFC;color:#0F2744;}}
.meta{{font-size:12px;color:#526370;}} .foot{{margin-top:26px;padding-top:12px;border-top:1px solid #E2E8EE;font-size:12px;color:#526370;}}
@media print{{body{{margin:0;}}}}
</style></head><body>
<div class="hdr">
  <div><h1>Orthog-PhysGuard Verification Certificate</h1><div class="meta">AReCoS LLC &middot; Domain: <code>{esc(self.domain)}</code> &middot; Generated: {esc(ts)}</div></div>
  <div style="text-align:right;"><span class="badge">{esc(self.status)}</span><div class="meta" style="margin-top:6px;">SHA-256 Digest: <code>{digest}</code></div></div>
</div>
<div class="eq">{esc(self.equation)}</div>
<h2>Stage-by-Stage Verification Results</h2>
<table><thead><tr><th>Stage</th><th>Status</th><th>Details</th></tr></thead><tbody>{''.join(stage_rows)}</tbody></table>
{var_section}{bind_section}{err_html}{sat_html}{unv_html}
<div class="foot">Ruleset: <code>{esc(self.ruleset_version)}</code> (<code>{esc(self.ruleset_sha256[:12])}</code>) &middot; Active Assumptions: <code>{esc(json.dumps(self.active_assumptions))}</code> &middot; Tolerances: <code>rel_tol={self.tolerances.get('rel_tol')}</code> &middot; Verifier Latency: {self.latency_ms:.3f} ms</div>
<script type="application/json" id="orthog-physguard-certificate-payload" data-sha256="{full_digest}">{safe_embedded_json}</script>
</body></html>"""


def _build_llm_feedback(
    status: str,
    equation: str,
    detected_errors: Sequence[str],
    missing_variables: Sequence[str],
    unverified_aspects: Sequence[str],
    variables: Mapping[str, VariableSpec],
    *,
    unitConventionRequested: str = "numeric_value",
    unitConventionMatched: Optional[str] = None,
) -> str:
    if status == "VERIFIED":
        convNote = f" (matched unit convention: {unitConventionMatched})" if unitConventionMatched else ""
        return f"Equation passed syntax, dimensional, numerical, and physical constraint verification{convNote}. No revision needed."
    if status == "DIMENSIONALLY_CONSISTENT_UNVERIFIED":
        notes = " ".join(unverified_aspects)
        return (
            f"Your equation `{equation}` is dimensionally and unit-scale consistent, "
            f"but full physical correctness could not be verified: {notes} "
            f"If an arbitrary dimensionless coefficient or unverified assumption is present, verify it from first principles."
        )
    if status == "MISSING_DEFINITIONS":
        syms = ", ".join(missing_variables)
        return (
            f"Cannot verify `{equation}` because the following symbol(s) have no unit definitions: {syms}. "
            f"Please either define explicit units for [{syms}] or rewrite the equation using only defined variables: "
            f"{', '.join(sorted(variables.keys()))}."
        )
    if status == "UNSUPPORTED_EXPRESSION":
        err_text = " ".join(detected_errors)
        return (
            f"Cannot verify `{equation}` because it uses unsupported syntax/functions ({err_text}). "
            f"Please express the relation as an algebraic equation using standard arithmetic, rational powers, "
            f"or supported functions (sqrt, cbrt, abs, ln, log10, exp, sin, cos, tan, min, max)."
        )
    if status == "TIMEOUT":
        return f"Verification of `{equation}` exceeded the configured timeout budget. Simplify the expression and retry."

    bullet_errors = "\n".join(f"  - {e}" for e in detected_errors)
    defined_list = ", ".join(f"{k} [{v.unit}]" for k, v in variables.items())
    if unitConventionRequested == "quantity":
        convHint = (
            "Active convention: quantity (variables are physical quantities carrying their units; "
            "omit raw unit-conversion literals, e.g. P_w = I_ma^2 * R_ohm)."
        )
    elif unitConventionRequested == "auto":
        convHint = (
            "Active convention: auto (accepts either numeric-value equations with exact conversion factors, "
            "e.g. P_w = (I_ma / 1000)^2 * R_ohm, or pure quantity equations without conversion literals, "
            "e.g. P_w = I_ma^2 * R_ohm)."
        )
    else:
        convHint = (
            "Active convention: numeric_value (variables are plain numbers in their stated units; "
            "include exact unit-conversion factors, e.g. P_w = (I_ma / 1000)^2 * R_ohm for I_ma [mA])."
        )
    return (
        f"Your proposed equation `{equation}` failed engineering verification:\n"
        f"{bullet_errors}\n"
        f"Defined variables: {defined_list}.\n"
        f"{convHint} Revise the equation from first principles to resolve every error above and return the corrected equation."
    )


def verify_engineering_answer(
    equation: str,
    variables: Optional[Mapping[str, VariableInput]] = None,
    *,
    assumptions: Optional[Mapping[str, Any]] = None,
    domain: str = "thermo_hvac",
    rules: Optional[Sequence[str]] = None,
    context: Optional[EngineeringContext] = None,
    equipment: Optional[EquipmentContext] = None,
    state_points: Optional[Mapping[str, StatePointSpec]] = None,
    rel_tol: Optional[float] = None,
    abs_tol: Optional[float] = None,
    timeout_ms: Optional[float] = None,
    custom_rules: Optional[Sequence[Any]] = None,
    role_slot_constraints: Optional[Sequence[RoleSlotConstraint]] = None,
    governing_law: Optional[str] = None,
    law_symbol_map: Optional[Mapping[str, str]] = None,
    allow_external_lookup: bool = False,
    unit_convention: str = "numeric_value",
) -> VerificationReport:
    """Stable single-entry API to verify an LLM-proposed engineering equation.

    Accepts either direct ``variables``/``assumptions`` mappings or a structured
    ``EngineeringContext`` registry, and returns a ``VerificationReport`` with
    separated ``syntax``, ``dimensions``, ``numerical``, and ``physical_constraints``
    stages (each ``passed``, ``failed``, or ``unverified``).
    """
    t0 = time.perf_counter()

    eq_ctx = equipment or (context.equipment if context is not None else None)
    p_atm = 101325.0 if eq_ctx is None else eq_ctx.p_atm_pa
    eff_rel_tol = rel_tol if rel_tol is not None else (context.rel_tol if context is not None else 1e-3)
    eff_abs_tol = abs_tol if abs_tol is not None else (context.abs_tol if context is not None else 1e-9)
    tol_dict = {"rel_tol": eff_rel_tol, "abs_tol": eff_abs_tol}

    merged_vars: Dict[str, VariableSpec] = {}
    if context is not None:
        merged_vars.update(context.variables)
    if variables is not None:
        merged_vars.update(_coerce_variables(variables, p_atm_pa=p_atm))

    merged_assumptions: Dict[str, Any] = {}
    if context is not None:
        merged_assumptions.update(context.assumptions)
    if assumptions is not None:
        merged_assumptions.update(assumptions)

    merged_sp: Dict[str, StatePointSpec] = {}
    if context is not None:
        merged_sp.update(context.state_points)
    if state_points is not None:
        merged_sp.update(state_points)

    missing_ctx = context.audit_missing_context() if context is not None else []
    pkg = get_domain_package(domain)
    manifest = get_ruleset_manifest()
    rs_version = str(manifest["ruleset_version"])
    rs_sha256 = str(manifest["ruleset_sha256"])
    # Always wire the zero-network lazy resolver hook so pre-synced offline UCUM/QUDT caches
    # resolve seamlessly even when allow_external_lookup=False.
    from .sources import get_default_hub

    get_default_hub().install_unit_resolver_hook()
    analysis = analyze_expression(
        equation,
        merged_vars,
        timeout_ms=timeout_ms,
        allow_external_lookup=allow_external_lookup,
        unit_convention=unit_convention,
        rel_tol=eff_rel_tol,
        abs_tol=eff_abs_tol,
    )

    def _finish_early(
        status: str,
        syntax_stage: StageCheckResult,
        dims_stage: StageCheckResult,
        missing_vars: List[str],
    ) -> VerificationReport:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        explanation = " ".join(analysis.errors)
        feedback = _build_llm_feedback(
            status,
            equation,
            analysis.errors,
            missing_vars,
            [],
            merged_vars,
            unitConventionRequested=unit_convention,
        )
        early_checks = {
            "syntax": syntax_stage,
            "dimensions": dims_stage,
            "numerical": StageCheckResult("unverified", "Not evaluated due to earlier stage failure.", tolerance=tol_dict),
            "physical_constraints": StageCheckResult("unverified", "Not evaluated due to earlier stage failure."),
        }
        if governing_law is not None:
            early_checks["governing_law"] = StageCheckResult(
                "unverified", "Not evaluated due to earlier stage failure."
            )
        return VerificationReport(
            status=status,
            equation=equation,
            domain=pkg.name,
            dimensional_consistent=False,
            unit_scale_consistent=False,
            checks=early_checks,
            detected_errors=list(analysis.errors),
            missing_variables=missing_vars,
            missing_context=missing_ctx,
            active_assumptions=dict(pkg.default_assumptions, **merged_assumptions),
            equipment_context=None if eq_ctx is None else eq_ctx.to_dict(),
            tolerances=tol_dict,
            explanation=explanation,
            llm_feedback=feedback,
            latency_ms=dt_ms,
            ruleset_version=rs_version,
            ruleset_sha256=rs_sha256,
            expression_analysis=analysis,
        )

    if analysis.status == "TIMEOUT":
        return _finish_early(
            "TIMEOUT",
            StageCheckResult("unverified", "Parsing timed out before completion.", list(analysis.errors)),
            StageCheckResult("unverified", "Not evaluated due to timeout."),
            [],
        )

    if analysis.status == "MISSING_DEFINITIONS":
        return _finish_early(
            "MISSING_DEFINITIONS",
            StageCheckResult("passed", "Expression tokenized cleanly."),
            StageCheckResult("unverified", f"Missing definitions for: {', '.join(analysis.missing_variables)}", list(analysis.errors)),
            list(analysis.missing_variables),
        )

    if analysis.status == "UNSUPPORTED_EXPRESSION":
        return _finish_early(
            "UNSUPPORTED_EXPRESSION",
            StageCheckResult("unverified", "Unsupported symbolic construct or function.", list(analysis.errors)),
            StageCheckResult("unverified", "Cannot verify dimensions of unsupported expression."),
            [],
        )

    if analysis.status == "SYNTAX_ERROR":
        return _finish_early(
            "ERROR_DETECTED",
            StageCheckResult("failed", "Syntax error in expression.", list(analysis.errors)),
            StageCheckResult("unverified", "Not evaluated due to syntax error."),
            [],
        )

    # Check timeout before domain evaluation
    if timeout_ms is not None and (time.perf_counter() - t0) * 1000.0 > timeout_ms:
        analysis.errors.append(f"Verification timed out (budget={timeout_ms:g} ms).")
        return _finish_early(
            "TIMEOUT",
            StageCheckResult("passed", "Expression parsed cleanly."),
            StageCheckResult("unverified", "Timed out before domain verification."),
            [],
        )

    dom_res = pkg.check(
        equation,
        analysis,
        merged_vars,
        assumptions=merged_assumptions,
        rules=rules,
        equipment=eq_ctx,
        state_points=merged_sp if merged_sp else None,
        rel_tol=eff_rel_tol,
        abs_tol=eff_abs_tol,
    )

    # AST expression-tree role-slot verification (catches positional/pairing/polarity swaps
    # even when both same-unit variables appear in the same equation!)
    slot_list = role_slot_constraints or merged_assumptions.get("role_slot_constraints")
    orth_store = merged_assumptions.get("orthogonal_store")
    if isinstance(orth_store, OrthogonalStructureStore) and slot_list:
        ast_ok, ast_errs = orth_store.verify_equation_role_tree(equation, slot_list)
        if ast_ok:
            dom_res.satisfied_constraints.append(
                f"AST expression-tree Cl(N,0) role-slot verification passed ({len(slot_list)} constraint(s))."
            )
        else:
            dom_res.detected_errors.extend(ast_errs)

    # Declarative customer-defined engineering rules (JSON/CustomRule)
    if custom_rules:
        from .batch import evaluate_custom_rules, load_custom_rules

        c_objs = load_custom_rules(custom_rules)
        c_sat, c_err, c_unv = evaluate_custom_rules(c_objs, merged_vars)
        dom_res.satisfied_constraints.extend(c_sat)
        dom_res.detected_errors.extend(c_err)
        dom_res.unverified_aspects.extend(c_unv)
        dom_res.rules_applied.extend(f"custom:{r.rule_id}" for r in c_objs)

    all_errors = list(analysis.errors) + list(dom_res.detected_errors)
    satisfied = list(dom_res.satisfied_constraints)
    if analysis.dimensional_consistent:
        satisfied.insert(0, "Exact rational 7D SI dimensional consistency satisfied.")
    if analysis.unit_scale_consistent:
        satisfied.insert(1 if analysis.dimensional_consistent else 0, "Unit-scale & reference-convention consistency satisfied.")

    # Build the 4 separated stage check results
    syntax_stage = StageCheckResult("passed", "Algebraic equation parsed cleanly.")

    if analysis.dimensional_consistent and analysis.unit_scale_consistent:
        convLabel = analysis.unitConventionMatched or "coherent_si"
        dims_stage = StageCheckResult(
            "passed",
            f"Exact 7D rational SI dimensions, unit conventions ({convLabel}), and pressure/temperature rules consistent.",
        )
    else:
        dims_stage = StageCheckResult(
            "failed",
            "Dimensional, unit-scale, or affine/gauge convention error detected.",
            list(analysis.errors),
        )

    num_stage = StageCheckResult(
        dom_res.numerical_status,
        dom_res.numerical_details[0] if dom_res.numerical_details else "Numeric check not evaluated.",
        list(dom_res.numerical_details),
        tolerance=tol_dict,
    )

    # Physical constraints stage excludes pure numeric equation mismatch already captured in numerical
    phys_errors = [e for e in dom_res.detected_errors if not e.startswith("Numeric equation mismatch:")]
    phys_satisfied = [
        s for s in dom_res.satisfied_constraints
        if not s.startswith(("Independent SI recomputation", "Independent recomputation"))
    ]
    if phys_errors:
        phys_stage = StageCheckResult("failed", f"{len(phys_errors)} physical constraint violation(s) detected.", phys_errors)
    elif phys_satisfied:
        has_unexplained = any("Unverified dimensionless multiplier" in u for u in dom_res.unverified_aspects)
        if has_unexplained:
            phys_stage = StageCheckResult(
                "unverified",
                "Checked rules passed, but unverified dimensionless multiplier(s) remain.",
                phys_satisfied + list(dom_res.unverified_aspects),
            )
        else:
            phys_stage = StageCheckResult("passed", f"{len(phys_satisfied)} physical constraint(s) verified.", phys_satisfied)
    else:
        phys_stage = StageCheckResult(
            "unverified",
            "No numeric operating-point or physical law constraints could be evaluated.",
            list(dom_res.unverified_aspects),
        )

    checks = {
        "syntax": syntax_stage,
        "dimensions": dims_stage,
        "numerical": num_stage,
        "physical_constraints": phys_stage,
    }

    # Optional Stage 5: Exact symbolic governing-law verification
    law_feedback_extra = ""
    law_unverified = False
    if governing_law is not None:
        law_res = verify_governing_law(
            equation,
            governing_law,
            symbol_map=law_symbol_map,
            orthogonal_store=orth_store if isinstance(orth_store, OrthogonalStructureStore) else None,
            allow_external_lookup=allow_external_lookup,
        )
        checks["governing_law"] = StageCheckResult(
            law_res.status,
            law_res.summary,
            list(law_res.diagnostics),
        )
        dom_res.rules_applied.append(f"governing_law:{law_res.law_id}")
        if law_res.status == "passed":
            src_tag = (
                f" [source={law_res.law_source}:{law_res.law_source_id}, tier={law_res.law_trust_tier}]"
                if law_res.law_source != "curated_core"
                else ""
            )
            satisfied.append(
                f"Exact symbolic governing law verified: {law_res.law_id} ({law_res.canonical_equation}){src_tag}."
            )
            if law_res.law_source != "curated_core" and law_res.law_dimensional_self_check == "unverified":
                law_unverified = True
                dom_res.unverified_aspects.append(
                    f"External governing law '{law_res.law_id}' ({law_res.law_source}:{law_res.law_source_id}) "
                    f"passed symbolic matching, but its external source lacked complete ISQ dimension metadata "
                    f"(trust_tier={law_res.law_trust_tier})."
                )
        elif law_res.status == "failed":
            all_errors.append(
                f"Governing law '{law_res.law_id}' violation ({law_res.defect_type}): {law_res.summary}"
            )
            law_feedback_extra = law_res.feedback
        else:
            law_unverified = True
            dom_res.unverified_aspects.append(law_res.summary)

    for note in analysis.unitAttributionNotes:
        if note not in dom_res.unverified_aspects:
            dom_res.unverified_aspects.append(note)

    if all_errors:
        status = "ERROR_DETECTED"
        explanation = " ".join(all_errors)
    else:
        has_unexplained_mult = any("Unverified dimensionless multiplier" in u for u in dom_res.unverified_aspects)
        has_numeric_values = any(merged_vars[s].value is not None for s in analysis.used_variables)
        if has_unexplained_mult or not has_numeric_values or law_unverified:
            status = "DIMENSIONALLY_CONSISTENT_UNVERIFIED"
            if law_unverified:
                explanation = (
                    "Dimensionally and numerically consistent, but requested Stage 5 governing-law verification "
                    "is unverified (see governing_law stage and unverified_aspects)."
                )
            elif has_unexplained_mult:
                explanation = (
                    "Dimensionally and unit-scale consistent, but contains unverified dimensionless multiplier(s); "
                    "physical correctness is not guaranteed by dimensional analysis alone."
                )
            else:
                explanation = (
                    "Dimensionally consistent (exact 7D SI & unit scales match). Note: dimensional consistency "
                    "does not verify every physical assumption or numeric operating-point limit."
                )
        else:
            status = "VERIFIED"
            explanation = (
                "Verified: syntax, dimensions, unit scales, numerical evaluation, and all applicable "
                f"{pkg.name} physical constraints passed."
            )

    # Explicit incomplete-context diagnostics (never silently hide missing numbers,
    # unconstrained same-unit component roles, or default ambient pressure assumptions)
    missing_num_syms = [s for s in analysis.used_variables if merged_vars[s].value is None]
    if missing_num_syms:
        note = (
            f"Incomplete numeric context: missing value(s) for [{', '.join(missing_num_syms)}] "
            f"— Stage 3 numeric recomputation skipped."
        )
        if note not in missing_ctx:
            missing_ctx.append(note)
    if isinstance(orth_store, OrthogonalStructureStore) and not slot_list:
        bound_in_eq = [
            e.symbol for e in orth_store._entries.values() if e.symbol in analysis.used_variables
        ]
        if len(bound_in_eq) >= 2:
            note = (
                f"Incomplete role-slot context: Cl(N,0) bound variables [{', '.join(sorted(set(bound_in_eq)))}] "
                f"present without explicit role_slot_constraints — AST positional swap slots unverified."
            )
            if note not in missing_ctx:
                missing_ctx.append(note)
    gauge_syms_default_atm = [
        s for s in analysis.used_variables
        if merged_vars[s].unit_spec(allow_external_lookup=allow_external_lookup).is_gauge_pressure
        and eq_ctx is None
        and merged_vars[s].p_atm_pa == 101325.0
        and not analysis.hasExplicitUserPatm
    ]
    if gauge_syms_default_atm:
        note = (
            f"Implicit ambient pressure reference: gauge variable(s) [{', '.join(gauge_syms_default_atm)}] "
            f"used default sea-level p_atm_pa=101325 Pa; supply explicit EquipmentContext for non-sea-level sites."
        )
        if note not in missing_ctx:
            missing_ctx.append(note)

    feedback = _build_llm_feedback(
        status,
        equation,
        all_errors,
        [],
        dom_res.unverified_aspects,
        merged_vars,
        unitConventionRequested=unit_convention,
        unitConventionMatched=analysis.unitConventionMatched,
    )
    if law_feedback_extra:
        feedback = f"{feedback}\nGoverning-law feedback: {law_feedback_extra}"
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return VerificationReport(
        status=status,
        equation=equation,
        domain=pkg.name,
        dimensional_consistent=analysis.dimensional_consistent,
        unit_scale_consistent=analysis.unit_scale_consistent,
        checks=checks,
        satisfied_constraints=satisfied,
        detected_errors=all_errors,
        unverified_aspects=dom_res.unverified_aspects,
        missing_context=missing_ctx,
        active_assumptions=dom_res.active_assumptions,
        rules_applied=dom_res.rules_applied,
        equipment_context=None if eq_ctx is None else eq_ctx.to_dict(),
        coolprop_properties=dom_res.coolprop_properties,
        tolerances=tol_dict,
        explanation=explanation,
        llm_feedback=feedback,
        latency_ms=dt_ms,
        ruleset_version=rs_version,
        ruleset_sha256=rs_sha256,
        unit_convention_matched=None if all_errors else analysis.unitConventionMatched,
        expression_analysis=analysis,
    )
