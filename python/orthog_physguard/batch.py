# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Batch Equation Verification, Declarative Custom Engineering Rules & Downloadable Audit Reports."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .domains import RULESET_VERSION, get_ruleset_manifest
from .expr_engine import VariableSpec, analyze_expression
from .role_binding import OrthogonalStructureStore, RoleSlotConstraint
from .verifier import VerificationReport, verify_engineering_answer

MAX_BATCH_ITEMS: int = 500


@dataclass(frozen=True)
class CustomRule:
    """Customer-defined declarative engineering rule (loaded from JSON/dict, zero code needed).

    Evaluates a physical bound or relation on SI-converted variable values:
      - ``lhs``: algebraic expression (e.g. ``"sigma_b"``, ``"COP_c"``, ``"P_dis / P_suc"``)
      - ``operator``: one of ``"<="``, ``"<"``, ``">="``, ``">"``, ``"=="``, ``"!="``
      - ``rhs``: algebraic expression or numeric bound (e.g. ``"sigma_y / SF"``, ``"6.5"``)
      - ``rel_tol``: relative tolerance for ``==`` / ``<=`` / ``>=`` comparisons
    """

    rule_id: str
    description: str
    lhs: str
    operator: str
    rhs: str
    rel_tol: float = 1e-3

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CustomRule":
        op = str(data["operator"]).strip()
        if op not in ("<=", "<", ">=", ">", "==", "!="):
            raise ValueError(f"Unsupported custom rule operator '{op}'")
        return cls(
            rule_id=str(data["rule_id"]),
            description=str(data.get("description", data["rule_id"])),
            lhs=str(data["lhs"]),
            operator=op,
            rhs=str(data["rhs"]),
            rel_tol=float(data.get("rel_tol", 1e-3)),
        )


def evaluate_custom_rules(
    custom_rules: Sequence[CustomRule],
    variables: Mapping[str, VariableSpec],
) -> Tuple[List[str], List[str], List[str]]:
    """Evaluate declarative customer rules in SI units.

    Returns ``(satisfied, errors, unverified)``.
    """
    satisfied: List[str] = []
    errors: List[str] = []
    unverified: List[str] = []

    for rule in custom_rules:
        la = analyze_expression(rule.lhs, variables)
        ra = analyze_expression(rule.rhs, variables)
        if la.status == "MISSING_DEFINITIONS" or ra.status == "MISSING_DEFINITIONS":
            unverified.append(f"Custom rule '{rule.rule_id}' skipped: required variables not present.")
            continue
        if la.status != "OK" or ra.status != "OK":
            errors.append(
                f"Custom rule '{rule.rule_id}' invalid expression: {'; '.join(la.errors + ra.errors)}"
            )
            continue
        if la.dims != ra.dims:
            errors.append(
                f"Custom rule '{rule.rule_id}' dimensional mismatch: {rule.lhs} {la.dims} vs {rule.rhs} {ra.dims}."
            )
            continue
        lv, rv = la.lhs_value_si, ra.lhs_value_si
        if lv is None or rv is None:
            unverified.append(f"Custom rule '{rule.rule_id}' ({rule.description}) unverified: missing numeric values.")
            continue

        scale = max(abs(lv), abs(rv), 1e-12)
        tol = rule.rel_tol * scale
        op = rule.operator
        ok = (
            (op == "<=" and lv <= rv + tol)
            or (op == "<" and lv < rv)
            or (op == ">=" and lv >= rv - tol)
            or (op == ">" and lv > rv)
            or (op == "==" and abs(lv - rv) <= tol)
            or (op == "!=" and abs(lv - rv) > tol)
        )
        if ok:
            satisfied.append(
                f"Custom rule '{rule.rule_id}' passed: {rule.lhs} ({lv:.6g} SI) {op} {rule.rhs} ({rv:.6g} SI)."
            )
        else:
            errors.append(
                f"Custom rule '{rule.rule_id}' violated ({rule.description}): "
                f"{rule.lhs} = {lv:.6g} SI failed `{op}` {rule.rhs} = {rv:.6g} SI."
            )
    return satisfied, errors, unverified


def load_custom_rules(source: Any) -> List[CustomRule]:
    """Load declarative CustomRule objects from a JSON file path or list of dicts."""
    if isinstance(source, (str, Path)):
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        raw = source
    return [r if isinstance(r, CustomRule) else CustomRule.from_dict(r) for r in raw]


@dataclass
class BatchItemResult:
    item_id: str
    report: VerificationReport

    def to_dict(self) -> Dict[str, Any]:
        return {"item_id": self.item_id, **self.report.to_dict()}


@dataclass
class BatchVerificationReport:
    """Aggregate report for batch verification workflows (exportable to JSON / Markdown)."""

    items: List[BatchItemResult] = field(default_factory=list)
    total_latency_ms: float = 0.0
    counts: Dict[str, int] = field(default_factory=dict)
    ruleset_version: str = RULESET_VERSION
    ruleset_sha256: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_items": len(self.items),
            "counts": dict(self.counts),
            "total_latency_ms": round(self.total_latency_ms, 4),
            "ruleset_version": self.ruleset_version,
            "ruleset_sha256": self.ruleset_sha256,
            "items": [it.to_dict() for it in self.items],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        lines = [
            "# Orthog-PhysGuard Batch Verification Audit Report",
            "",
            f"- **Total Equations Checked:** {len(self.items)}",
            f"- **Status Breakdown:** `{json.dumps(self.counts)}`",
            f"- **Total Verifier Latency:** `{self.total_latency_ms:.3f} ms`",
            "",
            "| Item | Domain | Equation | Status | Syntax | Dims | Num | Phys |",
            "| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
        for it in self.items:
            r = it.report
            s = lambda k: r.checks[k].status if k in r.checks else "unverified"
            lines.append(
                f"| `{it.item_id}` | `{r.domain}` | `{r.equation}` | **{r.status}** | "
                f"{s('syntax')} | {s('dimensions')} | {s('numerical')} | {s('physical_constraints')} |"
            )
        lines.append("")
        for it in self.items:
            if it.report.detected_errors:
                lines.append(f"### Findings — `{it.item_id}`")
                for e in it.report.detected_errors:
                    lines.append(f"- {e}")
                lines.append("")
        return "\n".join(lines)

    def save_report(self, path: Any, *, fmt: str = "markdown") -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        content = self.to_json() if fmt.lower() == "json" else self.to_markdown()
        out.write_text(content, encoding="utf-8")
        return out


def verify_batch(
    requests: Sequence[Mapping[str, Any]],
    *,
    default_domain: str = "thermo_hvac",
    custom_rules: Optional[Sequence[CustomRule]] = None,
    max_items: int = MAX_BATCH_ITEMS,
    default_timeout_ms: Optional[float] = None,
) -> BatchVerificationReport:
    """Verify a batch of engineering equation payloads in one bounded deterministic pass.

    Each request dict accepts: ``equation``, ``variables``, optional ``id``,
    ``domain``, ``assumptions``, ``rules``, ``rel_tol``, ``abs_tol``, ``timeout_ms``,
    ``custom_rules``, ``role_bindings``, ``role_slot_constraints``, ``governing_law``,
    and ``law_symbol_map``.
    """
    if len(requests) > max_items:
        raise ValueError(f"Batch size ({len(requests)}) exceeds bounded limit ({max_items} items).")
    t0 = time.perf_counter()
    manifest = get_ruleset_manifest()
    results: List[BatchItemResult] = []
    counts: Dict[str, int] = {}

    for idx, req in enumerate(requests):
        item_id = str(req.get("id", f"ITEM-{idx + 1:03d}"))
        dom = str(req.get("domain", default_domain))
        item_custom = list(custom_rules or [])
        if req.get("custom_rules"):
            item_custom.extend(load_custom_rules(req["custom_rules"]))

        assumptions = dict(req.get("assumptions") or {})
        constraints: Optional[List[RoleSlotConstraint]] = None
        if req.get("role_bindings"):
            store = OrthogonalStructureStore()
            for b in req["role_bindings"]:
                store.bind(
                    str(b["component"]), str(b["role"]), str(b["symbol"]), str(b["unit"]),
                    float(b["value_si"]) if b.get("value_si") is not None else None,
                )
            store.build_superposition()
            assumptions["orthogonal_store"] = store
        if req.get("role_slot_constraints"):
            constraints = []
            for c in req["role_slot_constraints"]:
                pr = c.get("partner_role")
                partner = (str(pr[0]), str(pr[1])) if isinstance(pr, (list, tuple)) and len(pr) == 2 else None
                constraints.append(
                    RoleSlotConstraint(
                        component=str(c["component"]),
                        role=str(c["role"]),
                        position=str(c.get("position", "any")),
                        partner_role=partner,
                    )
                )

        rep = verify_engineering_answer(
            str(req["equation"]),
            req.get("variables", {}),
            assumptions=assumptions if assumptions else None,
            domain=dom,
            rules=req.get("rules"),
            rel_tol=req.get("rel_tol"),
            abs_tol=req.get("abs_tol"),
            timeout_ms=req.get("timeout_ms", default_timeout_ms),
            custom_rules=item_custom if item_custom else None,
            role_slot_constraints=constraints,
            governing_law=req.get("governing_law"),
            law_symbol_map=req.get("law_symbol_map"),
        )
        counts[rep.status] = counts.get(rep.status, 0) + 1
        results.append(BatchItemResult(item_id=item_id, report=rep))

    total_ms = (time.perf_counter() - t0) * 1000.0
    return BatchVerificationReport(
        items=results,
        total_latency_ms=total_ms,
        counts=counts,
        ruleset_version=str(manifest["ruleset_version"]),
        ruleset_sha256=str(manifest["ruleset_sha256"]),
    )


__all__ = [
    "BatchItemResult",
    "BatchVerificationReport",
    "CustomRule",
    "MAX_BATCH_ITEMS",
    "evaluate_custom_rules",
    "load_custom_rules",
    "verify_batch",
]
