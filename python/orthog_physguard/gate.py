# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Repository, Source-Code, LaTeX & Markdown Physics Gate, SARIF 2.1.0 & Coupled Chain Verifier.

Turns Orthog-PhysGuard into an enforceable CI, pre-commit, and AI-agent gate
across Python (``.py``), MATLAB (``.m``), C/C++/JS/TS, LaTeX (``.tex``),
Markdown (``.md``), and ``.physguard.json`` manifests.

Inline annotation syntax (language-agnostic):
    # physguard: domain=thermo_hvac law=newton_cooling vars={Q_dot:W, h_conv:W/(m^2*K), A_area:m^2, T1:K, T2:K}
    Q_dot = h_conv * A_area * (T1 - T2)

    % physguard: domain=mechanics_structures vars={M_wall:N*m=8000, F_tip:N=4000, L_beam:m=2.0}
    \\begin{equation}
      M_{\\text{wall}} = F_{\\text{tip}} \\cdot L_{\\text{beam}}
    \\end{equation}

    <!-- physguard: domain=fluid_systems law=bernoulli_steady vars={...} -->
    `P_1 + 0.5*rho*v_1^2 + rho*g*z_1 = P_2 + 0.5*rho*v_2^2 + rho*g*z_2`

Also supports full JSON specs after ``physguard:`` for role_bindings and
role_slot_constraints:
    # physguard: {"domain":"mechanics_structures","variables":{...},"role_bindings":[...],"role_slot_constraints":[...]}
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .batch import CustomRule, load_custom_rules
from .expr_engine import VariableSpec, analyze_expression
from .role_binding import OrthogonalStructureStore, RoleSlotConstraint
from .units import parse_unit
from .verifier import VerificationReport, verify_engineering_answer

SKIP_DIRS = frozenset({
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", ".venv", "venv", "build", "dist", ".tox",
})
SCANNABLE_SUFFIXES = frozenset({
    ".py", ".m", ".c", ".cc", ".cpp", ".cxx", ".h", ".hpp",
    ".js", ".ts", ".jsx", ".tsx", ".md", ".markdown", ".tex", ".rst", ".txt",
})


# ---------------------------------------------------------------------------
# First-Principles LaTeX-to-Algebraic Equation Normalizer
# ---------------------------------------------------------------------------

def _find_matching_brace(text: str, open_idx: int) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def _replace_latex_binary(text: str, cmd: str, template: str) -> str:
    """Replace binary LaTeX command like \\frac{A}{B} safely with balanced braces."""
    out = text
    while True:
        idx = out.find(cmd)
        if idx < 0:
            break
        pos = idx + len(cmd)
        while pos < len(out) and out[pos].isspace():
            pos += 1
        if pos >= len(out) or out[pos] != "{":
            break
        end1 = _find_matching_brace(out, pos)
        if end1 < 0:
            break
        arg1 = out[pos + 1 : end1]
        pos2 = end1 + 1
        while pos2 < len(out) and out[pos2].isspace():
            pos2 += 1
        if pos2 >= len(out) or out[pos2] != "{":
            break
        end2 = _find_matching_brace(out, pos2)
        if end2 < 0:
            break
        arg2 = out[pos2 + 1 : end2]
        out = out[:idx] + template.format(a=arg1, b=arg2) + out[end2 + 1 :]
    return out


def _replace_latex_unary(text: str, cmd: str, fn_name: str) -> str:
    out = text
    while True:
        idx = out.find(cmd)
        if idx < 0:
            break
        pos = idx + len(cmd)
        while pos < len(out) and out[pos].isspace():
            pos += 1
        if pos >= len(out) or out[pos] != "{":
            break
        end = _find_matching_brace(out, pos)
        if end < 0:
            break
        inner = out[pos + 1 : end]
        out = out[:idx] + f"{fn_name}({inner})" + out[end + 1 :]
    return out


def latex_to_algebraic(expr: str) -> str:
    """Convert standard engineering LaTeX equation syntax to Orthog-PhysGuard ASCII algebra.

    Preserves unsupported calculus/summation operators (``\\int``, ``\\partial``,
    ``\\sum``, ``\\prod``, ``\\lim``) so downstream verification refuses them
    honestly as ``UNSUPPORTED_EXPRESSION`` rather than stripping them silently.
    """
    s = expr.strip()
    # Strip enclosing math delimiters
    for delim in ("$$", "$"):
        if s.startswith(delim) and s.endswith(delim) and len(s) >= 2 * len(delim):
            s = s[len(delim) : -len(delim)].strip()
    if s.startswith(r"\[") and s.endswith(r"\]"):
        s = s[2:-2].strip()
    if s.startswith(r"\(") and s.endswith(r"\)"):
        s = s[2:-2].strip()
    # Strip equation labels/punctuation
    s = re.sub(r"\\label\{[^}]*\}", "", s)
    s = re.sub(r"[,.;]\s*$", "", s.strip())

    # Preserve unsupported calculus tokens explicitly as unsupported keywords
    for tok, kw in (
        (r"\int", "integrate"),
        (r"\oint", "integrate"),
        (r"\partial", "diff"),
        (r"\sum", "sum"),
        (r"\prod", "prod"),
        (r"\lim", "limit"),
    ):
        s = re.sub(re.escape(tok) + r"(?![A-Za-z])", f" {kw} ", s)

    # Formatting noise
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace("·", "*").replace("−", "-")
    s = re.sub(r"\\(?:quad|qquad|,|;|!|:)\b", " ", s)

    # \tfrac / \dfrac / \frac and \sqrt
    for cmd in (r"\dfrac", r"\tfrac", r"\frac"):
        s = _replace_latex_binary(s, cmd, "(({a})/({b}))")
    s = _replace_latex_unary(s, r"\sqrt", "sqrt")

    # \dot{Q} -> Q_dot
    s = re.sub(r"\\dot\{([A-Za-z][A-Za-z0-9_]*)\}", r"\1_dot", s)
    # \Delta T -> dT, \Delta{T} -> dT
    s = re.sub(r"\\Delta\s*\{?([A-Za-z][A-Za-z0-9_]*)\}?", r"d\1", s)
    # Unwrap \text{...}, \mathrm{...}, \operatorname{...}
    for wrap in (r"\text", r"\mathrm", r"\mathit", r"\mathbf", r"\operatorname"):
        while wrap + "{" in s:
            idx = s.find(wrap + "{")
            end = _find_matching_brace(s, idx + len(wrap))
            if end < 0:
                break
            s = s[:idx] + s[idx + len(wrap) + 1 : end] + s[end + 1 :]

    # Standard functions and Greek symbols (use (?![A-Za-z]) instead of \b so \sigma_{b} / \sigma_b matches!)
    for fn in ("ln", "log", "exp", "sin", "cos", "tan"):
        s = re.sub(rf"\\{fn}(?![A-Za-z])", fn, s)
    for greek in (
        "pi", "rho", "sigma", "eta", "omega", "alpha", "beta", "gamma",
        "delta", "eps", "varepsilon", "mu", "nu", "tau", "zeta", "theta", "lambda", "phi",
    ):
        repl = "eps" if greek == "varepsilon" else greek
        s = re.sub(rf"\\{greek}(?![A-Za-z])", repl, s)

    # Normalize subscripts: M_{wall} -> M_wall, sigma_{b} -> sigma_b, T_{1} -> T_1
    s = re.sub(r"([A-Za-z0-9_]+)_\{([A-Za-z0-9_]+)\}", r"\1_\2", s)
    # Normalize braced exponents: x^{2} -> x^2, T^{4} -> T^4, x^{1/2} -> x^(1/2)
    while "^{" in s:
        idx = s.find("^{")
        end = _find_matching_brace(s, idx + 1)
        if end < 0:
            break
        inner = s[idx + 2 : end].strip()
        if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", inner):
            s = s[:idx] + f"^{inner}" + s[end + 1 :]
        else:
            s = s[:idx] + f"^({inner})" + s[end + 1 :]

    s = re.sub(r"\s+", " ", s).strip()
    return s


# ---------------------------------------------------------------------------
# Inline Annotation Parser & Document/Code Scanner
# ---------------------------------------------------------------------------

_MARKER_RE = re.compile(
    r"(?:^|\s)(?:#|%|//|<!--)\s*physguard\s*:\s*(.+?)(?:-->)?\s*$",
    re.IGNORECASE,
)


def _split_top_level(text: str, sep: str = ",") -> List[str]:
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    in_quote: Optional[str] = None
    for ch in text:
        if in_quote:
            buf.append(ch)
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
            buf.append(ch)
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        if ch == sep and depth == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_shorthand_vars(block: str) -> Dict[str, Any]:
    inner = block.strip()
    if inner.startswith("{") and inner.endswith("}"):
        inner = inner[1:-1].strip()
    out: Dict[str, Any] = {}
    for entry in _split_top_level(inner, ","):
        if ":" not in entry:
            continue
        sym, rhs = entry.split(":", 1)
        sym = sym.strip().strip("\"'")
        rhs = rhs.strip()
        if "=" in rhs:
            unit_part, val_part = rhs.split("=", 1)
            out[sym] = {"unit": unit_part.strip().strip("\"'"), "value": float(val_part.strip())}
        else:
            out[sym] = rhs.strip("\"'")
    return out


def _parse_directive_payload(raw_payload: str) -> Dict[str, Any]:
    """Parse either JSON (`{...}`) or compact key=value shorthand after `physguard:`."""
    p = raw_payload.strip()
    if p.startswith("{"):
        try:
            return dict(json.loads(p))
        except json.JSONDecodeError:
            # Documentation/comment templates like `{...}` or `[...]` are illustrative placeholders,
            # whereas real malformed JSON annotations must surface as syntax errors.
            if "..." in p:
                return {}
            raise

    spec: Dict[str, Any] = {}
    i = 0
    n = len(p)
    while i < n:
        while i < n and p[i].isspace():
            i += 1
        if i >= n:
            break
        k_start = i
        while i < n and (p[i].isalnum() or p[i] in "_-"):
            i += 1
        key = p[k_start:i].strip()
        while i < n and p[i].isspace():
            i += 1
        if i >= n or p[i] != "=":
            break
        i += 1
        while i < n and p[i].isspace():
            i += 1
        if i >= n:
            break
        if p[i] in "{[":
            open_ch = p[i]
            close_ch = "}" if open_ch == "{" else "]"
            depth = 0
            v_start = i
            while i < n:
                if p[i] == open_ch:
                    depth += 1
                elif p[i] == close_ch:
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            val_raw = p[v_start:i]
            if key in ("vars", "variables"):
                try:
                    spec["variables"] = json.loads(val_raw)
                except json.JSONDecodeError:
                    spec["variables"] = _parse_shorthand_vars(val_raw)
            else:
                spec[key] = json.loads(val_raw)
        elif p[i] in ('"', "'"):
            q = p[i]
            i += 1
            v_start = i
            while i < n and p[i] != q:
                i += 1
            spec[key] = p[v_start:i]
            i += 1
        else:
            v_start = i
            while i < n and not p[i].isspace():
                i += 1
            spec[key] = p[v_start:i]
    return spec


def _clean_extracted_equation(raw_line: str, suffix: str) -> str:
    s = raw_line.strip()
    # Strip markdown code backticks or list bullets
    if suffix in (".md", ".markdown", ".rst", ".txt"):
        s = re.sub(r"^[-*+]\s+", "", s)
        if s.startswith("`") and s.endswith("`") and len(s) >= 2:
            s = s.strip("`").strip()
    # Strip trailing inline comments
    if suffix == ".py":
        s = re.sub(r"\s+#.*$", "", s)
        if s.startswith("return "):
            s = s[len("return ") :].strip()
    elif suffix == ".m":
        s = re.sub(r"\s+%.*$", "", s).rstrip(";").strip()
    elif suffix in (".c", ".cc", ".cpp", ".cxx", ".h", ".hpp", ".js", ".ts", ".jsx", ".tsx"):
        s = re.sub(r"\s+//.*$", "", s).rstrip(";").strip()
        s = re.sub(r"^(?:const|let|var|double|float|auto)\s+", "", s)
    elif suffix == ".tex":
        s = re.sub(r"\s+%.*$", "", s)
    if "\\" in s or s.startswith("$") or s.startswith(r"\["):
        s = latex_to_algebraic(s)
    return s.strip()


@dataclass
class AnnotatedEquationSpec:
    file: str
    line: int
    equation: str
    variables: Dict[str, Any]
    domain: str = "thermo_hvac"
    governing_law: Optional[str] = None
    law_symbol_map: Optional[Dict[str, str]] = None
    assumptions: Dict[str, Any] = field(default_factory=dict)
    role_bindings: Optional[List[Dict[str, Any]]] = None
    role_slot_constraints: Optional[List[Dict[str, Any]]] = None
    custom_rules: Optional[List[Dict[str, Any]]] = None
    item_id: Optional[str] = None


def extract_annotated_equations(
    text: str,
    *,
    filename: str = "<memory>",
) -> List[AnnotatedEquationSpec]:
    """Extract all inline ``physguard:`` annotated equations from source code, Markdown, or LaTeX."""
    suffix = Path(filename).suffix.lower()
    if filename.endswith(".physguard.json"):
        raw = json.loads(text)
        entries = raw if isinstance(raw, list) else raw.get("equations", [])
        out: List[AnnotatedEquationSpec] = []
        for idx, e in enumerate(entries):
            out.append(
                AnnotatedEquationSpec(
                    file=filename,
                    line=int(e.get("line", idx + 1)),
                    equation=str(e["equation"]),
                    variables=dict(e.get("variables", {})),
                    domain=str(e.get("domain", "thermo_hvac")),
                    governing_law=e.get("governing_law") or e.get("law"),
                    law_symbol_map=e.get("law_symbol_map"),
                    assumptions=dict(e.get("assumptions") or {}),
                    role_bindings=e.get("role_bindings"),
                    role_slot_constraints=e.get("role_slot_constraints"),
                    custom_rules=e.get("custom_rules"),
                    item_id=e.get("id"),
                )
            )
        return out

    lines = text.splitlines()
    specs: List[AnnotatedEquationSpec] = []
    i = 0
    while i < len(lines):
        m = _MARKER_RE.search(lines[i])
        if not m:
            i += 1
            continue
        meta = _parse_directive_payload(m.group(1))
        eq = meta.get("eq") or meta.get("equation")
        eq_line = i + 1
        if not eq:
            # Scan forward for the next non-blank equation line (handles LaTeX env & fenced blocks)
            j = i + 1
            in_fence = False
            while j < len(lines):
                cand = lines[j].strip()
                if not cand:
                    j += 1
                    continue
                if cand.startswith("```"):
                    in_fence = not in_fence
                    j += 1
                    continue
                if cand.startswith(r"\begin{") or cand.startswith(r"\end{") or cand == "$$":
                    j += 1
                    continue
                if cand.startswith(("#", "%", "//", "<!--")) and not in_fence:
                    j += 1
                    continue
                eq = _clean_extracted_equation(cand, suffix)
                eq_line = j + 1
                break

        if eq:
            specs.append(
                AnnotatedEquationSpec(
                    file=filename,
                    line=eq_line,
                    equation=str(eq),
                    variables=dict(meta.get("variables") or meta.get("vars") or {}),
                    domain=str(meta.get("domain", "thermo_hvac")),
                    governing_law=meta.get("governing_law") or meta.get("law"),
                    law_symbol_map=meta.get("law_symbol_map"),
                    assumptions=dict(meta.get("assumptions") or {}),
                    role_bindings=meta.get("role_bindings"),
                    role_slot_constraints=meta.get("role_slot_constraints"),
                    custom_rules=meta.get("custom_rules"),
                    item_id=meta.get("id"),
                )
            )
        i += 1
    return specs


@dataclass
class GateFinding:
    file: str
    line: int
    item_id: str
    equation: str
    domain: str
    report: VerificationReport
    blocking: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "item_id": self.item_id,
            "equation": self.equation,
            "domain": self.domain,
            "status": self.report.status,
            "blocking": self.blocking,
            "detected_errors": list(self.report.detected_errors),
            "unverified_aspects": list(self.report.unverified_aspects),
            "checks": {k: v.to_dict() for k, v in self.report.checks.items()},
            "feedback": self.report.llm_feedback,
        }


@dataclass
class GateReport:
    findings: List[GateFinding]
    files_scanned: int
    passed: bool
    strict: bool
    counts: Dict[str, int]
    total_latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "strict": self.strict,
            "files_scanned": self.files_scanned,
            "equations_checked": len(self.findings),
            "counts": dict(self.counts),
            "total_latency_ms": round(self.total_latency_ms, 3),
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_text(self) -> str:
        verdict = "PASSED" if self.passed else "BLOCKED"
        lines = [
            f"Orthog-PhysGuard Gate: {verdict} "
            f"({len(self.findings)} equation(s) across {self.files_scanned} file(s), {self.total_latency_ms:.2f} ms)",
        ]
        for f in self.findings:
            tag = "FAIL" if f.blocking else ("PASS" if f.report.status == "VERIFIED" else "WARN")
            msg = "; ".join(f.report.detected_errors) if f.report.detected_errors else f.report.explanation
            lines.append(f"  {f.file}:{f.line}: [{tag} {f.report.status}] {f.equation} — {msg}")
        return "\n".join(lines)

    def to_markdown(self) -> str:
        verdict = "PASSED" if self.passed else "BLOCKED"
        lines = [
            f"# Orthog-PhysGuard Physics Gate — `{verdict}`",
            "",
            f"- **Files scanned:** {self.files_scanned} · **Equations checked:** {len(self.findings)} · **Latency:** `{self.total_latency_ms:.2f} ms`",
            f"- **Status counts:** `{json.dumps(self.counts)}`",
            "",
            "| Location | Domain | Equation | Status | Diagnostic |",
            "| :--- | :--- | :--- | :---: | :--- |",
        ]
        for f in self.findings:
            diag = "; ".join(f.report.detected_errors) if f.report.detected_errors else f.report.explanation
            lines.append(f"| `{f.file}:{f.line}` | `{f.domain}` | `{f.equation}` | **{f.report.status}** | {diag} |")
        return "\n".join(lines)

    def to_sarif(self, *, tool_version: Optional[str] = None) -> str:
        """Export findings in SARIF 2.1.0 format for GitHub Code Scanning / PR inline annotations."""
        if tool_version is None:
            from . import __version__
            tool_version = __version__
        results: List[Dict[str, Any]] = []
        rules_map: Dict[str, Dict[str, Any]] = {}
        for f in self.findings:
            if f.report.status == "VERIFIED":
                continue
            rule_id = f"orthog-physguard/{f.report.status.lower()}"
            if rule_id not in rules_map:
                rules_map[rule_id] = {
                    "id": rule_id,
                    "name": f.report.status,
                    "shortDescription": {"text": f"Orthog-PhysGuard physics gate check: {f.report.status}"},
                    "helpUri": "https://arecos-llc.github.io/orthogAndphysGuardLLM/",
                }
            level = "error" if f.blocking else "warning"
            detail = "; ".join(f.report.detected_errors) if f.report.detected_errors else f.report.explanation
            uri = f.file.replace("\\", "/")
            results.append({
                "ruleId": rule_id,
                "level": level,
                "message": {"text": f"[{f.domain}] `{f.equation}` -> {f.report.status}: {detail}"},
                "locations": [{
                    "physicalLocation": {
                        "artifactLocation": {"uri": uri},
                        "region": {"startLine": max(1, f.line)},
                    }
                }],
            })

        sarif = {
            "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
            "version": "2.1.0",
            "runs": [{
                "tool": {
                    "driver": {
                        "name": "Orthog-PhysGuard",
                        "version": tool_version,
                        "informationUri": "https://github.com/AReCoS-LLC/orthogAndphysGuardLLM",
                        "rules": list(rules_map.values()),
                    }
                },
                "results": results,
            }],
        }
        return json.dumps(sarif, indent=2)


def _iter_target_files(paths: Sequence[Union[str, Path]]) -> List[Path]:
    files: List[Path] = []
    seen = set()
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                files.append(p)
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if any(part in SKIP_DIRS for part in child.parts):
                    continue
                if child.is_file() and (
                    child.suffix.lower() in SCANNABLE_SUFFIXES or child.name.endswith(".physguard.json")
                ):
                    rp = child.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        files.append(child)
    return files


def _verify_spec(spec: AnnotatedEquationSpec, idx: int, strict: bool, extra_rules: Optional[Sequence[CustomRule]]) -> GateFinding:
    assumptions = dict(spec.assumptions)
    constraints: Optional[List[RoleSlotConstraint]] = None
    if spec.role_bindings:
        store = OrthogonalStructureStore()
        for b in spec.role_bindings:
            store.bind(
                str(b["component"]),
                str(b["role"]),
                str(b["symbol"]),
                str(b["unit"]),
                float(b["value_si"]) if b.get("value_si") is not None else None,
            )
        store.build_superposition()
        assumptions["orthogonal_store"] = store
    if spec.role_slot_constraints:
        constraints = []
        for c in spec.role_slot_constraints:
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
    crules = list(extra_rules or [])
    if spec.custom_rules:
        crules.extend(load_custom_rules(spec.custom_rules))

    rep = verify_engineering_answer(
        spec.equation,
        spec.variables,
        assumptions=assumptions,
        domain=spec.domain,
        custom_rules=crules or None,
        role_slot_constraints=constraints,
        governing_law=spec.governing_law,
        law_symbol_map=spec.law_symbol_map,
    )
    # Zero-numeric equations with a passing Stage 5 governing law are allowed unless strict numeric proof required
    law_passed = (
        spec.governing_law is not None
        and "governing_law" in rep.checks
        and rep.checks["governing_law"].status == "passed"
        and rep.checks["dimensions"].status == "passed"
    )
    if rep.status in ("ERROR_DETECTED", "MISSING_DEFINITIONS", "UNSUPPORTED_EXPRESSION", "TIMEOUT"):
        blocking = True
    elif rep.status == "DIMENSIONALLY_CONSISTENT_UNVERIFIED":
        blocking = strict and not law_passed
    else:
        blocking = False

    return GateFinding(
        file=spec.file,
        line=spec.line,
        item_id=spec.item_id or f"GATE-{idx + 1:03d}",
        equation=spec.equation,
        domain=spec.domain,
        report=rep,
        blocking=blocking,
    )


def verify_document_text(
    text: str,
    *,
    filename: str = "<document>",
    strict: bool = False,
    custom_rules: Optional[Sequence[CustomRule]] = None,
) -> GateReport:
    """Audit inline ``physguard:`` annotated equations inside an in-memory source/doc string."""
    t0 = time.perf_counter()
    specs = extract_annotated_equations(text, filename=filename)
    findings: List[GateFinding] = []
    counts: Dict[str, int] = {}
    for idx, spec in enumerate(specs):
        f = _verify_spec(spec, idx, strict=strict, extra_rules=custom_rules)
        counts[f.report.status] = counts.get(f.report.status, 0) + 1
        findings.append(f)
    passed = all(not f.blocking for f in findings)
    return GateReport(
        findings=findings,
        files_scanned=1,
        passed=passed,
        strict=strict,
        counts=counts,
        total_latency_ms=(time.perf_counter() - t0) * 1000.0,
    )


def run_physics_gate(
    paths: Sequence[Union[str, Path]],
    *,
    strict: bool = False,
    custom_rules: Optional[Sequence[CustomRule]] = None,
) -> GateReport:
    """Scan files or directories recursively and gate every inline ``physguard:`` equation."""
    t0 = time.perf_counter()
    files = _iter_target_files(paths)
    findings: List[GateFinding] = []
    counts: Dict[str, int] = {}
    idx = 0
    for fpath in files:
        try:
            text = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if "physguard" not in text.lower() and not fpath.name.endswith(".physguard.json"):
            continue
        specs = extract_annotated_equations(text, filename=str(fpath))
        for spec in specs:
            finding = _verify_spec(spec, idx, strict=strict, extra_rules=custom_rules)
            idx += 1
            counts[finding.report.status] = counts.get(finding.report.status, 0) + 1
            findings.append(finding)
    passed = all(not f.blocking for f in findings)
    return GateReport(
        findings=findings,
        files_scanned=len(files),
        passed=passed,
        strict=strict,
        counts=counts,
        total_latency_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# Coupled Multi-Step Derivation Chain Verifier
# ---------------------------------------------------------------------------

@dataclass
class ChainStepResult:
    step_id: str
    equation: str
    domain: str
    status: str
    propagated_symbol: Optional[str]
    propagated_value_si: Optional[float]
    blocked_by_upstream: Optional[str]
    report: VerificationReport

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "equation": self.equation,
            "domain": self.domain,
            "status": self.status,
            "propagated_symbol": self.propagated_symbol,
            "propagated_value_si": self.propagated_value_si,
            "blocked_by_upstream": self.blocked_by_upstream,
            "detected_errors": list(self.report.detected_errors),
            "checks": {k: v.to_dict() for k, v in self.report.checks.items()},
        }


@dataclass
class ChainVerificationReport:
    passed: bool
    steps: List[ChainStepResult]
    first_failed_step: Optional[str]
    propagated_values_si: Dict[str, float]
    total_latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "total_steps": len(self.steps),
            "first_failed_step": self.first_failed_step,
            "propagated_values_si": dict(self.propagated_values_si),
            "total_latency_ms": round(self.total_latency_ms, 3),
            "steps": [s.to_dict() for s in self.steps],
        }

    def to_markdown(self) -> str:
        verdict = "VERIFIED" if self.passed else f"FAILED AT `{self.first_failed_step}`"
        lines = [
            f"# Orthog-PhysGuard Coupled Chain Verification — {verdict}",
            "",
            "| Step | Domain | Equation | Status | Propagated Output | Upstream Block |",
            "| :--- | :--- | :--- | :---: | :--- | :--- |",
        ]
        for s in self.steps:
            prop = f"`{s.propagated_symbol} = {s.propagated_value_si:.6g} SI`" if (s.propagated_symbol and s.propagated_value_si is not None) else "—"
            blk = f"`{s.blocked_by_upstream}`" if s.blocked_by_upstream else "—"
            lines.append(f"| `{s.step_id}` | `{s.domain}` | `{s.equation}` | **{s.status}** | {prop} | {blk} |")
        return "\n".join(lines)


def _coerce_var_dict(raw: Mapping[str, Any]) -> Dict[str, VariableSpec]:
    out: Dict[str, VariableSpec] = {}
    for k, v in raw.items():
        if isinstance(v, VariableSpec):
            out[k] = v
        elif isinstance(v, str):
            out[k] = VariableSpec(unit=v)
        elif isinstance(v, Mapping):
            out[k] = VariableSpec(
                unit=str(v["unit"]),
                value=None if v.get("value") is None else float(v["value"]),
                description=str(v.get("description", "")),
                min_si=v.get("min_si"),
                max_si=v.get("max_si"),
                role=str(v.get("role", "")),
                reference_convention=str(v.get("reference_convention", "absolute")),
                p_atm_pa=float(v.get("p_atm_pa", 101325.0)),
            )
    return out


def verify_equation_chain(
    steps: Sequence[Mapping[str, Any]],
    *,
    shared_variables: Optional[Mapping[str, Any]] = None,
    default_domain: str = "thermo_hvac",
    rel_tol: float = 1e-3,
) -> ChainVerificationReport:
    """Verify a coupled multi-step engineering derivation with automatic SI value propagation.

    Each step dict accepts: ``equation``, optional ``id``, ``domain``, ``variables``,
    ``assumptions``, ``governing_law``, ``law_symbol_map``, ``role_bindings``,
    ``role_slot_constraints``. When a verified step solves for a single LHS symbol
    ``y = f(...)``, its computed SI value is propagated to downstream steps that
    declare ``y`` without a numeric value — and checked for consistency if a
    downstream step supplies a conflicting numeric value.
    """
    t0 = time.perf_counter()
    shared = _coerce_var_dict(shared_variables or {})
    propagated_si: Dict[str, float] = {}
    step_results: List[ChainStepResult] = []
    first_failed: Optional[str] = None

    for idx, st in enumerate(steps):
        step_id = str(st.get("id", f"STEP-{idx + 1:02d}"))
        eq = str(st["equation"])
        dom = str(st.get("domain", default_domain))
        merged = dict(shared)
        merged.update(_coerce_var_dict(st.get("variables") or {}))

        # Propagate upstream SI values into symbols missing a numeric value, or check conflicts
        conflict_errors: List[str] = []
        for sym, up_si in propagated_si.items():
            if sym in merged:
                spec = merged[sym]
                if spec.value is None:
                    uspec = parse_unit(spec.unit)
                    merged[sym] = VariableSpec(
                        unit=spec.unit,
                        value=uspec.from_si(up_si, p_atm_pa=spec.p_atm_pa),
                        description=spec.description,
                        min_si=spec.min_si,
                        max_si=spec.max_si,
                        role=spec.role,
                        reference_convention=spec.reference_convention,
                        p_atm_pa=spec.p_atm_pa,
                    )
                else:
                    cur_si = spec.value_si()
                    if cur_si is not None:
                        scale = max(abs(up_si), abs(cur_si), 1e-12)
                        if abs(cur_si - up_si) > rel_tol * scale:
                            conflict_errors.append(
                                f"Chain handoff mismatch on '{sym}': upstream computed {up_si:.6g} SI, "
                                f"step '{step_id}' supplied {cur_si:.6g} SI."
                            )

        assumptions = dict(st.get("assumptions") or {})
        constraints = None
        if st.get("role_bindings"):
            store = OrthogonalStructureStore()
            for b in st["role_bindings"]:
                store.bind(
                    str(b["component"]), str(b["role"]), str(b["symbol"]), str(b["unit"]),
                    float(b["value_si"]) if b.get("value_si") is not None else None,
                )
            store.build_superposition()
            assumptions["orthogonal_store"] = store
        if st.get("role_slot_constraints"):
            constraints = []
            for c in st["role_slot_constraints"]:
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

        # If LHS is a single symbol without a numeric value, compute it from RHS first when RHS is evaluable
        lhs_sym: Optional[str] = None
        computed_si: Optional[float] = None
        if "=" in eq:
            lhs_txt, rhs_txt = eq.split("=", 1)
            lhs_clean = lhs_txt.strip()
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", lhs_clean) and lhs_clean in merged:
                lhs_sym = lhs_clean
                if merged[lhs_sym].value is None:
                    rhs_an = analyze_expression(rhs_txt.strip(), merged)
                    if rhs_an.status == "OK" and rhs_an.lhs_value_si is not None:
                        lhs_spec = merged[lhs_sym]
                        uspec = parse_unit(lhs_spec.unit)
                        if rhs_an.dims == uspec.dims and abs(rhs_an.lhs_unit_scale - uspec.si_scale) <= 1e-4 * max(rhs_an.lhs_unit_scale, uspec.si_scale, 1e-12):
                            computed_si = rhs_an.lhs_value_si
                            merged[lhs_sym] = VariableSpec(
                                unit=lhs_spec.unit,
                                value=uspec.from_si(computed_si, p_atm_pa=lhs_spec.p_atm_pa),
                                description=lhs_spec.description,
                                min_si=lhs_spec.min_si,
                                max_si=lhs_spec.max_si,
                                role=lhs_spec.role,
                                reference_convention=lhs_spec.reference_convention,
                                p_atm_pa=lhs_spec.p_atm_pa,
                            )

        rep = verify_engineering_answer(
            eq,
            merged,
            assumptions=assumptions,
            domain=dom,
            rel_tol=rel_tol,
            role_slot_constraints=constraints,
            governing_law=st.get("governing_law"),
            law_symbol_map=st.get("law_symbol_map"),
        )
        if conflict_errors:
            rep.detected_errors.extend(conflict_errors)
            rep.status = "ERROR_DETECTED"

        blocked_by = first_failed
        step_failed = rep.status in ("ERROR_DETECTED", "MISSING_DEFINITIONS", "UNSUPPORTED_EXPRESSION", "TIMEOUT")
        if step_failed and first_failed is None:
            first_failed = step_id

        # Record propagated output only if step succeeded cleanly and had no upstream failure
        prop_sym = None
        prop_val = None
        if not step_failed and blocked_by is None and lhs_sym is not None:
            val_si = computed_si if computed_si is not None else merged[lhs_sym].value_si()
            if val_si is not None:
                propagated_si[lhs_sym] = val_si
                shared[lhs_sym] = merged[lhs_sym]
                prop_sym = lhs_sym
                prop_val = val_si

        eff_status = "BLOCKED_UPSTREAM" if (blocked_by is not None and not step_failed) else rep.status
        step_results.append(
            ChainStepResult(
                step_id=step_id,
                equation=eq,
                domain=dom,
                status=eff_status,
                propagated_symbol=prop_sym,
                propagated_value_si=prop_val,
                blocked_by_upstream=blocked_by,
                report=rep,
            )
        )

    return ChainVerificationReport(
        passed=(first_failed is None),
        steps=step_results,
        first_failed_step=first_failed,
        propagated_values_si=propagated_si,
        total_latency_ms=(time.perf_counter() - t0) * 1000.0,
    )


__all__ = [
    "AnnotatedEquationSpec",
    "ChainStepResult",
    "ChainVerificationReport",
    "GateFinding",
    "GateReport",
    "extract_annotated_equations",
    "latex_to_algebraic",
    "run_physics_gate",
    "verify_document_text",
    "verify_equation_chain",
]
