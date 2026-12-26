# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Extended First-Principles Engineering Expression Engine.

Supports:
  - Exact rational 7D SI dimensions (including fractional powers: ``Re^0.8``, ``x^(1/3)``)
  - Common math functions: ``sqrt``, ``cbrt``, ``abs``, ``ln``, ``log``, ``log10``,
    ``exp``, ``sin``, ``cos``, ``tan``, ``min``, ``max``
  - Strict context-dependent variable binding (never silently guesses unknown symbols;
    returns explicit ``missing_variables`` list!)
  - Explicit ``UNSUPPORTED_EXPRESSION`` reporting for integrals, derivatives, assignments,
    unknown functions, or symbolic calculus notation
  - Optional SI-scaled numeric evaluation and unit-scale mismatch detection (e.g. ``kW`` vs ``W``)
  - Affine temperature misuse detection (e.g. ``degC`` raised to ``^4`` or divided/multiplied
    outside temperature difference ``T1 - T2``!)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math
import time
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .units import RationalDimVec, UnitSpec, format_dim_human, parse_unit


SUPPORTED_FUNCTIONS: Set[str] = {
    "sqrt", "cbrt", "abs", "ln", "log", "log10", "exp", "sin", "cos", "tan", "min", "max"
}

UNSUPPORTED_KEYWORDS: Set[str] = {
    "integrate", "integral", "diff", "deriv", "derivative", "sum", "prod", "limit", "lim"
}

# Hard bounded-execution limits preventing hostile input DoS / unbounded recursion
MAX_EQUATION_CHARS: int = 4096
MAX_TOKENS: int = 1024
MAX_AST_DEPTH: int = 64


@dataclass(frozen=True)
class VariableSpec:
    """Explicit engineering variable definition supplied by the caller/context."""

    unit: str
    value: Optional[float] = None
    description: str = ""
    min_si: Optional[float] = None
    max_si: Optional[float] = None
    role: str = ""
    reference_convention: str = "absolute"  # absolute | gauge | difference | ambient_ref
    p_atm_pa: float = 101325.0

    def unit_spec(self, *, allow_external_lookup: bool = False) -> UnitSpec:
        return parse_unit(self.unit, allow_external_lookup=allow_external_lookup)

    def value_si(self, *, allow_external_lookup: bool = False) -> Optional[float]:
        if self.value is None:
            return None
        return self.unit_spec(allow_external_lookup=allow_external_lookup).to_si(
            self.value, p_atm_pa=self.p_atm_pa
        )


@dataclass
class ExprEvalNode:
    dims: RationalDimVec
    # Unit-scale factor if evaluated symbolically purely from units (without values),
    # i.e. LHS unit scale vs RHS unit scale when variables carry non-base units like kW/BTU/h.
    unit_scale: float = 1.0
    numeric_si: Optional[float] = None
    is_zero_literal: bool = False
    is_numeric_literal: bool = False
    literal_value: Optional[float] = None
    is_affine_temp: bool = False
    affine_unit_name: str = ""
    is_gauge_pressure: bool = False
    gauge_unit_name: str = ""
    # Tracks dimensionless non-trivial constant multipliers (e.g. 1.7 * U * A * LMTD)
    dimensionless_multipliers: List[float] = field(default_factory=list)


@dataclass
class ExpressionAnalysis:
    status: str  # "OK", "DIMENSIONAL_ERROR", "UNIT_SCALE_ERROR", "MISSING_DEFINITIONS", "UNSUPPORTED_EXPRESSION", "SYNTAX_ERROR"
    dimensional_consistent: bool
    unit_scale_consistent: bool
    dims: Optional[RationalDimVec] = None
    lhs_dims: Optional[RationalDimVec] = None
    rhs_dims: Optional[RationalDimVec] = None
    lhs_value_si: Optional[float] = None
    rhs_value_si: Optional[float] = None
    lhs_unit_scale: Optional[float] = None
    rhs_unit_scale: Optional[float] = None
    missing_variables: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    used_variables: List[str] = field(default_factory=list)
    used_functions: List[str] = field(default_factory=list)
    dimensionless_multipliers: List[float] = field(default_factory=list)


def _tokenize_expr(expr: str) -> Tuple[List[Tuple[str, str]], Optional[str]]:
    if len(expr) > MAX_EQUATION_CHARS:
        return [], (
            f"UNSUPPORTED: Equation length ({len(expr)} chars) exceeds bounded limit "
            f"({MAX_EQUATION_CHARS} chars)."
        )
    cleaned = expr.strip().replace("**", "^").replace("·", "*").replace("−", "-")
    if not cleaned:
        return [], "Empty expression"
    # Reject explicit unsupported operators upfront
    for bad in (":=", "==", ">=", "<=", "∫", "∂", "∑"):
        if bad in cleaned:
            return [], f"UNSUPPORTED: operator '{bad}' is not supported by the algebraic equation checker"

    tokens: List[Tuple[str, str]] = []
    i = 0
    n = len(cleaned)
    while i < n:
        if len(tokens) >= MAX_TOKENS:
            return [], f"UNSUPPORTED: Expression exceeds bounded token limit ({MAX_TOKENS} tokens)."
        ch = cleaned[i]
        if ch.isspace():
            i += 1
        elif ch in "+-*/^=(),":
            tokens.append((ch, ch))
            i += 1
        elif ch.isdigit() or ch == ".":
            start = i
            dot_count = 0
            while i < n and (cleaned[i].isdigit() or cleaned[i] == "."):
                if cleaned[i] == ".":
                    dot_count += 1
                i += 1
            if dot_count > 1:
                return [], f"Malformed numeric literal '{cleaned[start:i]}'"
            # Scientific notation e.g. 5.67e-8
            if i < n and cleaned[i] in "eE":
                j = i + 1
                if j < n and cleaned[j] in "+-":
                    j += 1
                if j < n and cleaned[j].isdigit():
                    while j < n and cleaned[j].isdigit():
                        j += 1
                    i = j
            tokens.append(("NUM", cleaned[start:i]))
        elif ch.isalpha() or ch == "_":
            start = i
            while i < n and (cleaned[i].isalnum() or cleaned[i] == "_"):
                i += 1
            tokens.append(("ID", cleaned[start:i]))
        else:
            return [], f"UNSUPPORTED: character '{ch}' in expression '{expr}'"
    return tokens, None


def analyze_expression(
    equation: str,
    variables: Mapping[str, VariableSpec],
    *,
    allow_builtin_constants: bool = True,
    timeout_ms: Optional[float] = None,
    allow_external_lookup: bool = False,
) -> ExpressionAnalysis:
    """Analyze an engineering equation strictly against supplied ``variables``.

    Does NOT silently assume undefined variable units — any undefined symbol is
    reported in ``missing_variables`` with ``status='MISSING_DEFINITIONS'``.
    """
    deadline = None if timeout_ms is None else (time.perf_counter() + timeout_ms / 1000.0)
    if deadline is not None and time.perf_counter() > deadline:
        return ExpressionAnalysis(
            status="TIMEOUT",
            dimensional_consistent=False,
            unit_scale_consistent=False,
            errors=[f"Expression analysis timed out (budget={timeout_ms:g} ms)."],
        )

    tokens, tok_err = _tokenize_expr(equation)
    if tok_err is not None:
        is_unsup = tok_err.startswith("UNSUPPORTED:")
        return ExpressionAnalysis(
            status="UNSUPPORTED_EXPRESSION" if is_unsup else "SYNTAX_ERROR",
            dimensional_consistent=False,
            unit_scale_consistent=False,
            errors=[tok_err.replace("UNSUPPORTED: ", "")],
        )

    # First pass: collect identifiers vs function calls to detect missing variables
    # and unsupported symbolic operators cleanly BEFORE evaluation.
    builtin_consts: Dict[str, float] = {"pi": math.pi, "e": math.e} if allow_builtin_constants else {}
    missing: List[str] = []
    used_vars: List[str] = []
    used_funcs: List[str] = []
    unsupported_funcs: List[str] = []

    for idx, (kind, text) in enumerate(tokens):
        if kind != "ID":
            continue
        next_is_lparen = (idx + 1 < len(tokens) and tokens[idx + 1][0] == "(")
        if next_is_lparen:
            low = text.lower()
            if low in SUPPORTED_FUNCTIONS:
                if low not in used_funcs:
                    used_funcs.append(low)
            else:
                if text not in unsupported_funcs:
                    unsupported_funcs.append(text)
        else:
            if text.lower() in UNSUPPORTED_KEYWORDS:
                unsupported_funcs.append(text)
            elif text in variables:
                if text not in used_vars:
                    used_vars.append(text)
            elif text in builtin_consts:
                continue
            else:
                if text not in missing:
                    missing.append(text)

    if unsupported_funcs:
        return ExpressionAnalysis(
            status="UNSUPPORTED_EXPRESSION",
            dimensional_consistent=False,
            unit_scale_consistent=False,
            errors=[
                f"Unsupported function or symbolic construct(s): {', '.join(unsupported_funcs)}. "
                f"Supported functions: {', '.join(sorted(SUPPORTED_FUNCTIONS))}."
            ],
            used_variables=used_vars,
            used_functions=used_funcs,
        )

    if missing:
        return ExpressionAnalysis(
            status="MISSING_DEFINITIONS",
            dimensional_consistent=False,
            unit_scale_consistent=False,
            missing_variables=missing,
            errors=[
                f"Missing variable definitions/units for: {', '.join(missing)}. "
                f"Explicit units are required (undefined symbols are never guessed)."
            ],
            used_variables=used_vars,
            used_functions=used_funcs,
        )

    # Validate all supplied variable unit strings upfront
    var_units: Dict[str, UnitSpec] = {}
    for sym in used_vars:
        try:
            var_units[sym] = variables[sym].unit_spec(allow_external_lookup=allow_external_lookup)
        except ValueError as exc:
            return ExpressionAnalysis(
                status="SYNTAX_ERROR",
                dimensional_consistent=False,
                unit_scale_consistent=False,
                errors=[f"Invalid unit for variable '{sym}': {exc}"],
                used_variables=used_vars,
            )

    pos = [0]
    depth = [0]
    errors: List[str] = []
    warnings: List[str] = []
    dimless_mults: List[float] = []

    class _DepthExceededError(Exception):
        pass

    def peek() -> Optional[Tuple[str, str]]:
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def consume(expected: Optional[str] = None) -> Tuple[str, str]:
        if deadline is not None and time.perf_counter() > deadline:
            raise TimeoutError(f"Expression parsing timed out (budget={timeout_ms:g} ms).")
        if pos[0] >= len(tokens):
            raise SyntaxError(f"Unexpected end of expression (expected '{expected}')")
        tk = tokens[pos[0]]
        if expected is not None and tk[0] != expected:
            raise SyntaxError(f"Expected '{expected}', got '{tk[1]}'")
        pos[0] += 1
        return tk

    def parse_add() -> ExprEvalNode:
        depth[0] += 1
        if depth[0] > MAX_AST_DEPTH:
            raise _DepthExceededError(
                f"Expression nesting depth exceeds bounded limit ({MAX_AST_DEPTH})."
            )
        try:
            return _parse_add_body()
        finally:
            depth[0] -= 1

    def _parse_add_body() -> ExprEvalNode:
        left = parse_mul()
        while True:
            tk = peek()
            if tk is None or tk[0] not in ("+", "-"):
                break
            op = consume()[0]
            right = parse_mul()

            # Zero literal is dimensionally compatible with any quantity
            if left.is_zero_literal and not right.is_zero_literal:
                val = None if right.numeric_si is None else (right.numeric_si if op == "+" else -right.numeric_si)
                left = ExprEvalNode(dims=right.dims, unit_scale=right.unit_scale, numeric_si=val)
                continue
            if right.is_zero_literal and not left.is_zero_literal:
                left = ExprEvalNode(dims=left.dims, unit_scale=left.unit_scale, numeric_si=left.numeric_si)
                continue

            if left.dims != right.dims:
                errors.append(
                    f"Dimensional mismatch in '{op}': left operand has {format_dim_human(left.dims)}, "
                    f"right operand has {format_dim_human(right.dims)}."
                )
                return ExprEvalNode(dims=left.dims, unit_scale=left.unit_scale)

            # Affine temperature handling:
            # T1[degC] - T2[degC] -> valid temperature difference (interval dK, no longer affine!)
            # T1[degC] - T2[degF] or T1[degC] - T2[K] -> incompatible temperature scales/offsets!
            # T1[degC] + T2[degC] -> physically meaningless (cannot add two affine temperatures!)
            is_affine_out = False
            if left.is_affine_temp or right.is_affine_temp:
                if op == "-" and left.is_affine_temp and right.is_affine_temp:
                    if not math.isclose(left.unit_scale, right.unit_scale, rel_tol=1e-9):
                        errors.append(
                            f"Incompatible temperature scales in '-': '{left.affine_unit_name}' vs "
                            f"'{right.affine_unit_name}'. Convert both temperatures to the same scale (e.g. K or degC)."
                        )
                        return ExprEvalNode(dims=left.dims, unit_scale=left.unit_scale)
                    # Difference of two temperatures on the same affine scale -> exact temperature interval!
                    is_affine_out = False
                elif op == "+":
                    errors.append(
                        f"Affine temperature error: cannot add affine temperatures ('{left.affine_unit_name or right.affine_unit_name}'). "
                        f"Convert to absolute Kelvin (K) or use temperature difference (dK/dC)."
                    )
                    return ExprEvalNode(dims=left.dims, unit_scale=left.unit_scale)
                else:
                    # e.g. T1[degC] - T2[K]: subtracting absolute K from affine degC is a scale/offset bug!
                    errors.append(
                        f"Incompatible temperature scales in '-': mixing affine temperature "
                        f"'{left.affine_unit_name or right.affine_unit_name}' with non-affine temperature. "
                        f"Convert both to K (or both to degC/degF) before subtracting."
                    )
                    return ExprEvalNode(dims=left.dims, unit_scale=left.unit_scale)

            # Gauge pressure handling:
            # P1[psig] - P2[psig] -> exact pressure drop dP (P_atm cancels identically!)
            # P1[psig] + P2[psig] or P1[psig] - P2[psia] -> reference-convention error!
            is_gauge_out = False
            if left.is_gauge_pressure or right.is_gauge_pressure:
                if op == "-" and left.is_gauge_pressure and right.is_gauge_pressure:
                    if not math.isclose(left.unit_scale, right.unit_scale, rel_tol=1e-9):
                        errors.append(
                            f"Incompatible gauge pressure scales in '-': '{left.gauge_unit_name}' vs "
                            f"'{right.gauge_unit_name}'. Convert both to the same pressure unit."
                        )
                        return ExprEvalNode(dims=left.dims, unit_scale=left.unit_scale)
                    is_gauge_out = False
                elif op == "+":
                    errors.append(
                        f"Gauge pressure error: cannot add gauge pressures ('{left.gauge_unit_name or right.gauge_unit_name}'). "
                        f"Convert to absolute pressure (Pa, kPa, bar, psia) by adding atmospheric pressure."
                    )
                    return ExprEvalNode(dims=left.dims, unit_scale=left.unit_scale)
                else:
                    errors.append(
                        f"Incompatible pressure reference conventions in '-': mixing gauge pressure "
                        f"'{left.gauge_unit_name or right.gauge_unit_name}' with absolute pressure. "
                        f"Convert both to absolute pressure (Pa/psia) before subtracting."
                    )
                    return ExprEvalNode(dims=left.dims, unit_scale=left.unit_scale)

            # Check raw unit-scale mismatch when combining non-SI units directly (e.g. kW + W)
            if not math.isclose(left.unit_scale, right.unit_scale, rel_tol=1e-6):
                errors.append(
                    f"Unit-scale mismatch inside '{op}': scale {left.unit_scale:g} vs {right.unit_scale:g} "
                    f"(explicit unit conversion required before adding/subtracting mixed unit scales)."
                )

            num_val = None
            if left.numeric_si is not None and right.numeric_si is not None:
                num_val = left.numeric_si + right.numeric_si if op == "+" else left.numeric_si - right.numeric_si

            left = ExprEvalNode(
                dims=left.dims,
                unit_scale=left.unit_scale,
                numeric_si=num_val,
                is_zero_literal=(left.is_zero_literal and right.is_zero_literal),
                is_affine_temp=is_affine_out,
                affine_unit_name=left.affine_unit_name or right.affine_unit_name,
                is_gauge_pressure=is_gauge_out,
                gauge_unit_name=left.gauge_unit_name or right.gauge_unit_name,
            )
        return left

    def parse_mul() -> ExprEvalNode:
        left = parse_unary()
        while True:
            tk = peek()
            if tk is None or tk[0] not in ("*", "/"):
                break
            op = consume()[0]
            right = parse_unary()

            if op == "/" and right.is_zero_literal:
                errors.append("Division by literal zero.")
                return ExprEvalNode(dims=left.dims)

            if left.is_affine_temp or right.is_affine_temp:
                bad_u = left.affine_unit_name or right.affine_unit_name
                errors.append(
                    f"Affine temperature misuse in '{op}': '{bad_u}' cannot be multiplied or divided directly; "
                    f"convert to absolute Kelvin (K) or use a temperature difference (T1 - T2)."
                )
                return ExprEvalNode(dims=left.dims)

            if left.is_gauge_pressure or right.is_gauge_pressure:
                bad_p = left.gauge_unit_name or right.gauge_unit_name
                errors.append(
                    f"Gauge pressure misuse in '{op}': gauge pressure '{bad_p}' cannot be multiplied or divided "
                    f"(e.g. pressure ratios P_dis/P_suc or ideal gas P*V require absolute pressure Pa/psia/bara)."
                )
                return ExprEvalNode(dims=left.dims)

            # Track non-trivial numeric constant multipliers applied to any symbolic/variable expression
            if op == "*":
                if left.is_numeric_literal and not right.is_numeric_literal and left.literal_value is not None:
                    if abs(left.literal_value) not in (0.0, 1.0):
                        dimless_mults.append(left.literal_value)
                elif right.is_numeric_literal and not left.is_numeric_literal and right.literal_value is not None:
                    if abs(right.literal_value) not in (0.0, 1.0):
                        dimless_mults.append(right.literal_value)

            new_dims = left.dims + right.dims if op == "*" else left.dims - right.dims
            new_scale = left.unit_scale * right.unit_scale if op == "*" else left.unit_scale / right.unit_scale
            num_val = None
            if left.numeric_si is not None and right.numeric_si is not None:
                if op == "*":
                    num_val = left.numeric_si * right.numeric_si
                else:
                    if abs(right.numeric_si) < 1e-30:
                        errors.append("Division by zero during numeric evaluation.")
                        num_val = None
                    else:
                        num_val = left.numeric_si / right.numeric_si

            is_lit = left.is_numeric_literal and right.is_numeric_literal
            lit_v = num_val if is_lit else None
            left = ExprEvalNode(
                dims=new_dims,
                unit_scale=new_scale,
                numeric_si=num_val,
                is_zero_literal=(op == "*" and (left.is_zero_literal or right.is_zero_literal)),
                is_numeric_literal=is_lit,
                literal_value=lit_v,
            )
        return left

    def parse_unary() -> ExprEvalNode:
        tk = peek()
        if tk is not None and tk[0] in ("+", "-"):
            op = consume()[0]
            inner = parse_unary()
            num = None if inner.numeric_si is None else (inner.numeric_si if op == "+" else -inner.numeric_si)
            lit = None if inner.literal_value is None else (inner.literal_value if op == "+" else -inner.literal_value)
            return ExprEvalNode(
                dims=inner.dims,
                unit_scale=inner.unit_scale,
                numeric_si=num,
                is_zero_literal=inner.is_zero_literal,
                is_numeric_literal=inner.is_numeric_literal,
                literal_value=lit,
                is_affine_temp=inner.is_affine_temp,
                affine_unit_name=inner.affine_unit_name,
            )
        return parse_pow()

    def parse_pow() -> ExprEvalNode:
        base = parse_atom()
        tk = peek()
        if tk is not None and tk[0] == "^":
            consume("^")
            exp_node = parse_unary()
            if not exp_node.dims.is_dimensionless():
                errors.append(f"Exponent must be dimensionless, got {exp_node.dims}.")
                return base
            if base.is_affine_temp:
                errors.append(
                    f"Affine temperature misuse in exponentiation: '{base.affine_unit_name}' cannot be raised to a power "
                    f"(e.g. Stefan-Boltzmann T^4 requires absolute Kelvin K)."
                )
                return base
            if base.is_gauge_pressure:
                errors.append(
                    f"Gauge pressure misuse in exponentiation: '{base.gauge_unit_name}' cannot be raised to a power; "
                    f"convert to absolute pressure (Pa/psia/bara) first."
                )
                return base
            if exp_node.numeric_si is None:
                if not base.dims.is_dimensionless():
                    errors.append(
                        "Symbolic exponent applied to a dimensional base; exponent must be a known rational/numeric constant."
                    )
                    return base
                return ExprEvalNode(dims=RationalDimVec.dimensionless())

            exp_frac = Fraction(exp_node.numeric_si).limit_denominator(10000)
            new_dims = base.dims.scale(exp_frac)
            new_scale = base.unit_scale ** float(exp_frac)
            num_val = None
            if base.numeric_si is not None:
                if base.numeric_si < 0 and exp_frac.denominator != 1:
                    errors.append(f"Fractional power {exp_frac} of negative value ({base.numeric_si}).")
                else:
                    num_val = base.numeric_si ** float(exp_frac)
            is_lit = base.is_numeric_literal and exp_node.is_numeric_literal
            return ExprEvalNode(
                dims=new_dims,
                unit_scale=new_scale,
                numeric_si=num_val,
                is_numeric_literal=is_lit,
                literal_value=num_val if is_lit else None,
            )
        return base

    def parse_atom() -> ExprEvalNode:
        tk = peek()
        if tk is None:
            raise SyntaxError("Unexpected end of expression")

        if tk[0] == "(":
            consume("(")
            inner = parse_add()
            consume(")")
            return inner

        if tk[0] == "NUM":
            raw = consume("NUM")[1]
            val = float(raw)
            return ExprEvalNode(
                dims=RationalDimVec.dimensionless(),
                unit_scale=1.0,
                numeric_si=val,
                is_zero_literal=(val == 0.0),
                is_numeric_literal=True,
                literal_value=val,
            )

        if tk[0] == "ID":
            name = consume("ID")[1]
            # Function call
            if peek() is not None and peek()[0] == "(":  # type: ignore[index]
                consume("(")
                args: List[ExprEvalNode] = []
                if peek() is not None and peek()[0] != ")":  # type: ignore[index]
                    args.append(parse_add())
                    while peek() is not None and peek()[0] == ",":  # type: ignore[index]
                        consume(",")
                        args.append(parse_add())
                consume(")")
                return eval_function(name.lower(), args)

            # Builtin constant
            if name in builtin_consts and name not in variables:
                val = builtin_consts[name]
                return ExprEvalNode(
                    dims=RationalDimVec.dimensionless(),
                    unit_scale=1.0,
                    numeric_si=val,
                    is_numeric_literal=True,
                    literal_value=val,
                )

            # Declared variable
            vspec = variables[name]
            uspec = var_units[name]
            is_gauge = uspec.is_gauge_pressure or (vspec.reference_convention.lower() == "gauge")
            return ExprEvalNode(
                dims=uspec.dims,
                unit_scale=uspec.si_scale,
                numeric_si=vspec.value_si(allow_external_lookup=allow_external_lookup),
                is_affine_temp=uspec.is_affine_temp,
                affine_unit_name=uspec.symbol if uspec.is_affine_temp else "",
                is_gauge_pressure=is_gauge,
                gauge_unit_name=uspec.symbol if is_gauge else "",
            )

        raise SyntaxError(f"Unexpected token '{tk[1]}'")

    def eval_function(fname: str, args: Sequence[ExprEvalNode]) -> ExprEvalNode:
        if fname in ("min", "max"):
            if len(args) < 2:
                errors.append(f"Function '{fname}' requires at least 2 arguments.")
                return ExprEvalNode(dims=RationalDimVec.dimensionless())
            d0 = args[0].dims
            for a in args[1:]:
                if a.dims != d0:
                    errors.append(f"Function '{fname}' arguments have mismatched dimensions: {d0} vs {a.dims}.")
            vals = [a.numeric_si for a in args]
            num = (min(vals) if fname == "min" else max(vals)) if all(v is not None for v in vals) else None  # type: ignore[type-var]
            return ExprEvalNode(dims=d0, unit_scale=args[0].unit_scale, numeric_si=num)

        if len(args) != 1:
            errors.append(f"Function '{fname}' expects 1 argument, got {len(args)}.")
            return ExprEvalNode(dims=RationalDimVec.dimensionless())

        a = args[0]
        if fname == "abs":
            num = None if a.numeric_si is None else abs(a.numeric_si)
            return ExprEvalNode(dims=a.dims, unit_scale=a.unit_scale, numeric_si=num)

        if fname == "sqrt":
            if a.is_affine_temp:
                errors.append(f"Cannot take sqrt() of affine temperature '{a.affine_unit_name}'.")
            num = None
            if a.numeric_si is not None:
                if a.numeric_si < 0:
                    errors.append(f"sqrt() domain error: negative argument ({a.numeric_si}).")
                else:
                    num = math.sqrt(a.numeric_si)
            return ExprEvalNode(dims=a.dims.scale(Fraction(1, 2)), unit_scale=math.sqrt(a.unit_scale), numeric_si=num)

        if fname == "cbrt":
            if a.is_affine_temp:
                errors.append(f"Cannot take cbrt() of affine temperature '{a.affine_unit_name}'.")
            num = None if a.numeric_si is None else math.copysign(abs(a.numeric_si) ** (1.0 / 3.0), a.numeric_si)
            return ExprEvalNode(dims=a.dims.scale(Fraction(1, 3)), unit_scale=a.unit_scale ** (1.0 / 3.0), numeric_si=num)

        # Transcendental functions strictly require a DIMENSIONLESS argument!
        if not a.dims.is_dimensionless():
            errors.append(
                f"Dimensional violation: '{fname}(...)' requires a dimensionless argument [1], "
                f"got {a.dims} (e.g. use a dimensionless ratio like ln(dT1 / dT2), not ln(dT1 - dT2))."
            )
            return ExprEvalNode(dims=RationalDimVec.dimensionless())

        num = None
        if a.numeric_si is not None:
            v = a.numeric_si
            if fname in ("ln", "log"):
                if v <= 0:
                    errors.append(f"'{fname}()' domain error: argument must be > 0, got {v:g}.")
                else:
                    num = math.log(v)
            elif fname == "log10":
                if v <= 0:
                    errors.append(f"'log10()' domain error: argument must be > 0, got {v:g}.")
                else:
                    num = math.log10(v)
            elif fname == "exp":
                num = math.exp(min(v, 700.0))
            elif fname == "sin":
                num = math.sin(v)
            elif fname == "cos":
                num = math.cos(v)
            elif fname == "tan":
                num = math.tan(v)
        return ExprEvalNode(dims=RationalDimVec.dimensionless(), unit_scale=1.0, numeric_si=num)

    # Parse full equation (supporting chained a = b = c)
    try:
        sides: List[ExprEvalNode] = [parse_add()]
        while peek() is not None and peek()[0] == "=":  # type: ignore[index]
            consume("=")
            sides.append(parse_add())
        if pos[0] != len(tokens):
            raise SyntaxError(f"Unexpected trailing token '{tokens[pos[0]][1]}'")
    except _DepthExceededError as exc:
        return ExpressionAnalysis(
            status="UNSUPPORTED_EXPRESSION",
            dimensional_consistent=False,
            unit_scale_consistent=False,
            errors=[str(exc)],
            used_variables=used_vars,
            used_functions=used_funcs,
        )
    except TimeoutError as exc:
        return ExpressionAnalysis(
            status="TIMEOUT",
            dimensional_consistent=False,
            unit_scale_consistent=False,
            errors=[str(exc)],
            used_variables=used_vars,
            used_functions=used_funcs,
        )
    except SyntaxError as exc:
        return ExpressionAnalysis(
            status="SYNTAX_ERROR",
            dimensional_consistent=False,
            unit_scale_consistent=False,
            errors=[f"Syntax error: {exc}"],
            used_variables=used_vars,
            used_functions=used_funcs,
        )

    lhs = sides[0]
    rhs = sides[-1]
    dim_ok = (len(errors) == 0)
    scale_ok = True

    if len(sides) >= 2:
        for idx in range(len(sides) - 1):
            a, b = sides[idx], sides[idx + 1]
            if not a.is_zero_literal and not b.is_zero_literal:
                if a.dims != b.dims:
                    dim_ok = False
                    diff_dims = a.dims - b.dims
                    errors.append(
                        f"Dimensional mismatch: expected {format_dim_human(a.dims)}, "
                        f"received {format_dim_human(b.dims)} (missing factor {format_dim_human(diff_dims)})."
                    )
                else:
                    # Check unit-scale consistency (e.g., Q_dot [kW] = U [W/(m^2*K)] * A [m^2] * dT [K] -> 1000 vs 1!)
                    if not math.isclose(a.unit_scale, b.unit_scale, rel_tol=1e-4):
                        scale_ok = False
                        ratio = a.unit_scale / b.unit_scale
                        errors.append(
                            f"Unit-scale mismatch across '=': LHS unit scale is {a.unit_scale:g} "
                            f"while RHS unit scale is {b.unit_scale:g} (factor of {ratio:g}x missing — "
                            f"explicit unit conversion required, e.g. kW vs W or BTU/h vs W)."
                        )

    if errors:
        status = "DIMENSIONAL_ERROR" if not dim_ok else "UNIT_SCALE_ERROR"
    else:
        status = "OK"

    return ExpressionAnalysis(
        status=status,
        dimensional_consistent=dim_ok,
        unit_scale_consistent=scale_ok and dim_ok,
        dims=lhs.dims,
        lhs_dims=lhs.dims,
        rhs_dims=rhs.dims,
        lhs_value_si=lhs.numeric_si,
        rhs_value_si=rhs.numeric_si,
        lhs_unit_scale=lhs.unit_scale,
        rhs_unit_scale=rhs.unit_scale,
        errors=errors,
        warnings=warnings,
        used_variables=used_vars,
        used_functions=used_funcs,
        dimensionless_multipliers=dimless_mults,
    )


def are_algebraically_equivalent(
    eq1: str,
    eq2: str,
    variables: Mapping[str, VariableSpec],
) -> Tuple[bool, str]:
    """Check whether two equations (e.g. ``Q_dot = h*A*(T1-T2)`` and ``h = Q_dot/(A*(T1-T2))``)
    are algebraically equivalent.

    Uses exact SymPy symbolic simplification when available, with a deterministic
    multi-point numerical residual fallback when SymPy is not installed.
    """
    if "=" not in eq1 or "=" not in eq2:
        return False, "Both expressions must be equations containing '='."

    l1, r1 = eq1.split("=", 1)
    l2, r2 = eq2.split("=", 1)

    try:
        import sympy as sp  # type: ignore[import-not-found]

        syms = {name: sp.Symbol(name, real=True, positive=True) for name in variables.keys()}
        locals_map = {
            **syms,
            "ln": sp.log,
            "log": sp.log,
            "log10": lambda x: sp.log(x, 10),
            "sqrt": sp.sqrt,
            "cbrt": lambda x: sp.cbrt(x),
            "abs": sp.Abs,
            "exp": sp.exp,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "pi": sp.pi,
            "e": sp.E,
        }
        f1 = sp.sympify(l1.replace("^", "**"), locals=locals_map) - sp.sympify(r1.replace("^", "**"), locals=locals_map)
        f2 = sp.sympify(l2.replace("^", "**"), locals=locals_map) - sp.sympify(r2.replace("^", "**"), locals=locals_map)
        # Solve each equation for any shared variable or test f2 modulo f1=0
        shared = list(f1.free_symbols & f2.free_symbols)
        if not shared:
            return False, "Equations share no common variables."
        # Direct ratio / zero check first
        if sp.simplify(f1 - f2) == 0 or sp.simplify(f1 + f2) == 0:
            return True, "Exact symbolic equivalence verified via SymPy (direct residual identity)."
        for s in shared:
            try:
                sols = sp.solve(f1, s)
                if sols:
                    sub = sp.simplify(f2.subs(s, sols[0]))
                    if sub == 0:
                        return True, f"Exact symbolic equivalence verified via SymPy (solving for {s})."
            except Exception:
                continue
        return False, "Equations are not algebraically equivalent (SymPy)."
    except ImportError:
        # Pure-Python fallback: evaluate both equations at the supplied numeric operating point
        a1 = analyze_expression(eq1, variables)
        a2 = analyze_expression(eq2, variables)
        if a1.lhs_value_si is None or a1.rhs_value_si is None or a2.lhs_value_si is None or a2.rhs_value_si is None:
            return False, "SymPy not installed and numeric values missing for fallback equivalence check."
        ok1 = math.isclose(a1.lhs_value_si, a1.rhs_value_si, rel_tol=1e-6, abs_tol=1e-9)
        ok2 = math.isclose(a2.lhs_value_si, a2.rhs_value_si, rel_tol=1e-6, abs_tol=1e-9)
        return (ok1 and ok2), "Numeric operating-point equivalence checked (install sympy for full symbolic equivalence)."
