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
import random
import time
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .units import RationalDimVec, UnitSpec, format_dim_human, parse_unit

_TEMP_DIM = RationalDimVec.from_ints(0, 0, 0, 1, 0, 0, 0)
_PRESS_DIM = RationalDimVec.from_ints(1, -1, -2, 0, 0, 0, 0)
VALID_UNIT_CONVENTIONS: Tuple[str, ...] = ("auto", "quantity", "numeric_value")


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
    numericRaw: Optional[float] = None
    is_zero_literal: bool = False
    is_numeric_literal: bool = False
    literal_value: Optional[float] = None
    is_affine_temp: bool = False
    affine_unit_name: str = ""
    # Exact affine-to-Kelvin map T_K = tempAffineScale * v_node + tempAffineOffsetK
    tempAffineScale: float = 1.0
    tempAffineOffsetK: float = 0.0
    is_gauge_pressure: bool = False
    gauge_unit_name: str = ""
    # True when a product/quotient carries an unconverted gauge-pressure factor (e.g. p_g * A)
    hasGaugeFactor: bool = False
    gaugeFactorName: str = ""
    # True when a node involves absolute temperature or a thermal state parameter (Theta != 0,
    # excluding pure temperature differences T1 - T2)
    involvesThermoTemp: bool = False
    # Tracks an implied dimensional offset (e.g. I_loop - 4) awaiting span normalization (/ 16)
    impliedLiteralDim: Optional[RationalDimVec] = None
    # Tracks dimensionless non-trivial constant multipliers (e.g. 1.7 * U * A * LMTD)
    dimensionless_multipliers: List[float] = field(default_factory=list)
    # Multiplicative numeric-literal factors of this node as a monomial: ((value, exponent), ...).
    # Mirrors exactly the literals that stripConversionLiterals removes (literal * or / non-literal),
    # with exponents propagated through '/', '^', sqrt and cbrt, so the no-value residual scale factor
    # kappa of a product-form equation equals prod(value**exponent) over the stripped literals.
    literalFactors: Tuple[Tuple[float, float], ...] = ()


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
    lhsValueRaw: Optional[float] = None
    rhsValueRaw: Optional[float] = None
    lhs_unit_scale: Optional[float] = None
    rhs_unit_scale: Optional[float] = None
    unitConventionRequested: str = "numeric_value"
    unitConventionMatched: Optional[str] = None  # "coherent_si" | "quantity" | "numeric_value" | None
    hasExplicitUserPatm: bool = False
    missing_variables: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    used_variables: List[str] = field(default_factory=list)
    used_functions: List[str] = field(default_factory=list)
    dimensionless_multipliers: List[float] = field(default_factory=list)
    # No-value numeric_value check: literals that had to be read as dimensionless physical prefactors
    # (not unit conversions) for the unit scales to balance. Reported as unverified aspects.
    unitAttributionNotes: List[str] = field(default_factory=list)


# Exhaustive subset search over the stripped literals is exact; 2**n products are cheap up to this many
# literals. Beyond it the attribution is not attempted (fail-closed: the residual stays an error).
_MAX_ATTRIBUTION_LITERALS = 20


def _attributeResidualToPrefactors(
    kappas: Sequence[float],
    literalFactors: Sequence[Tuple[float, float]],
    relTol: float,
) -> Optional[str]:
    """Explain a no-value residual scale factor kappa by physical prefactors among the equation's literals.

    ``kappas`` are kappa = (R_raw * s_LHS) / R_strip_SI at the seeded samples; ``literalFactors`` are the
    RHS literals (value, effective exponent) that the stripped evaluation removed. Each literal is either a
    unit-conversion factor or a dimensionless physical prefactor, so the unit scales balance iff
    prod_{i in P} |l_i| ** e_i == |kappa| for some subset P. Returns a description of the smallest such P,
    or None when kappa varies between samples (not a pure monomial residual) or no subset matches.
    """
    if not kappas or not literalFactors or len(literalFactors) > _MAX_ATTRIBUTION_LITERALS:
        return None
    k0 = abs(kappas[0])
    if k0 <= 0.0 or not all(math.isclose(abs(k), k0, rel_tol=relTol) for k in kappas):
        return None
    logs = [e * math.log(abs(v)) for v, e in literalFactors]
    target = math.log(k0)
    tol = math.log1p(relTol)
    best: Optional[int] = None
    n = len(literalFactors)
    for mask in range(1, 1 << n):
        acc = 0.0
        for i in range(n):
            if mask >> i & 1:
                acc += logs[i]
        if abs(acc - target) <= tol and (best is None or bin(mask).count("1") < bin(best).count("1")):
            best = mask
    if best is None:
        return None
    parts = []
    for i, (v, e) in enumerate(literalFactors):
        if best >> i & 1:
            parts.append(f"{v:g}" if e == 1.0 else f"{v:g}^{e:g}")
    return "the literal factor(s) " + ", ".join(parts) + f" (product {k0:.6g})"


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


def _isAnalyticalConstant(val: float, relTol: float = 1e-4) -> bool:
    """Return True if ``val`` is an exact integer, exact unit fraction 1/n, or pi/sqrt(2)/sqrt(3).

    No arbitrary upper bound is imposed: any exact integer (e.g. 2, 5, 32, 384) or exact
    reciprocal integer 1/n (e.g. 1/2, 1/3, 1/32) is treated as an exact analytical constant
    (verified numerically by Stage 3 whenever values are supplied, or symbolically by Stage 5).
    Non-integer empirical multipliers (e.g. 1.18, 1.25, 1.37, 1.70) return False so
    honest-boundary checks continue to report DIMENSIONALLY_CONSISTENT_UNVERIFIED.
    """
    av = abs(val)
    if av == 0.0:
        return True
    if not math.isfinite(av):
        return False
    # Exact integer (|val| >= 1, zero fractional part)
    if av >= 1.0 and math.isclose(av, round(av), rel_tol=1e-12, abs_tol=1e-12):
        return True
    # Exact unit fraction 1/n for integer n >= 2 (e.g. 1/2, 1/3, 1/9, 1/32, 1/384)
    if 0.0 < av < 1.0:
        inv = 1.0 / av
        if math.isfinite(inv) and math.isclose(inv, round(inv), rel_tol=1e-9, abs_tol=1e-9):
            return True
    exactTranscendentals = (
        math.pi, 2.0 * math.pi, 4.0 * math.pi, math.pi ** 2,
        1.0 / math.pi, 1.0 / (2.0 * math.pi), 1.0 / (4.0 * math.pi),
        math.sqrt(2.0), math.sqrt(3.0), 1.0 / math.sqrt(2.0), 1.0 / math.sqrt(3.0),
    )
    return any(math.isclose(av, c, rel_tol=relTol, abs_tol=1e-9) for c in exactTranscendentals)


def _sampleValuesForConventionCheck(
    equation: str,
    usedVars: Sequence[str],
    variables: Mapping[str, VariableSpec],
    varUnits: Mapping[str, UnitSpec],
    nSamples: int = 3,
) -> List[Dict[str, Tuple[float, float]]]:
    """Deterministically sample positive SI & raw variable values for no-value unit-convention checking.

    Returns a list of dicts mapping ``sym -> (rawValue, siValue)``, where gauge pressures
    use pure pressure difference ``rawValue * si_scale`` (never inventing p_atm).
    """
    rng = random.Random(f"orthog-physguard-unit-conv-v1:{equation}:{'|'.join(sorted(usedVars))}")
    samples: List[Dict[str, Tuple[float, float]]] = []
    for _ in range(nSamples):
        row: Dict[str, Tuple[float, float]] = {}
        # Sample distinct temperatures if multiple temperature variables appear so T1 - T2 != 0
        tempBase = rng.uniform(310.0, 340.0)
        tempStep = 0
        for sym in usedVars:
            us = varUnits[sym]
            vs = variables[sym]
            if vs.value is not None:
                rawV = float(vs.value)
                if us.is_gauge_pressure or vs.reference_convention.lower() == "gauge":
                    siV = rawV * us.si_scale
                else:
                    siV = us.to_si(rawV, p_atm_pa=vs.p_atm_pa)
                row[sym] = (rawV, siV)
                continue
            if us.dims == _TEMP_DIM:
                siV = tempBase + tempStep * rng.uniform(12.0, 28.0)
                tempStep += 1
                rawV = us.from_si(siV)
            elif us.is_gauge_pressure or vs.reference_convention.lower() == "gauge":
                siV = rng.uniform(5e4, 4e5)  # positive gauge pressure differential [Pa]
                rawV = siV / us.si_scale
            elif us.dims == _PRESS_DIM:
                siV = rng.uniform(9e4, 3e5)
                rawV = siV / us.si_scale
            else:
                lo = 0.5 if vs.min_si is None else max(vs.min_si + 0.1, 0.1)
                hi = lo * 5.0 if vs.max_si is None else min(vs.max_si, lo * 5.0)
                if hi <= lo:
                    hi = lo + 1.0
                siV = rng.uniform(lo, hi)
                rawV = us.from_si(siV)
            row[sym] = (rawV, siV)
        samples.append(row)
    return samples


def analyze_expression(
    equation: str,
    variables: Mapping[str, VariableSpec],
    *,
    allow_builtin_constants: bool = True,
    timeout_ms: Optional[float] = None,
    allow_external_lookup: bool = False,
    unit_convention: str = "numeric_value",
    rel_tol: float = 1e-3,
    abs_tol: float = 1e-9,
) -> ExpressionAnalysis:
    """Analyze an engineering equation strictly against supplied ``variables``.

    Does NOT silently assume undefined variable units — any undefined symbol is
    reported in ``missing_variables`` with ``status='MISSING_DEFINITIONS'``.

    Supports explicit unit conventions (ISO 80000-1 / BIPM SI Brochure §2.1):
      - ``"numeric_value"`` (default): variables are plain numbers in their stated units;
        literal conversion factors in the equation must match the exact unit conversions
        (catches Mars-Climate-Orbiter unscaled kW=W / mA*Ohm=V bugs while accepting
        correct real-world unit conversions like ``(I_ma/1000)^2 * R_ohm``).
      - ``"quantity"``: variables are physical quantities in coherent SI; unit choice does
        not cause a unit-scale error.
      - ``"auto"``: accepts when dimensions are consistent AND the equation holds
        under either ``quantity`` or ``numeric_value``, reporting ``unitConventionMatched``.
    """
    if unit_convention not in VALID_UNIT_CONVENTIONS:
        raise ValueError(
            f"Unsupported unit_convention '{unit_convention}'. Expected one of {VALID_UNIT_CONVENTIONS}."
        )
    deadline = None if timeout_ms is None else (time.perf_counter() + timeout_ms / 1000.0)
    if deadline is not None and time.perf_counter() > deadline:
        return ExpressionAnalysis(
            status="TIMEOUT",
            dimensional_consistent=False,
            unit_scale_consistent=False,
            unitConventionRequested=unit_convention,
            errors=[f"Expression analysis timed out (budget={timeout_ms:g} ms)."],
        )

    tokens, tok_err = _tokenize_expr(equation)
    if tok_err is not None:
        is_unsup = tok_err.startswith("UNSUPPORTED:")
        return ExpressionAnalysis(
            status="UNSUPPORTED_EXPRESSION" if is_unsup else "SYNTAX_ERROR",
            dimensional_consistent=False,
            unit_scale_consistent=False,
            unitConventionRequested=unit_convention,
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
            unitConventionRequested=unit_convention,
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
            unitConventionRequested=unit_convention,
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
                unitConventionRequested=unit_convention,
                errors=[f"Invalid unit for variable '{sym}': {exc}"],
                used_variables=used_vars,
            )

    class _DepthExceededError(Exception):
        pass

    def _runParsePass(
        valueOverrides: Optional[Mapping[str, Tuple[float, float]]] = None,
        *,
        stripConversionLiterals: bool = False,
    ) -> Tuple[List[ExprEvalNode], List[str], List[str], List[float], bool, bool]:
        pos = [0]
        depth = [0]
        passErrors: List[str] = []
        passWarnings: List[str] = []
        passMults: List[float] = []
        usedRawTempOffset = [False]
        usedExplicitPatm = [False]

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
                    valSi = None if right.numeric_si is None else (right.numeric_si if op == "+" else -right.numeric_si)
                    valRaw = None if right.numericRaw is None else (right.numericRaw if op == "+" else -right.numericRaw)
                    left = ExprEvalNode(
                        dims=right.dims,
                        unit_scale=right.unit_scale,
                        numeric_si=valSi,
                        numericRaw=valRaw,
                        is_affine_temp=right.is_affine_temp,
                        affine_unit_name=right.affine_unit_name,
                        tempAffineScale=right.tempAffineScale,
                        tempAffineOffsetK=right.tempAffineOffsetK,
                        is_gauge_pressure=right.is_gauge_pressure,
                        gauge_unit_name=right.gauge_unit_name,
                        hasGaugeFactor=right.hasGaugeFactor,
                        gaugeFactorName=right.gaugeFactorName,
                        involvesThermoTemp=right.involvesThermoTemp,
                        impliedLiteralDim=right.impliedLiteralDim,
                    )
                    continue
                if right.is_zero_literal and not left.is_zero_literal:
                    continue

                # Case A: Affine temperature +/- numeric literal (e.g. T_C + 273.15, T_F - 32, T_F + 459.67)
                # Derived from exact affine map T_K = s * v + b:
                #   v' = v + c => T_K = s * v' + (b - s * c)
                #   v' = v - c => T_K = s * v' + (b + s * c)
                if (left.is_affine_temp and right.is_numeric_literal and right.literal_value is not None) or (
                    right.is_affine_temp and left.is_numeric_literal and left.literal_value is not None and op == "+"
                ):
                    tNode = left if left.is_affine_temp else right
                    cNode = right if left.is_affine_temp else left
                    cVal = cNode.literal_value
                    assert cVal is not None
                    signedC = cVal if op == "+" else -cVal
                    bNew = tNode.tempAffineOffsetK - tNode.tempAffineScale * signedC
                    isStillAffine = abs(bNew) > 1e-4
                    numRaw = None if (left.numericRaw is None or right.numericRaw is None) else (
                        left.numericRaw + right.numericRaw if op == "+" else left.numericRaw - right.numericRaw
                    )
                    # Under quantity convention, tNode.numeric_si is already Kelvin, so adding raw offset
                    # double-shifts (correctly failing quantity mode when numeric_value conversion was written!)
                    numSi = None if (left.numeric_si is None or right.numeric_si is None) else (
                        left.numeric_si + right.numeric_si if op == "+" else left.numeric_si - right.numeric_si
                    )
                    if not isStillAffine:
                        usedRawTempOffset[0] = True
                    left = ExprEvalNode(
                        dims=_TEMP_DIM,
                        unit_scale=tNode.tempAffineScale,
                        numeric_si=numSi,
                        numericRaw=numRaw,
                        is_affine_temp=isStillAffine,
                        affine_unit_name=tNode.affine_unit_name if isStillAffine else "",
                        tempAffineScale=tNode.tempAffineScale,
                        tempAffineOffsetK=0.0 if not isStillAffine else bNew,
                        involvesThermoTemp=(not isStillAffine),
                    )
                    continue

                # Case B: Linear affine-span calibration (X +/- c) where X is dimensional and c is a
                # nonzero pure numeric literal (e.g. 4-20 mA loop: I_loop - 4, awaiting / 16).
                # If never normalized by a literal span divisor, impliedLiteralDim triggers a
                # Dimensional mismatch error before '+' with another dimensional operand or at '='.
                if (
                    left.dims != right.dims
                    and not left.dims.is_dimensionless()
                    and right.is_numeric_literal
                    and not left.is_affine_temp
                    and left.impliedLiteralDim is None
                ):
                    numSi = None if (left.numeric_si is None or right.numeric_si is None) else (
                        left.numeric_si + right.numeric_si if op == "+" else left.numeric_si - right.numeric_si
                    )
                    numRaw = None if (left.numericRaw is None or right.numericRaw is None) else (
                        left.numericRaw + right.numericRaw if op == "+" else left.numericRaw - right.numericRaw
                    )
                    left = ExprEvalNode(
                        dims=left.dims,
                        unit_scale=left.unit_scale,
                        numeric_si=numSi,
                        numericRaw=numRaw,
                        impliedLiteralDim=left.dims,
                    )
                    continue

                # Flush any unresolved impliedLiteralDim before combining two dimensional operands
                if left.impliedLiteralDim is not None:
                    passErrors.append(
                        f"Dimensional mismatch: bare numeric literal combined with "
                        f"{format_dim_human(left.impliedLiteralDim)} without a normalizing span divisor."
                    )
                    left.impliedLiteralDim = None
                if right.impliedLiteralDim is not None:
                    passErrors.append(
                        f"Dimensional mismatch: bare numeric literal combined with "
                        f"{format_dim_human(right.impliedLiteralDim)} without a normalizing span divisor."
                    )
                    right.impliedLiteralDim = None

                if left.dims != right.dims:
                    passErrors.append(
                        f"Dimensional mismatch in '{op}': left operand has {format_dim_human(left.dims)}, "
                        f"right operand has {format_dim_human(right.dims)}."
                    )
                    left = ExprEvalNode(dims=left.dims, unit_scale=left.unit_scale)
                    continue

                # Affine temperature handling between two temperature expressions:
                # T1 - T2 on the same affine scale -> exact temperature interval (no longer affine!)
                # T1 + T2 on affine scales -> physically meaningless!
                is_affine_out = False
                affScaleOut = left.tempAffineScale
                affOffsetOut = 0.0
                if left.is_affine_temp or right.is_affine_temp:
                    if op == "-" and left.is_affine_temp and right.is_affine_temp:
                        if unit_convention == "numeric_value" and not math.isclose(
                            left.unit_scale, right.unit_scale, rel_tol=1e-9
                        ):
                            passErrors.append(
                                f"Incompatible temperature scales in '-': '{left.affine_unit_name}' vs "
                                f"'{right.affine_unit_name}'. Convert both temperatures to the same scale (e.g. K or degC)."
                            )
                            left = ExprEvalNode(dims=left.dims, unit_scale=left.unit_scale)
                            continue
                        is_affine_out = False
                    elif op == "+":
                        passErrors.append(
                            f"Affine temperature error: cannot add affine temperatures ('{left.affine_unit_name or right.affine_unit_name}'). "
                            f"Convert to absolute Kelvin (K) or use temperature difference (dK/dC)."
                        )
                        left = ExprEvalNode(dims=left.dims, unit_scale=left.unit_scale)
                        continue
                    else:
                        passErrors.append(
                            f"Incompatible temperature scales in '-': mixing affine temperature "
                            f"'{left.affine_unit_name or right.affine_unit_name}' with non-affine temperature. "
                            f"Convert both to K (or both to degC/degF) before subtracting."
                        )
                        left = ExprEvalNode(dims=left.dims, unit_scale=left.unit_scale)
                        continue

                # Gauge pressure algebra (exact physics from p_g = p_abs - p_atm):
                #   1. p_g1 - p_g2 -> valid pressure difference dP (p_atm cancels identically!)
                #   2. p_g + p_abs (or p_abs + p_g) -> valid absolute pressure p_abs = p_g + p_atm!
                #   3. p_g1 + p_g2 -> invalid (double-subtracts p_atm!)
                #   4. p_g - p_abs (or p_abs - p_g) -> invalid reference-convention mix!
                is_gauge_out = False
                if left.is_gauge_pressure or right.is_gauge_pressure:
                    if op == "-" and left.is_gauge_pressure and right.is_gauge_pressure:
                        if unit_convention == "numeric_value" and not math.isclose(
                            left.unit_scale, right.unit_scale, rel_tol=1e-9
                        ):
                            passErrors.append(
                                f"Incompatible gauge pressure scales in '-': '{left.gauge_unit_name}' vs "
                                f"'{right.gauge_unit_name}'. Convert both to the same pressure unit."
                            )
                            left = ExprEvalNode(dims=left.dims, unit_scale=left.unit_scale)
                            continue
                        is_gauge_out = False
                    elif op == "+" and (left.is_gauge_pressure != right.is_gauge_pressure):
                        # p_g + p_atm (absolute) = p_abs (valid absolute pressure!)
                        is_gauge_out = False
                        usedExplicitPatm[0] = True
                    elif op == "+" and left.is_gauge_pressure and right.is_gauge_pressure:
                        passErrors.append(
                            f"Gauge pressure error: cannot add two gauge pressures ('{left.gauge_unit_name}' + '{right.gauge_unit_name}'). "
                            f"Add local atmospheric pressure (p_atm) to convert gauge pressure to absolute pressure."
                        )
                        left = ExprEvalNode(dims=left.dims, unit_scale=left.unit_scale)
                        continue
                    else:
                        passErrors.append(
                            f"Incompatible pressure reference conventions in '-': mixing gauge pressure "
                            f"'{left.gauge_unit_name or right.gauge_unit_name}' with absolute pressure. "
                            f"Use p_g + p_atm to convert gauge to absolute before subtracting."
                        )
                        left = ExprEvalNode(dims=left.dims, unit_scale=left.unit_scale)
                        continue

                numSi = None
                if left.numeric_si is not None and right.numeric_si is not None:
                    numSi = left.numeric_si + right.numeric_si if op == "+" else left.numeric_si - right.numeric_si
                numRaw = None
                if left.numericRaw is not None and right.numericRaw is not None:
                    numRaw = left.numericRaw + right.numericRaw if op == "+" else left.numericRaw - right.numericRaw

                # A difference of two temperatures (T1 - T2) is a temperature interval, NOT an absolute state T
                isTempDiff = (left.dims == _TEMP_DIM and op == "-")
                thermoTempOut = False if isTempDiff else (left.involvesThermoTemp or right.involvesThermoTemp)

                isLit = left.is_numeric_literal and right.is_numeric_literal
                litV = numRaw if isLit else None
                left = ExprEvalNode(
                    dims=left.dims,
                    unit_scale=left.unit_scale,
                    numeric_si=numSi,
                    numericRaw=numRaw,
                    is_zero_literal=(left.is_zero_literal and right.is_zero_literal),
                    is_numeric_literal=isLit,
                    literal_value=litV,
                    is_affine_temp=is_affine_out,
                    affine_unit_name=left.affine_unit_name if is_affine_out else "",
                    tempAffineScale=affScaleOut,
                    tempAffineOffsetK=affOffsetOut,
                    is_gauge_pressure=is_gauge_out,
                    gauge_unit_name=left.gauge_unit_name if is_gauge_out else "",
                    hasGaugeFactor=(left.hasGaugeFactor or right.hasGaugeFactor),
                    gaugeFactorName=left.gaugeFactorName or right.gaugeFactorName,
                    involvesThermoTemp=thermoTempOut,
                    literalFactors=(
                        left.literalFactors
                        if sorted(left.literalFactors) == sorted(right.literalFactors) else ()
                    ),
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
                    passErrors.append("Division by literal zero.")
                    left = ExprEvalNode(dims=left.dims, unit_scale=left.unit_scale)
                    continue

                # Affine temperature * or / pure numeric literal (e.g. (T_F - 32) * 5 / 9 before + 273.15)
                if left.is_affine_temp and right.is_numeric_literal and right.literal_value is not None and right.literal_value != 0.0:
                    cVal = right.literal_value
                    sNew = (left.tempAffineScale / cVal) if op == "*" else (left.tempAffineScale * cVal)
                    numSi = None if (left.numeric_si is None or right.numeric_si is None) else (
                        left.numeric_si * right.numeric_si if op == "*" else left.numeric_si / right.numeric_si
                    )
                    numRaw = None if (left.numericRaw is None or right.numericRaw is None) else (
                        left.numericRaw * right.numericRaw if op == "*" else left.numericRaw / right.numericRaw
                    )
                    left = ExprEvalNode(
                        dims=left.dims,
                        unit_scale=sNew,
                        numeric_si=numSi,
                        numericRaw=numRaw,
                        is_affine_temp=True,
                        affine_unit_name=left.affine_unit_name,
                        tempAffineScale=sNew,
                        tempAffineOffsetK=left.tempAffineOffsetK,
                    )
                    continue
                if op == "*" and right.is_affine_temp and left.is_numeric_literal and left.literal_value is not None and left.literal_value != 0.0:
                    cVal = left.literal_value
                    sNew = right.tempAffineScale / cVal
                    numSi = None if (left.numeric_si is None or right.numeric_si is None) else left.numeric_si * right.numeric_si
                    numRaw = None if (left.numericRaw is None or right.numericRaw is None) else left.numericRaw * right.numericRaw
                    left = ExprEvalNode(
                        dims=right.dims,
                        unit_scale=sNew,
                        numeric_si=numSi,
                        numericRaw=numRaw,
                        is_affine_temp=True,
                        affine_unit_name=right.affine_unit_name,
                        tempAffineScale=sNew,
                        tempAffineOffsetK=right.tempAffineOffsetK,
                    )
                    continue

                if left.is_affine_temp or right.is_affine_temp:
                    bad_u = left.affine_unit_name or right.affine_unit_name
                    passErrors.append(
                        f"Affine temperature misuse in '{op}': '{bad_u}' cannot be multiplied or divided directly; "
                        f"convert to absolute Kelvin (e.g. T + 273.15 or K) or use a temperature difference (T1 - T2)."
                    )
                    newDims = left.dims + right.dims if op == "*" else left.dims - right.dims
                    left = ExprEvalNode(dims=newDims, unit_scale=left.unit_scale)
                    continue

                # Gauge pressure multiplication / division rules from p_g = p_abs - p_atm:
                #   1. p_g * c or p_g / c (scalar literal) -> rescaled gauge pressure (valid, stays gauge)
                #   2. Pressure ratio involving gauge pressure (p_g / p, p / p_g, or gauge*X / p) -> INVALID
                #   3. Multiplying two pressures where one is gauge -> INVALID
                #   4. Gauge pressure combined with absolute temperature / thermal state (ideal gas p*V/(R*T)) -> INVALID
                #   5. Gauge pressure * non-pressure, non-thermal quantity (F = p_g*A, W = V_dot*p_g, h = p_g/(rho*g)) -> VALID!
                isGaugeOut = False
                gaugeNameOut = ""
                hasGaugeFactorOut = left.hasGaugeFactor or right.hasGaugeFactor
                gaugeFactorNameOut = left.gaugeFactorName or right.gaugeFactorName
                gaugeErr = False

                if left.is_gauge_pressure or right.is_gauge_pressure or left.hasGaugeFactor or right.hasGaugeFactor:
                    badP = (
                        left.gauge_unit_name or right.gauge_unit_name
                        or left.gaugeFactorName or right.gaugeFactorName
                    )
                    # Pure scalar literal scaling of a gauge pressure (e.g. p_tankGauge * 1000)
                    if left.is_gauge_pressure and right.is_numeric_literal and right.literal_value is not None:
                        isGaugeOut = True
                        gaugeNameOut = left.gauge_unit_name
                    elif op == "*" and right.is_gauge_pressure and left.is_numeric_literal and left.literal_value is not None:
                        isGaugeOut = True
                        gaugeNameOut = right.gauge_unit_name
                    else:
                        # Pressure ratio involving gauge pressure
                        if op == "/" and (
                            (left.is_gauge_pressure and right.dims == _PRESS_DIM)
                            or (right.is_gauge_pressure and left.dims == _PRESS_DIM)
                            or (left.hasGaugeFactor and right.dims == _PRESS_DIM)
                            or (right.hasGaugeFactor and left.dims == _PRESS_DIM)
                        ):
                            passErrors.append(
                                f"Gauge pressure misuse in '/': pressure ratio requires absolute pressures "
                                f"(add local atmospheric pressure p_atm to '{badP}' before dividing)."
                            )
                            gaugeErr = True
                        elif op == "*" and (
                            (left.is_gauge_pressure and right.dims == _PRESS_DIM)
                            or (right.is_gauge_pressure and left.dims == _PRESS_DIM)
                        ):
                            passErrors.append(
                                f"Gauge pressure misuse in '*': cannot multiply gauge pressure '{badP}' by another pressure."
                            )
                            gaugeErr = True
                        elif (
                            ((left.is_gauge_pressure or left.hasGaugeFactor) and right.involvesThermoTemp)
                            or ((right.is_gauge_pressure or right.hasGaugeFactor) and left.involvesThermoTemp)
                        ):
                            passErrors.append(
                                f"Gauge pressure misuse in thermodynamic state equation: gauge pressure '{badP}' "
                                f"cannot be used directly in ideal-gas or thermal state relations "
                                f"(add local atmospheric pressure p_atm to obtain absolute pressure)."
                            )
                            gaugeErr = True
                        elif op == "/" and right.is_gauge_pressure and left.dims.is_dimensionless():
                            passErrors.append(
                                f"Gauge pressure misuse in '/': inverting gauge pressure '{badP}' requires absolute pressure."
                            )
                            gaugeErr = True
                        else:
                            # Valid mechanical/hydraulic differential (e.g. F = p_g * A, W_dot = V_dot * p_g)
                            hasGaugeFactorOut = True
                            gaugeFactorNameOut = badP

                if gaugeErr:
                    newDims = left.dims + right.dims if op == "*" else left.dims - right.dims
                    left = ExprEvalNode(dims=newDims, unit_scale=left.unit_scale)
                    continue

                # Linear affine-span divisor absorption: (X - c1) / c2 cancels impliedLiteralDim
                impliedDimOut = left.impliedLiteralDim or right.impliedLiteralDim
                absorbedSpanDivisor = False
                if op == "/" and left.impliedLiteralDim is not None and right.is_numeric_literal and not right.is_zero_literal:
                    new_dims = left.dims - left.impliedLiteralDim
                    impliedDimOut = None
                    absorbedSpanDivisor = True
                else:
                    new_dims = left.dims + right.dims if op == "*" else left.dims - right.dims

                # Track non-trivial numeric constant multipliers applied to any symbolic/variable expression
                # (skip dimensional span divisors like / 0.016 or / 16 that absorbed an implied dimension)
                if op == "*":
                    if left.is_numeric_literal and not right.is_numeric_literal and left.literal_value is not None:
                        if abs(left.literal_value) not in (0.0, 1.0):
                            passMults.append(left.literal_value)
                    elif right.is_numeric_literal and not left.is_numeric_literal and right.literal_value is not None:
                        if abs(right.literal_value) not in (0.0, 1.0):
                            passMults.append(right.literal_value)
                elif (
                    op == "/"
                    and not absorbedSpanDivisor
                    and right.is_numeric_literal
                    and not left.is_numeric_literal
                    and right.literal_value is not None
                ):
                    if abs(right.literal_value) not in (0.0, 1.0):
                        passMults.append(1.0 / right.literal_value)

                new_scale = left.unit_scale * right.unit_scale if op == "*" else left.unit_scale / right.unit_scale
                if stripConversionLiterals:
                    lSi = 1.0 if (left.is_numeric_literal and not right.is_numeric_literal) else left.numeric_si
                    rSi = 1.0 if (right.is_numeric_literal and not left.is_numeric_literal) else right.numeric_si
                else:
                    lSi, rSi = left.numeric_si, right.numeric_si

                numSi = None
                if lSi is not None and rSi is not None:
                    if op == "*":
                        numSi = lSi * rSi
                    elif abs(rSi) < 1e-30:
                        passErrors.append("Division by zero during numeric evaluation.")
                    else:
                        numSi = lSi / rSi

                numRaw = None
                if left.numericRaw is not None and right.numericRaw is not None:
                    if op == "*":
                        numRaw = left.numericRaw * right.numericRaw
                    elif abs(right.numericRaw) < 1e-30:
                        if not any("Division by zero" in e for e in passErrors):
                            passErrors.append("Division by zero during numeric evaluation.")
                    else:
                        numRaw = left.numericRaw / right.numericRaw

                is_lit = left.is_numeric_literal and right.is_numeric_literal
                lit_v = numRaw if is_lit else None
                sgn = 1.0 if op == "*" else -1.0
                rightFactors = tuple((v, sgn * e) for v, e in right.literalFactors)
                if is_lit:
                    factorsOut: Tuple[Tuple[float, float], ...] = ()
                elif left.is_numeric_literal:
                    factorsOut = rightFactors + (
                        ((left.literal_value, 1.0),)
                        if left.literal_value is not None and abs(left.literal_value) not in (0.0, 1.0) else ()
                    )
                elif right.is_numeric_literal:
                    factorsOut = left.literalFactors + (
                        ((right.literal_value, sgn),)
                        if right.literal_value is not None and abs(right.literal_value) not in (0.0, 1.0) else ()
                    )
                else:
                    factorsOut = left.literalFactors + rightFactors
                left = ExprEvalNode(
                    dims=new_dims,
                    unit_scale=new_scale,
                    numeric_si=numSi,
                    numericRaw=numRaw,
                    is_zero_literal=(op == "*" and (left.is_zero_literal or right.is_zero_literal)),
                    is_numeric_literal=is_lit,
                    literal_value=lit_v,
                    is_gauge_pressure=isGaugeOut,
                    gauge_unit_name=gaugeNameOut,
                    hasGaugeFactor=hasGaugeFactorOut,
                    gaugeFactorName=gaugeFactorNameOut,
                    involvesThermoTemp=(left.involvesThermoTemp or right.involvesThermoTemp),
                    impliedLiteralDim=impliedDimOut,
                    literalFactors=factorsOut,
                )
            return left

        def parse_unary() -> ExprEvalNode:
            tk = peek()
            if tk is not None and tk[0] in ("+", "-"):
                op = consume()[0]
                inner = parse_unary()
                numSi = None if inner.numeric_si is None else (inner.numeric_si if op == "+" else -inner.numeric_si)
                numRaw = None if inner.numericRaw is None else (inner.numericRaw if op == "+" else -inner.numericRaw)
                lit = None if inner.literal_value is None else (inner.literal_value if op == "+" else -inner.literal_value)
                return ExprEvalNode(
                    dims=inner.dims,
                    unit_scale=inner.unit_scale,
                    numeric_si=numSi,
                    numericRaw=numRaw,
                    is_zero_literal=inner.is_zero_literal,
                    is_numeric_literal=inner.is_numeric_literal,
                    literal_value=lit,
                    is_affine_temp=inner.is_affine_temp,
                    affine_unit_name=inner.affine_unit_name,
                    tempAffineScale=inner.tempAffineScale,
                    tempAffineOffsetK=inner.tempAffineOffsetK,
                    is_gauge_pressure=inner.is_gauge_pressure,
                    gauge_unit_name=inner.gauge_unit_name,
                    hasGaugeFactor=inner.hasGaugeFactor,
                    gaugeFactorName=inner.gaugeFactorName,
                    involvesThermoTemp=inner.involvesThermoTemp,
                    impliedLiteralDim=inner.impliedLiteralDim,
                    literalFactors=inner.literalFactors,
                )
            return parse_pow()

        def parse_pow() -> ExprEvalNode:
            base = parse_atom()
            tk = peek()
            if tk is not None and tk[0] == "^":
                consume("^")
                exp_node = parse_unary()
                if not exp_node.dims.is_dimensionless():
                    passErrors.append(f"Exponent must be dimensionless, got {exp_node.dims}.")
                    return base
                if base.is_affine_temp:
                    passErrors.append(
                        f"Affine temperature misuse in exponentiation: '{base.affine_unit_name}' cannot be raised to a power "
                        f"(e.g. Stefan-Boltzmann T^4 requires absolute Kelvin K)."
                    )
                    return base
                if base.is_gauge_pressure:
                    passErrors.append(
                        f"Gauge pressure misuse in exponentiation: '{base.gauge_unit_name}' cannot be raised to a power; "
                        f"convert to absolute pressure (Pa/psia/bara) first."
                    )
                    return base
                expVal = exp_node.numericRaw if exp_node.numericRaw is not None else exp_node.numeric_si
                if expVal is None:
                    if not base.dims.is_dimensionless():
                        passErrors.append(
                            "Symbolic exponent applied to a dimensional base; exponent must be a known rational/numeric constant."
                        )
                        return base
                    return ExprEvalNode(dims=RationalDimVec.dimensionless())

                exp_frac = Fraction(expVal).limit_denominator(10000)
                new_dims = base.dims.scale(exp_frac)
                new_scale = base.unit_scale ** float(exp_frac)
                numSi = None
                if base.numeric_si is not None:
                    if base.numeric_si < 0 and exp_frac.denominator != 1:
                        passErrors.append(f"Fractional power {exp_frac} of negative value ({base.numeric_si}).")
                    else:
                        numSi = base.numeric_si ** float(exp_frac)
                numRaw = None
                if base.numericRaw is not None:
                    if base.numericRaw < 0 and exp_frac.denominator != 1:
                        if not any("Fractional power" in e for e in passErrors):
                            passErrors.append(f"Fractional power {exp_frac} of negative value ({base.numericRaw}).")
                    else:
                        numRaw = base.numericRaw ** float(exp_frac)
                is_lit = base.is_numeric_literal and exp_node.is_numeric_literal
                return ExprEvalNode(
                    dims=new_dims,
                    unit_scale=new_scale,
                    numeric_si=numSi,
                    numericRaw=numRaw,
                    is_numeric_literal=is_lit,
                    literal_value=numRaw if is_lit else None,
                    involvesThermoTemp=base.involvesThermoTemp,
                    literalFactors=() if is_lit else tuple((v, e * float(exp_frac)) for v, e in base.literalFactors),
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
                    numericRaw=val,
                    is_zero_literal=(val == 0.0),
                    is_numeric_literal=True,
                    literal_value=val,
                )

            if tk[0] == "ID":
                name = consume("ID")[1]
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

                if name in builtin_consts and name not in variables:
                    val = builtin_consts[name]
                    return ExprEvalNode(
                        dims=RationalDimVec.dimensionless(),
                        unit_scale=1.0,
                        numeric_si=val,
                        numericRaw=val,
                        is_numeric_literal=True,
                        literal_value=val,
                    )

                vspec = variables[name]
                uspec = var_units[name]
                is_gauge = uspec.is_gauge_pressure or (vspec.reference_convention.lower() == "gauge")
                if valueOverrides is not None and name in valueOverrides:
                    rawVal, siVal = valueOverrides[name]
                else:
                    rawVal = vspec.value
                    if rawVal is None:
                        siVal = None
                    elif is_gauge:
                        # Pure pressure difference delta_p_g = raw * si_scale (never silently adds 101325 Pa!)
                        siVal = rawVal * uspec.si_scale
                    else:
                        siVal = uspec.to_si(rawVal, p_atm_pa=vspec.p_atm_pa)
                affScale = uspec.si_scale if uspec.is_affine_temp else 1.0
                affOffsetK = (
                    uspec.affine_post_offset + uspec.affine_pre_offset * uspec.si_scale
                    if uspec.is_affine_temp else 0.0
                )
                # Absolute temperature or gas-constant / thermal-state variable has Theta != 0
                isThermoVar = (
                    uspec.dims.exp[3] != 0
                    and not uspec.is_affine_temp
                    and uspec.symbol not in ("dK", "dC", "dF")
                )
                return ExprEvalNode(
                    dims=uspec.dims,
                    unit_scale=uspec.si_scale,
                    numeric_si=siVal,
                    numericRaw=rawVal,
                    is_affine_temp=uspec.is_affine_temp,
                    affine_unit_name=uspec.symbol if uspec.is_affine_temp else "",
                    tempAffineScale=affScale,
                    tempAffineOffsetK=affOffsetK,
                    is_gauge_pressure=is_gauge,
                    gauge_unit_name=uspec.symbol if is_gauge else "",
                    involvesThermoTemp=isThermoVar,
                )

            raise SyntaxError(f"Unexpected token '{tk[1]}'")

        def eval_function(fname: str, args: Sequence[ExprEvalNode]) -> ExprEvalNode:
            if fname in ("min", "max"):
                if len(args) < 2:
                    passErrors.append(f"Function '{fname}' requires at least 2 arguments.")
                    return ExprEvalNode(dims=RationalDimVec.dimensionless())
                d0 = args[0].dims
                for a in args[1:]:
                    if a.dims != d0:
                        passErrors.append(f"Function '{fname}' arguments have mismatched dimensions: {d0} vs {a.dims}.")
                valsSi = [a.numeric_si for a in args]
                valsRaw = [a.numericRaw for a in args]
                numSi = (min(valsSi) if fname == "min" else max(valsSi)) if all(v is not None for v in valsSi) else None  # type: ignore[type-var]
                numRaw = (min(valsRaw) if fname == "min" else max(valsRaw)) if all(v is not None for v in valsRaw) else None  # type: ignore[type-var]
                return ExprEvalNode(dims=d0, unit_scale=args[0].unit_scale, numeric_si=numSi, numericRaw=numRaw)

            if len(args) != 1:
                passErrors.append(f"Function '{fname}' expects 1 argument, got {len(args)}.")
                return ExprEvalNode(dims=RationalDimVec.dimensionless())

            a = args[0]
            if fname == "abs":
                numSi = None if a.numeric_si is None else abs(a.numeric_si)
                numRaw = None if a.numericRaw is None else abs(a.numericRaw)
                return ExprEvalNode(dims=a.dims, unit_scale=a.unit_scale, numeric_si=numSi, numericRaw=numRaw,
                                    literalFactors=a.literalFactors)

            if fname == "sqrt":
                if a.is_affine_temp:
                    passErrors.append(f"Cannot take sqrt() of affine temperature '{a.affine_unit_name}'.")
                numSi = None
                if a.numeric_si is not None:
                    if a.numeric_si < 0:
                        passErrors.append(f"sqrt() domain error: negative argument ({a.numeric_si}).")
                    else:
                        numSi = math.sqrt(a.numeric_si)
                numRaw = None
                if a.numericRaw is not None:
                    if a.numericRaw < 0:
                        if not any("sqrt() domain error" in e for e in passErrors):
                            passErrors.append(f"sqrt() domain error: negative argument ({a.numericRaw}).")
                    else:
                        numRaw = math.sqrt(a.numericRaw)
                isLit = a.is_numeric_literal
                return ExprEvalNode(
                    dims=a.dims.scale(Fraction(1, 2)),
                    unit_scale=math.sqrt(a.unit_scale),
                    numeric_si=numSi,
                    numericRaw=numRaw,
                    is_numeric_literal=isLit,
                    literal_value=numRaw if isLit else None,
                    literalFactors=() if isLit else tuple((v, 0.5 * e) for v, e in a.literalFactors),
                )

            if fname == "cbrt":
                if a.is_affine_temp:
                    passErrors.append(f"Cannot take cbrt() of affine temperature '{a.affine_unit_name}'.")
                numSi = None if a.numeric_si is None else math.copysign(abs(a.numeric_si) ** (1.0 / 3.0), a.numeric_si)
                numRaw = None if a.numericRaw is None else math.copysign(abs(a.numericRaw) ** (1.0 / 3.0), a.numericRaw)
                isLit = a.is_numeric_literal
                return ExprEvalNode(
                    dims=a.dims.scale(Fraction(1, 3)),
                    unit_scale=a.unit_scale ** (1.0 / 3.0),
                    numeric_si=numSi,
                    numericRaw=numRaw,
                    is_numeric_literal=isLit,
                    literal_value=numRaw if isLit else None,
                    literalFactors=() if isLit else tuple((v, e / 3.0) for v, e in a.literalFactors),
                )

            if not a.dims.is_dimensionless():
                passErrors.append(
                    f"Dimensional violation: '{fname}(...)' requires a dimensionless argument [1], "
                    f"got {a.dims} (e.g. use a dimensionless ratio like ln(dT1 / dT2), not ln(dT1 - dT2))."
                )
                return ExprEvalNode(dims=RationalDimVec.dimensionless())

            def _evalTransc(v: Optional[float]) -> Optional[float]:
                if v is None:
                    return None
                if fname in ("ln", "log"):
                    if v <= 0:
                        passErrors.append(f"'{fname}()' domain error: argument must be > 0, got {v:g}.")
                        return None
                    return math.log(v)
                if fname == "log10":
                    if v <= 0:
                        passErrors.append(f"'log10()' domain error: argument must be > 0, got {v:g}.")
                        return None
                    return math.log10(v)
                if fname == "exp":
                    return math.exp(min(v, 700.0))
                if fname == "sin":
                    return math.sin(v)
                if fname == "cos":
                    return math.cos(v)
                if fname == "tan":
                    return math.tan(v)
                return None

            numSi = _evalTransc(a.numeric_si)
            numRaw = _evalTransc(a.numericRaw) if a.numericRaw != a.numeric_si else numSi
            return ExprEvalNode(
                dims=RationalDimVec.dimensionless(),
                unit_scale=1.0,
                numeric_si=numSi,
                numericRaw=numRaw,
                is_numeric_literal=a.is_numeric_literal,
                literal_value=numRaw if a.is_numeric_literal else None,
            )

        sidesList: List[ExprEvalNode] = [parse_add()]
        while peek() is not None and peek()[0] == "=":  # type: ignore[index]
            consume("=")
            sidesList.append(parse_add())
        if pos[0] != len(tokens):
            raise SyntaxError(f"Unexpected trailing token '{tokens[pos[0]][1]}'")
        return sidesList, passErrors, passWarnings, passMults, usedRawTempOffset[0], usedExplicitPatm[0]

    # Parse full equation (supporting chained a = b = c)
    try:
        sides, errors, warnings, dimless_mults, usedRawTempOffset, usedExplicitPatm = _runParsePass()
    except _DepthExceededError as exc:
        return ExpressionAnalysis(
            status="UNSUPPORTED_EXPRESSION",
            dimensional_consistent=False,
            unit_scale_consistent=False,
            unitConventionRequested=unit_convention,
            errors=[str(exc)],
            used_variables=used_vars,
            used_functions=used_funcs,
        )
    except TimeoutError as exc:
        return ExpressionAnalysis(
            status="TIMEOUT",
            dimensional_consistent=False,
            unit_scale_consistent=False,
            unitConventionRequested=unit_convention,
            errors=[str(exc)],
            used_variables=used_vars,
            used_functions=used_funcs,
        )
    except SyntaxError as exc:
        return ExpressionAnalysis(
            status="SYNTAX_ERROR",
            dimensional_consistent=False,
            unit_scale_consistent=False,
            unitConventionRequested=unit_convention,
            errors=[f"Syntax error: {exc}"],
            used_variables=used_vars,
            used_functions=used_funcs,
        )

    lhs = sides[0]
    rhs = sides[-1]

    # Check unresolved impliedLiteralDim on any side (e.g. Q_dot = h*A*(T1-T2) + 5 without span divisor)
    for side in sides:
        if side.impliedLiteralDim is not None:
            errors.append(
                f"Dimensional mismatch: bare numeric literal combined with "
                f"{format_dim_human(side.impliedLiteralDim)} without a normalizing span divisor."
            )

    # Check cross-side gauge pressure vs thermal state equation (e.g. P_g * V = m * R * T)
    if len(sides) >= 2:
        for idx in range(len(sides) - 1):
            a, b = sides[idx], sides[idx + 1]
            if ((a.is_gauge_pressure or a.hasGaugeFactor) and b.involvesThermoTemp) or (
                (b.is_gauge_pressure or b.hasGaugeFactor) and a.involvesThermoTemp
            ):
                badP = a.gauge_unit_name or a.gaugeFactorName or b.gauge_unit_name or b.gaugeFactorName
                errors.append(
                    f"Gauge pressure misuse in thermodynamic state equation: gauge pressure '{badP}' "
                    f"equated against thermal state terms (add local atmospheric pressure p_atm)."
                )

    dim_ok = (len(errors) == 0)
    scale_ok = True
    matchedConvention: Optional[str] = None
    unitAttributionNotes: List[str] = []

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

    if dim_ok and len(sides) >= 2:
        hasNonCoherentUnits = any(
            (not math.isclose(var_units[s].si_scale, 1.0, rel_tol=1e-9))
            or var_units[s].is_affine_temp
            or var_units[s].is_gauge_pressure
            or (variables[s].reference_convention.lower() == "gauge")
            for s in used_vars
        )
        scalesMatchDirectly = all(
            (a.is_zero_literal or b.is_zero_literal or math.isclose(a.unit_scale, b.unit_scale, rel_tol=1e-4))
            for a, b in zip(sides[:-1], sides[1:])
        )
        allHaveValues = all(variables[s].value is not None for s in used_vars) and (
            lhs.numeric_si is not None and rhs.numeric_si is not None
        )

        if allHaveValues:
            assert lhs.numeric_si is not None and rhs.numeric_si is not None
            assert lhs.numericRaw is not None and rhs.numericRaw is not None
            diffSi = abs(lhs.numeric_si - rhs.numeric_si)
            scaleSi = max(abs(lhs.numeric_si), abs(rhs.numeric_si), 1e-12)
            qtyOk = (not usedRawTempOffset) and (diffSi <= max(abs_tol, rel_tol * scaleSi))

            diffRaw = abs(lhs.numericRaw - rhs.numericRaw)
            scaleRaw = max(abs(lhs.numericRaw), abs(rhs.numericRaw), 1e-12)
            rawOk = diffRaw <= max(abs_tol, rel_tol * scaleRaw)

            if unit_convention == "quantity":
                if qtyOk:
                    matchedConvention = "coherent_si" if (rawOk and not hasNonCoherentUnits) else "quantity"
                else:
                    scale_ok = True  # leave numeric error to Stage 3 unless raw conversion was forced
                    matchedConvention = "quantity"
            elif unit_convention == "numeric_value":
                if rawOk:
                    matchedConvention = "coherent_si" if (qtyOk and not hasNonCoherentUnits) else "numeric_value"
                elif not scalesMatchDirectly:
                    scale_ok = False
                    ratio = lhs.unit_scale / rhs.unit_scale if rhs.unit_scale != 0 else float("inf")
                    errors.append(
                        f"Unit-scale mismatch under numeric_value convention: LHS evaluates to {lhs.numericRaw:.6g} "
                        f"while RHS evaluates to {rhs.numericRaw:.6g} (raw unit-scale ratio {ratio:g}x not compensated "
                        f"by explicit conversion factors)."
                    )
                else:
                    matchedConvention = "numeric_value"
            else:  # "auto": accept under quantity OR numeric_value
                if qtyOk and rawOk:
                    matchedConvention = "coherent_si" if not hasNonCoherentUnits else "quantity"
                elif rawOk:
                    matchedConvention = "numeric_value"
                elif qtyOk:
                    matchedConvention = "quantity"
                else:
                    # Neither convention holds numerically! Distinguish wrong/missing conversion factor
                    # on mixed-scale units from pure numeric error on coherent SI.
                    if not scalesMatchDirectly or usedRawTempOffset:
                        scale_ok = False
                        errors.append(
                            f"Unit-conversion / numeric mismatch across '=': failed both quantity convention "
                            f"(LHS={lhs.numeric_si:.6g} SI vs RHS={rhs.numeric_si:.6g} SI) and numeric-value "
                            f"convention (LHS={lhs.numericRaw:.6g} vs RHS={rhs.numericRaw:.6g} in stated units)."
                        )
                    else:
                        matchedConvention = "coherent_si"
        else:
            # No (or incomplete) numeric values supplied: use deterministic seeded sampling.
            # Fail-closed rule (no magic prefactor bound): when unit scales differ and no values
            # are supplied, scales are consistent under numeric_value ONLY if the residual scale
            # factor kappa = (R_raw * s_LHS) / R_strip_SI equals 1 within rel_tol.
            hasAnyLiteral = (len(dimless_mults) > 0) or usedRawTempOffset
            if not hasNonCoherentUnits and scalesMatchDirectly:
                matchedConvention = "coherent_si"
            else:
                sampled = _sampleValuesForConventionCheck(equation, used_vars, variables, var_units, nSamples=3)
                rawScaleRatios: List[float] = []
                for sRow in sampled:
                    try:
                        sSides, sErrs, _, _, _, _ = _runParsePass(sRow, stripConversionLiterals=False)
                        sStrip, sErrs2, _, _, _, _ = _runParsePass(sRow, stripConversionLiterals=True)
                    except Exception:
                        continue
                    if sErrs or sErrs2 or len(sSides) < 2 or len(sStrip) < 2:
                        continue
                    rRaw = sSides[-1].numericRaw
                    rStripSi = sStrip[-1].numeric_si
                    lScale = sSides[0].unit_scale
                    if rRaw is not None and rStripSi is not None and abs(rStripSi) > 1e-30:
                        rawScaleRatios.append((rRaw * lScale) / rStripSi)

                rawConvValid = (
                    (scalesMatchDirectly or hasAnyLiteral)
                    and bool(rawScaleRatios)
                    and all(math.isclose(abs(k), 1.0, rel_tol=rel_tol, abs_tol=1e-9) for k in rawScaleRatios)
                )
                attributionDesc = ""
                if not rawConvValid and hasAnyLiteral and rawScaleRatios and len(sides) >= 2:
                    # kappa != 1. In a product-form equation kappa = prod(l_i ** e_i) over the multiplicative
                    # literals that were stripped, so each literal is either a unit-conversion factor or a
                    # dimensionless physical prefactor (sqrt(3), 1/2, 5/384, ...). The unit scales balance iff
                    # some subset P of the literals (read as physical prefactors) has prod_P(l_i ** e_i) == kappa.
                    attribution = _attributeResidualToPrefactors(rawScaleRatios, sides[-1].literalFactors, rel_tol)
                    if attribution is not None:
                        rawConvValid = True
                        attributionDesc = attribution

                if attributionDesc and unit_convention in ("numeric_value", "auto"):
                    unitAttributionNotes.append(
                        f"Without numeric values, unit scales balance only if {attributionDesc} "
                        f"is a dimensionless physical prefactor (not a unit conversion); supply values or a "
                        f"governing_law to confirm."
                    )
                if unit_convention == "quantity":
                    if usedRawTempOffset:
                        scale_ok = False
                        errors.append(
                            "Raw affine temperature offset detected under strict quantity convention "
                            "(in quantity convention, write pure physical quantities without raw offset literals)."
                        )
                    else:
                        # Without values, quantity convention is dimensions-only.
                        matchedConvention = "quantity"
                elif unit_convention == "numeric_value":
                    if scalesMatchDirectly and not hasAnyLiteral:
                        matchedConvention = "numeric_value"
                    elif rawConvValid:
                        matchedConvention = "numeric_value"
                    else:
                        scale_ok = False
                        ratio = lhs.unit_scale / rhs.unit_scale if rhs.unit_scale != 0 else float("inf")
                        sampleDesc = f"{rawScaleRatios[0]:.6g}" if rawScaleRatios else f"{ratio:g}"
                        errors.append(
                            f"Unit-scale mismatch under numeric_value convention across '=': "
                            f"without numeric values, the residual scale factor is {sampleDesc}x "
                            f"(expected 1.0 within rel_tol={rel_tol:g}), and no split of the numeric literals "
                            f"into unit-conversion factors and dimensionless physical prefactors balances the unit "
                            f"scales. Fix the unit conversion factor, supply numeric values (needed when one literal "
                            f"combines a conversion and a physical prefactor, e.g. 1000/sqrt(3) = 577.35), or "
                            f"provide a governing_law."
                        )
                else:  # "auto" without values
                    if rawConvValid and hasAnyLiteral:
                        matchedConvention = "numeric_value"
                    elif not hasAnyLiteral:
                        # Pure physical quantity equation (no conversion literals): dimensions-only under auto.
                        matchedConvention = "quantity"
                    else:
                        # Equation contains numeric literals / offsets on mixed-scale units, yet kappa != 1!
                        scale_ok = False
                        sampleDesc = f"{rawScaleRatios[0]:.6g}" if rawScaleRatios else "mismatch"
                        errors.append(
                            f"Unit-conversion residual mismatch across '=' without numeric values: "
                            f"residual scale factor is {sampleDesc}x (expected 1.0 within rel_tol={rel_tol:g}). "
                            f"Fix the unit conversion factor, supply numeric values, or provide a governing_law "
                            f"if a physical prefactor is present."
                        )
    elif dim_ok:
        matchedConvention = "coherent_si"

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
        lhsValueRaw=lhs.numericRaw,
        rhsValueRaw=rhs.numericRaw,
        lhs_unit_scale=lhs.unit_scale,
        rhs_unit_scale=rhs.unit_scale,
        unitConventionRequested=unit_convention,
        unitConventionMatched=matchedConvention,
        hasExplicitUserPatm=usedExplicitPatm,
        errors=errors,
        warnings=warnings,
        used_variables=used_vars,
        used_functions=used_funcs,
        dimensionless_multipliers=dimless_mults,
        unitAttributionNotes=unitAttributionNotes,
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
        # Fail closed: single-point numeric agreement cannot prove algebraic equivalence.
        return (
            False,
            "SymPy is required for exact symbolic equivalence verification; refusing unsound single-point numeric fallback.",
        )
