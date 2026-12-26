# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""First-Principles Scientific LaTeX-to-Algebraic Equation Normalizer.

Converts authoritative external LaTeX equations (such as Wikidata ``P2534``
defining formulas or textbook equations) into exact Orthog-PhysGuard ASCII
algebraic equations while upholding strict mathematical soundness:
  1. Explicitly refuses ODEs (``\\frac{dp}{dt}``, ``\\frac{d}{dt}(mv)``,
     ``\\frac{\\mathrm{d}p}{\\mathrm{d}t}`` — case-sensitive so algebraic ``D`` is never
     misclassified), PDEs (``\\partial``, ``\\nabla``), integrals (``\\int``, ``\\oint``),
     sums/products/limits, vectors/tensors (``\\vec``, ``\\hat``), matrices, inverse/hyperbolic
     trig (``\\sin^{-1}``, ``\\arcsin``), LHS function notation (``V(r) = ...``), and
     non-equality relations (``\\approx``, ``\\propto``, ``\\le``, ``\\ge``, Unicode ``≤``).
  2. Obeys exact TeX single-token subscript semantics: braced ``x_{ab} -> x_ab`` while
     unbraced ``m_1m_2 -> m_1 * m_2``, ``k_BT -> k_B * T``, ``v_0t -> v_0 * t``.
  3. Handles superscript-before-subscript (``v^2_1 -> v_1^2``), Greek ``\\Delta\\lambda -> Delta_lambda``,
     balanced ``\\frac``/``\\sqrt``/``\\sqrt[n]``, ``\\log_b`` with exponent precedence
     (``\\log_2 x^2 -> ln(x^2)/ln(2)``), primes (``a'``/``a^\\prime``), and standard-state markers.
  4. Honestly refuses ambiguous unparenthesized multi-symbol trig/log calls (e.g. ``\\cos \\omega t``)
     rather than silently misgrouping them as ``cos(omega) * t``.
  5. Splits chained equalities (e.g. Snell's Law ``A = B = C = D``) into exact pairwise
     algebraic relations so Stage 5 SymPy can verify any pair cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

_GREEK_MAP: Dict[str, str] = {
    "alpha": "alpha",
    "beta": "beta",
    "gamma": "gamma",
    "Gamma": "Gamma",
    "delta": "delta",
    "Delta": "Delta",
    "epsilon": "eps",
    "varepsilon": "eps",
    "zeta": "zeta",
    "eta": "eta",
    "theta": "theta",
    "vartheta": "theta",
    "Theta": "Theta",
    "iota": "iota",
    "kappa": "kappa",
    "lambda": "lambda",
    "Lambda": "Lambda",
    "mu": "mu",
    "nu": "nu",
    "xi": "xi",
    "Xi": "Xi",
    "pi": "pi",
    "varpi": "pi",
    "Pi": "Pi",
    "rho": "rho",
    "varrho": "rho",
    "sigma": "sigma",
    "varsigma": "sigma",
    "Sigma": "Sigma",
    "tau": "tau",
    "upsilon": "upsilon",
    "phi": "phi",
    "varphi": "phi",
    "Phi": "Phi",
    "chi": "chi",
    "psi": "psi",
    "Psi": "Psi",
    "omega": "omega",
    "Omega": "Omega",
    "hbar": "hbar",
    "ell": "ell",
}

_GREEK_NAMES: Set[str] = set(_GREEK_MAP.values())
_FUNC_NAMES: Set[str] = {
    "sin", "cos", "tan", "ln", "log", "log10", "exp", "sqrt", "cbrt", "abs",
}
_BUILTIN_NAMES: Set[str] = {"pi", "e"}

# Multi-letter symbols that must NEVER be split into single-letter products
_ATOMIC_MULTI_IDS: Set[str] = (
    _GREEK_NAMES
    | _FUNC_NAMES
    | {
        "Re", "Pr", "Nu", "Ma", "Gr", "Ra", "Bi", "Fo", "Pe", "St", "We", "Fr",
        "COP", "EER", "SEER", "LMTD", "NTU", "KE", "PE", "PF", "THD",
        "prime", "std", "dot", "bar", "tilde", "max", "min", "eff", "net",
        "in", "out", "tot", "total", "avg", "rms", "sat", "atm", "abs", "rel",
        "cell", "evap", "cond", "comp", "shaft", "pipe", "beam", "wall",
    }
)

# Unsupported LaTeX operators that MUST be refused honestly (never silently stripped!)
_UNSUPPORTED_LATEX_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"\\(?:o|i|ii|iii)?int(?![A-Za-z])|∫", "integral operator (\\int/\\oint)"),
    (r"\\partial(?![A-Za-z])|∂", "partial derivative operator (\\partial)"),
    (r"\\nabla(?![A-Za-z])|∇", "vector calculus operator (\\nabla)"),
    (r"\\sum(?![A-Za-z])|∑", "summation operator (\\sum)"),
    (r"\\prod(?![A-Za-z])", "indexed product operator (\\prod)"),
    (r"\\lim(?![A-Za-z])", "limit operator (\\lim)"),
    (r"\\(?:vec|overrightarrow|overleftarrow|hat|widehat|mathbf\s*\{[^}]*\}\s*\\times)(?![A-Za-z])", "vector/unit-vector notation (\\vec/\\hat)"),
    (r"\\begin\{(?:p|b|B|v|V)?matrix\}|\\begin\{cases\}", "matrix or piecewise notation"),
    (r"\\(?:approx|sim|simeq|propto|neq|ne|leq|le|geq|ge|ll|gg|implies|Rightarrow|iff|forall|exists|in)(?![A-Za-z])|[≈≃∝≠≤≥≪≫⇒⇔∀∃∈]", "non-equality or logic/approximation relation"),
    (r"\\(?:otimes|wedge|dagger\b|langle|rangle|lvert|rvert|\|)(?![A-Za-z])|\|", "tensor/norm/bra-ket/operator algebra construct"),
    (r"\\(?:arcsin|arccos|arctan|sinh|cosh|tanh|csc|sec|cot)(?![A-Za-z])", "inverse or hyperbolic trigonometric function outside algebraic scope"),
    (r"\\(?:sin|cos|tan)\s*\^\s*(?:\{\s*-\s*1\s*\}|-\s*1)", "inverse trigonometric notation (sin^-1/cos^-1/tan^-1)"),
)

# Pattern matching upright/plain/braced lowercase differential operator 'd' (case-sensitive: never uppercase 'D'!)
_D_ATOM = r"(?:\{\s*\\(?:mathrm|text|operatorname)\s*\{\s*d\s*\}\s*\}|\\(?:mathrm|text|operatorname)\s*\{\s*d\s*\}|\{\s*d\s*\}|d)"
_DIFF_D_PREFIX_RE = re.compile(
    r"^" + _D_ATOM + r"(?!_)(?:\s*\^\s*(?:\{\s*\d+\s*\}|\d+))?(?=$|[\s(\{\\]|[A-Za-z])"
)
_DIFF_D_DEN_RE = re.compile(
    r"^" + _D_ATOM + r"(?!_)(?:\s*\^\s*(?:\{\s*\d+\s*\}|\d+))?\s*(?:[A-Za-z(\{\\]|$)"
)
_DIFF_D_STRIP_RE = re.compile(
    r"^" + _D_ATOM + r"(?:\s*\^\s*(?:\{\s*\d+\s*\}|\d+))?"
)


def _strip_outer_grouping(arg: str) -> str:
    s = re.sub(r"\\(?:displaystyle|textstyle|scriptstyle|left|right)(?![A-Za-z])", "", arg).strip()
    while s.startswith("{") and _find_matching_brace(s, 0) == len(s) - 1:
        s = s[1:-1].strip()
    return s


def _contains_ode_fraction(text: str) -> bool:
    """Structurally inspect every balanced ``\\frac``/``\\dfrac``/``\\tfrac`` for ordinary derivatives.

    Catches ``\\frac{dp}{dt}``, ``\\frac{\\mathrm{d}p}{\\mathrm{d}t}``, ``{{\\mathrm d} p \\over {\\mathrm d} t}``,
    ``\\frac{{\\rm d}{\\it p}}{{\\rm d}{\\it t}}``, ``\\frac{d{p}}{d{t}}``, ``\\frac{d(mv)}{dt}``,
    ``\\frac{d p_{x}}{dt}``, ``\\frac{d^2 x_{1}}{dt^2}``, and ``\\frac{d}{dt}(mv)`` while
    never rejecting algebraic uppercase ``D`` (``\\frac{D v}{d \\nu}``) or subscripted diameter
    ratios (``\\frac{d_1}{d_2}``).
    """
    pos = 0
    while True:
        m = re.search(r"\\(?:d|t)?frac(?![A-Za-z])", text[pos:])
        if not m:
            return False
        abs_start = pos + m.start()
        arg1, p1 = _read_latex_arg(text, pos + m.end())
        if arg1 is None:
            pos = abs_start + 1
            continue
        arg2, _ = _read_latex_arg(text, p1)
        if arg2 is None:
            pos = abs_start + 1
            continue
        num = _strip_outer_grouping(arg1)
        den = _strip_outer_grouping(arg2)
        # Ensure denominator has an actual variable/expression after differential 'd' (not bare 'd')
        if _DIFF_D_PREFIX_RE.match(num) and _DIFF_D_DEN_RE.match(den):
            den_after_d = _DIFF_D_STRIP_RE.sub("", den, count=1).strip()
            if den_after_d and not den_after_d.startswith("_"):
                return True
        pos = abs_start + 1


class _UnsupportedAlgebraicError(ValueError):
    """Raised internally when LaTeX contains an unsupported or ambiguous non-algebraic construct."""


@dataclass(frozen=True)
class LatexParseResult:
    """Result of normalizing a scientific LaTeX equation to Orthog-PhysGuard algebra."""

    supported: bool
    equation: str = ""
    alternate_equations: Tuple[str, ...] = ()
    symbols: Tuple[str, ...] = ()
    unsupported_reason: str = ""
    raw_latex: str = ""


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


def _read_latex_arg(text: str, start: int) -> Tuple[Optional[str], int]:
    """Read one LaTeX argument starting at ``start``: either ``{...}``, ``\\cmd``, or single char."""
    n = len(text)
    i = start
    while i < n and text[i].isspace():
        i += 1
    if i >= n:
        return None, i
    if text[i] == "{":
        end = _find_matching_brace(text, i)
        if end < 0:
            return None, i
        return text[i + 1 : end], end + 1
    if text[i] == "\\":
        j = i + 1
        while j < n and text[j].isalpha():
            j += 1
        return text[i:j], j
    return text[i], i + 1


def _replace_all_overs(text: str) -> str:
    """Convert standard TeX infix fractions ``\\over`` into ``\\frac{num}{den}`` respecting exact TeX groups.

    Scopes ``\\over`` strictly to its innermost enclosing TeX group:
      - ``{ num \\over den }`` -> ``\\frac{num}{den}``
      - ``\\left<delim> num \\over den \\right<delim>`` -> ``\\left<delim>\\frac{num}{den}\\right<delim>``
      - ``\\begingroup num \\over den \\endgroup`` -> ``\\frac{num}{den}``
      - top-level equation side bounded by ``=`` -> ``\\frac{num}{den}``
    Refuses invalid double ``\\over`` in the same TeX group rather than garbling the expression.
    """
    tok_re = re.compile(
        r"\\left(?:\s*\\(?:[A-Za-z]+|\{|\})|\s*[^\\\s])"
        r"|\\right(?:\s*\\(?:[A-Za-z]+|\{|\})|\s*[^\\\s])"
        r"|\\begingroup(?![A-Za-z])"
        r"|\\endgroup(?![A-Za-z])"
        r"|\\over(?![A-Za-z])"
        r"|(?<!\\)[{}]"
        r"|="
    )
    out = text
    for _ in range(64):
        if not re.search(r"\\over(?![A-Za-z])", out):
            break
        # Scan tokens to map every group span and track \over occurrences per group
        stack: List[Tuple[str, int, int, List[Tuple[int, int]]]] = []
        # Root pseudo-group per '='-delimited top-level segment
        top_overs: List[Tuple[int, int]] = []
        target: Optional[Tuple[str, int, int, int, int, int, int]] = None
        # tuple: (kind, group_start, inner_start, over_start, over_end, inner_end, group_end)
        for m in tok_re.finditer(out):
            tok = m.group(0)
            s_i, e_i = m.start(), m.end()
            if tok == "{":
                stack.append(("{", s_i, e_i, []))
            elif tok.startswith(r"\left"):
                stack.append(("left", s_i, e_i, []))
            elif tok == r"\begingroup":
                stack.append(("begingroup", s_i, e_i, []))
            elif tok == r"\over":
                if stack:
                    stack[-1][3].append((s_i, e_i))
                else:
                    top_overs.append((s_i, e_i))
            elif tok == "}":
                if not stack or stack[-1][0] != "{":
                    raise _UnsupportedAlgebraicError("Unbalanced braces around '\\over' in LaTeX expression.")
                kind, gs, ins, overs = stack.pop()
                if len(overs) > 1:
                    raise _UnsupportedAlgebraicError("Invalid multiple '\\over' operators in the same TeX group.")
                if len(overs) == 1 and target is None:
                    target = (kind, gs, ins, overs[0][0], overs[0][1], s_i, e_i)
            elif tok.startswith(r"\right"):
                if not stack or stack[-1][0] != "left":
                    raise _UnsupportedAlgebraicError("Unbalanced \\left/\\right around '\\over' in LaTeX expression.")
                kind, gs, ins, overs = stack.pop()
                if len(overs) > 1:
                    raise _UnsupportedAlgebraicError("Invalid multiple '\\over' operators in the same TeX group.")
                if len(overs) == 1 and target is None:
                    target = (kind, gs, ins, overs[0][0], overs[0][1], s_i, e_i)
            elif tok == r"\endgroup":
                if not stack or stack[-1][0] != "begingroup":
                    raise _UnsupportedAlgebraicError("Unbalanced \\begingroup/\\endgroup around '\\over'.")
                kind, gs, ins, overs = stack.pop()
                if len(overs) > 1:
                    raise _UnsupportedAlgebraicError("Invalid multiple '\\over' operators in the same TeX group.")
                if len(overs) == 1 and target is None:
                    target = (kind, gs, ins, overs[0][0], overs[0][1], s_i, e_i)

        if stack:
            raise _UnsupportedAlgebraicError("Unclosed TeX group around '\\over' in LaTeX expression.")

        if target is not None:
            kind, gs, ins, os_i, oe_i, ine, ge = target
            num = out[ins:os_i].strip()
            den = out[oe_i:ine].strip()
            if not num or not den:
                raise _UnsupportedAlgebraicError("Empty numerator or denominator in '\\over' fraction.")
            if kind == "left":
                # Preserve the \left<delim> ... \right<delim> wrapper!
                out = out[:ins] + f"\\frac{{{num}}}{{{den}}}" + out[ine:]
            else:
                out = out[:gs] + f"\\frac{{{num}}}{{{den}}}" + out[ge:]
            continue

        if top_overs:
            # Handle top-level \over strictly within its '='-delimited side, checking for >1 \over on the same side
            os_i, oe_i = top_overs[0]
            eq_l = out.rfind("=", 0, os_i)
            seg_start = eq_l + 1 if eq_l >= 0 else 0
            eq_r = out.find("=", oe_i)
            seg_end = eq_r if eq_r >= 0 else len(out)
            same_side = [ov for ov in top_overs if seg_start <= ov[0] < seg_end]
            if len(same_side) > 1:
                raise _UnsupportedAlgebraicError("Invalid multiple '\\over' operators on the same equation side.")
            num = out[seg_start:os_i].strip()
            den = out[oe_i:seg_end].strip()
            if not num or not den:
                raise _UnsupportedAlgebraicError("Empty numerator or denominator in '\\over' fraction.")
            out = out[:seg_start] + f" \\frac{{{num}}}{{{den}}} " + out[seg_end:]
            continue
        break
    return out


def _unwrap_legacy_tex_font_switches(text: str) -> str:
    """Normalize legacy TeX font switches: upright ``{\\rm g}``/``{\\sf T}``/``{\\tt x}`` -> ``\\mathrm{...}``,
    italic ``{\\it m v}`` -> ``{m v}`` (preserving math-italic multiplication), and unbraced ``\\mathrm d`` -> ``\\mathrm{d}``.
    Bold ``{\\bf ...}`` is deliberately left untouched so vector notation is refused honestly.
    """
    out = re.sub(r"\\(mathrm|text|operatorname)\s+([A-Za-z])(?![A-Za-z])", r"\\\1{\2}", text)
    for _ in range(64):
        m = re.search(r"\{\s*\\(rm|it|sf|tt)(?![A-Za-z])\s*", out)
        if not m:
            break
        end = _find_matching_brace(out, m.start())
        if end < 0:
            break
        sw = m.group(1)
        inner = out[m.end() : end].strip()
        if sw == "it":
            out = out[: m.start()] + f"{{{inner}}}" + out[end + 1 :]
        else:
            out = out[: m.start()] + f"\\mathrm{{{inner}}}" + out[end + 1 :]
    return out


def _replace_all_fracs(text: str) -> str:
    """Replace balanced ``\\frac``, ``\\dfrac``, ``\\tfrac`` (both braced and single-token args)."""
    out = text
    for _ in range(64):
        m = re.search(r"\\(?:d|t)?frac(?![A-Za-z])", out)
        if not m:
            break
        arg1, pos1 = _read_latex_arg(out, m.end())
        if arg1 is None:
            break
        arg2, pos2 = _read_latex_arg(out, pos1)
        if arg2 is None:
            break
        out = out[: m.start()] + f" (({arg1})/({arg2})) " + out[pos2:]
    return out


def _replace_all_sqrts(text: str) -> str:
    """Replace ``\\sqrt{X}`` -> ``sqrt(X)`` and ``\\sqrt[n]{X}`` -> ``((X)^(1/(n)))``."""
    out = text
    for _ in range(64):
        m = re.search(r"\\sqrt(?![A-Za-z])", out)
        if not m:
            break
        pos = m.end()
        while pos < len(out) and out[pos].isspace():
            pos += 1
        degree: Optional[str] = None
        if pos < len(out) and out[pos] == "[":
            rb = out.find("]", pos + 1)
            if rb < 0:
                break
            degree = out[pos + 1 : rb].strip()
            pos = rb + 1
        arg, end_pos = _read_latex_arg(out, pos)
        if arg is None:
            break
        if degree is not None:
            repl = f" (({arg})^(1/({degree}))) "
        else:
            repl = f" sqrt({arg}) "
        out = out[: m.start()] + repl + out[end_pos:]
    return out


def _unwrap_text_wrappers(text: str) -> str:
    """Unwrap ``\\mathrm{...}``, ``\\text{...}``, ``\\mathit{...}``, ``\\operatorname{...}`` safely.

    Preserves braces when immediately preceded by ``_`` or ``^`` (e.g. ``F_\\mathrm{drag} -> F_{drag}``)
    so TeX single-token subscript normalization keeps the entire romanized subscript intact.
    """
    out = text
    wrappers = (r"\mathrm", r"\text", r"\textrm", r"\textit", r"\mathit", r"\operatorname", r"\mathsf", r"\mathnormal")
    for _ in range(128):
        found = False
        for w in wrappers:
            m = re.search(re.escape(w) + r"(?![A-Za-z])", out)
            if not m:
                continue
            arg, end_pos = _read_latex_arg(out, m.end())
            if arg is None:
                continue
            inner = arg.strip()
            inner_clean = re.sub(r"\s+", "_", inner) if re.fullmatch(r"[A-Za-z0-9_ ]+", inner) else inner
            prev_nonspace = out[: m.start()].rstrip()
            if prev_nonspace.endswith(("_", "^")):
                repl = "{" + inner_clean + "}"
            else:
                repl = inner_clean
            out = out[: m.start()] + repl + out[end_pos:]
            found = True
            break
        if not found:
            break
    return out


_DELTA_TOK = "DeltaTOK"


def _replace_delta_prefixes(text: str, *, use_placeholder: bool = False) -> str:
    """Convert ``\\Delta x``, ``\\Delta{x}``, ``\\Delta\\lambda``, ``\\Delta H_{vap}`` cleanly to ``Delta_<sym>``.

    Uses strictly paired braces so enclosing braces (e.g. ``e^{-\\Delta \\lambda}``) are NEVER consumed,
    and explicitly refuses difference-operator-on-expression notation (``\\Delta(x + y)``, ``\\Delta{x + y}``).
    When ``use_placeholder=True``, emits an underscore-free sentinel ``DeltaTOK<sym>`` so TeX
    single-token unbraced subscript and superscript-before-subscript rules work identically on
    ``\\Delta v_et`` -> ``Delta_v_e * t`` and ``\\Delta T^2_1`` -> ``Delta_T_1^2``.
    """
    # Refuse \Delta(...) or \Delta{compound_expr} honestly rather than turning \Delta into a scalar multiplier!
    if re.search(r"\\Delta\s*\(", text):
        raise _UnsupportedAlgebraicError(
            "Unsupported difference operator applied to parenthesized expression '\\Delta(...)'."
        )
    for m_db in re.finditer(r"\\Delta\s*\{", text):
        end_b = _find_matching_brace(text, m_db.end() - 1)
        if end_b > m_db.end() - 1:
            inner = text[m_db.end() : end_b].strip()
            if not re.fullmatch(r"(?:\\[A-Za-z]+|[A-Za-z][A-Za-z0-9]*)", inner):
                raise _UnsupportedAlgebraicError(
                    f"Unsupported difference operator applied to compound expression '\\Delta{{{inner}}}'."
                )

    pfx = _DELTA_TOK if use_placeholder else "Delta_"
    out = text

    def _delta_greek(m: re.Match[str]) -> str:
        cmd = m.group(1)
        mapped = _GREEK_MAP.get(cmd)
        if mapped:
            return f" {pfx}{mapped}"
        return m.group(0)

    # Strictly paired braced vs unbraced Greek (NEVER optional \{? ... \}? that eats parent '}')
    out = re.sub(r"\\Delta\s*\{\s*\\([A-Za-z]+)\s*\}", _delta_greek, out)
    out = re.sub(r"\\Delta\s*\\([A-Za-z]+)", _delta_greek, out)
    # Strictly paired braced vs unbraced identifier
    out = re.sub(r"\\Delta\s*\{\s*([A-Za-z][A-Za-z0-9]*)\s*\}", rf" {pfx}\1", out)
    out = re.sub(r"\\Delta\s*([A-Za-z][A-Za-z0-9]*)", rf" {pfx}\1", out)
    return out


def normalize_latex_symbol(raw_sym: str) -> str:
    """Normalize a single LaTeX symbol token (such as Wikidata ``P7235`` entry) to an ASCII identifier."""
    s = raw_sym.strip()
    if not s:
        return ""
    s = _unwrap_legacy_tex_font_switches(s)
    s = re.sub(r"\\(?:displaystyle|textstyle|scriptstyle|left|right)\b", "", s)
    s = s.replace(r"\,", "").replace(r"\;", "").replace(r"\!", "").replace(r"\:", "")
    # Standard-state markers
    s = re.sub(r"\^\s*\{?\s*\\(?:ominus|circ|dagger|theta|zero)\s*\}?", "_std", s)
    s = re.sub(r"\^\s*\{?\s*\\prime\s*\}?", "_prime", s)
    s = re.sub(r"\^\s*\{?\s*\*\s*\}?", "_star", s)
    # \dot{Q} -> Q_dot, \bar{v} -> v_bar
    s = re.sub(r"\\dot\s*\{([A-Za-z0-9_]+)\}", r"\1_dot", s)
    s = re.sub(r"\\(?:bar|overline)\s*\{([A-Za-z0-9_]+)\}", r"\1_bar", s)
    s = _unwrap_text_wrappers(s)
    try:
        s = _replace_delta_prefixes(s)
    except _UnsupportedAlgebraicError:
        return ""
    for g_cmd, g_ascii in _GREEK_MAP.items():
        s = re.sub(rf"\\{g_cmd}(?![A-Za-z])", g_ascii, s)
    # Primes
    s = s.replace("''", "_p2").replace("'", "_prime")
    # Subscripts: x_{ab} -> x_ab, x_1 -> x_1
    s = re.sub(r"_\s*\{\s*([A-Za-z0-9_]+)\s*\}", r"_\1", s)
    s = re.sub(r"_\s*([A-Za-z0-9]+)", r"_\1", s)
    s = re.sub(r"\s+", "", s)
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s):
        return s
    return ""


def _parse_single_latex_side(
    latex_side: str,
    known_symbols: Set[str],
    *,
    is_lhs: bool = False,
) -> str:
    """Normalize one side of an algebraic LaTeX equality into ASCII with explicit ``*``."""
    s = latex_side.strip()

    # Standard-state / equilibrium / prime superscripts on symbols (braced so unbraced TeX subscript pass ignores them!)
    s = re.sub(r"\^\s*\{?\s*\\(?:ominus|circ|dagger)\s*\}?", "_{std}", s)
    s = re.sub(r"\^\s*\{?\s*\\prime\s*\}?", "_{prime}", s)
    s = re.sub(r"\^\s*\{?\s*\*\s*\}?", "_{star}", s)

    # \dot{x}, \bar{x}, \overline{x}, \tilde{x}
    s = re.sub(r"\\dot\s*\{([A-Za-z][A-Za-z0-9_]*)\}", r"\1_{dot}", s)
    s = re.sub(r"\\(?:bar|overline)\s*\{([A-Za-z][A-Za-z0-9_]*)\}", r"\1_{bar}", s)
    s = re.sub(r"\\tilde\s*\{([A-Za-z][A-Za-z0-9_]*)\}", r"\1_{tilde}", s)

    # \frac / \sqrt before wrapper unwrapping so nested \frac{\mathrm{...}}{...} stays grouped
    s = _replace_all_fracs(s)
    s = _replace_all_sqrts(s)

    # Formatting noise & delimiters
    s = re.sub(r"\\(?:displaystyle|textstyle|scriptstyle|left|right|big|Big|bigg|Bigg)(?![A-Za-z])", " ", s)
    s = re.sub(r"\\(?:quad|qquad|,|;|!|:|\s)", " ", s)
    s = s.replace(r"\cdot", " * ").replace(r"\times", " * ").replace("·", " * ").replace("×", " * ")
    s = s.replace("−", "-").replace("–", "-")
    s = s.replace("[", "(").replace("]", ")")

    # Unwrap \mathrm{...}, \text{...}, etc., recording multi-letter romanized names
    protected_multi: Set[str] = set(_ATOMIC_MULTI_IDS) | set(known_symbols)
    for m_rm in re.finditer(r"\\(?:mathrm|text|textrm|mathit|operatorname|mathsf)\s*\{([A-Za-z][A-Za-z0-9_ ]*)\}", s):
        tok_clean = re.sub(r"\s+", "_", m_rm.group(1).strip())
        if len(tok_clean) > 1:
            protected_multi.add(tok_clean)
    s = _unwrap_text_wrappers(s)

    # \Delta\lambda -> DeltaTOKlambda, \Delta v -> DeltaTOKv (placeholder keeps TeX Phase 1/2 subscripts exact!)
    s = _replace_delta_prefixes(s, use_placeholder=True)

    # Log with explicit base: \log_{b}(...) or \log_2 x^2
    def _rewrite_log_base(text_in: str) -> str:
        out = text_in
        for _ in range(16):
            m = re.search(r"\\log\s*_\s*(?:\{([^}]+)\}|([A-Za-z0-9]+))", out)
            if not m:
                break
            base = (m.group(1) or m.group(2) or "").strip()
            pos = m.end()
            while pos < len(out) and out[pos].isspace():
                pos += 1
            if pos < len(out) and out[pos] == "(":
                depth = 0
                end = -1
                for k in range(pos, len(out)):
                    if out[k] == "(":
                        depth += 1
                    elif out[k] == ")":
                        depth -= 1
                        if depth == 0:
                            end = k
                            break
                if end > pos:
                    inner = out[pos + 1 : end]
                    repl = f" log10({inner}) " if base == "10" else f" (ln({inner}) / ln({base})) "
                    out = out[: m.start()] + repl + out[end + 1 :]
                    continue
            # Unparenthesized atom with optional exponent (e.g. \log_2 x^2 -> (ln(x^2) / ln(2)))
            m_arg = re.match(
                r"\s*([A-Za-z0-9_\\]+(?:\s*_\s*(?:\{[^}]+\}|[A-Za-z0-9]))?(?:\s*\^\s*(?:\{[^}]+\}|[+-]?[A-Za-z0-9]+))?)",
                out[pos:],
            )
            if m_arg:
                inner = m_arg.group(1).strip()
                repl = f" log10({inner}) " if base == "10" else f" (ln({inner}) / ln({base})) "
                out = out[: m.start()] + repl + out[pos + m_arg.end() :]
                continue
            break
        return out

    s = _rewrite_log_base(s)

    # Replace trig/log/exp commands with spaced names
    for fn in ("sin", "cos", "tan", "ln", "log", "exp"):
        s = re.sub(rf"\\{fn}(?![A-Za-z])", f" {fn} ", s)

    # Replace Greek commands with spaced ASCII names (spaces prevent merging h\nu -> h nu)
    for g_cmd, g_ascii in _GREEK_MAP.items():
        s = re.sub(rf"\\{g_cmd}(?![A-Za-z])", f" {g_ascii} ", s)

    # Normalize superscript-before-subscript: v^2_1 -> v_1^2, v^{2}_{1} -> v_{1}^{2}
    s = re.sub(
        r"([A-Za-z][A-Za-z0-9_]*)\s*\^\s*(\{[^}]+\}|[A-Za-z0-9])\s*_\s*(\{[^}]+\}|[A-Za-z0-9])",
        r"\1_\3^\2",
        s,
    )

    # Primes attached to variables (braced so unbraced subscript rule ignores them): a' -> a_{prime}
    s = re.sub(r"([A-Za-z0-9_}])''", r"\1_{p2}", s)
    s = re.sub(r"([A-Za-z0-9_}])'", r"\1_{prime}", s)

    # Exact two-phase TeX subscript semantics:
    # Phase 1: Unbraced subscripts bind STRICTLY ONE character/token (m_1m_2 -> m_1 m_2, k_BT -> k_B T, v_0t -> v_0 t)
    #          while braced subscripts (Delta_{lambda}, E_{cell}, a_{prime}, Q_{dot}) are untouched because they start with '{'!
    # Phase 2: Braced subscripts flatten cleanly (including chained E_{cell}_{std} -> E_cell_std).
    s = re.sub(r"([A-Za-z0-9]+)\s+_", r"\1_", s)
    s = re.sub(r"([A-Za-z0-9]+)_\s*([A-Za-z0-9])(?=[A-Za-z0-9(])", r"\1_\2 ", s)
    s = re.sub(r"([A-Za-z0-9]+)_\s*([A-Za-z0-9])", r"\1_\2", s)
    for _ in range(4):
        s_next = re.sub(r"([A-Za-z0-9_]+)_\s*\{\s*([A-Za-z0-9_]+)\s*\}(?=[A-Za-z0-9(])", r"\1_\2 ", s)
        s_next = re.sub(r"([A-Za-z0-9_]+)_\s*\{\s*([A-Za-z0-9_]+)\s*\}", r"\1_\2", s_next)
        if s_next == s:
            break
        s = s_next

    # Restore DeltaTOK -> Delta_ after all TeX subscript & superscript-before-subscript rules complete
    s = s.replace(_DELTA_TOK, "Delta_")

    # Normalize braced exponents: x^{2} -> x^2, e^{-E_a/(R T)} -> e^(-E_a/(R T))
    for _ in range(64):
        idx = s.find("^{")
        if idx < 0:
            break
        end = _find_matching_brace(s, idx + 1)
        if end < 0:
            break
        inner = s[idx + 2 : end].strip()
        if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", inner):
            s = s[:idx] + f"^{inner}" + s[end + 1 :]
        else:
            s = s[:idx] + f"^({inner})" + s[end + 1 :]
    for _ in range(64):
        m_pw = re.search(r"\^\s*\{", s)
        if not m_pw:
            break
        b_idx = m_pw.end() - 1
        end = _find_matching_brace(s, b_idx)
        if end < 0:
            break
        inner = s[b_idx + 1 : end].strip()
        if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", inner):
            s = s[: m_pw.start()] + f"^{inner}" + s[end + 1 :]
        else:
            s = s[: m_pw.start()] + f"^({inner})" + s[end + 1 :]

    # Remaining curly braces (grouping `{a + b}`) -> parens
    s = s.replace("{", "(").replace("}", ")")

    # Tokenize into numbers, identifiers, operators, parens
    raw_tokens: List[Tuple[str, str]] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
        elif ch in "+-*/^(),":
            raw_tokens.append((ch, ch))
            i += 1
        elif ch.isdigit() or ch == ".":
            start = i
            while i < n and (s[i].isdigit() or s[i] == "."):
                i += 1
            raw_tokens.append(("NUM", s[start:i]))
        elif ch.isalpha() or ch == "_":
            start = i
            while i < n and (s[i].isalnum() or s[i] == "_"):
                i += 1
            raw_tokens.append(("ID", s[start:i]))
        else:
            raise _UnsupportedAlgebraicError(f"Unsupported symbol or character '{ch}' in LaTeX expression.")

    # Verify strictly balanced parentheses before any downstream transformation
    p_depth = 0
    for tk_k, _ in raw_tokens:
        if tk_k == "(":
            p_depth += 1
        elif tk_k == ")":
            p_depth -= 1
            if p_depth < 0:
                raise _UnsupportedAlgebraicError("Unbalanced closing parenthesis ')' in LaTeX expression.")
    if p_depth != 0:
        raise _UnsupportedAlgebraicError("Unbalanced opening parenthesis '(' in LaTeX expression.")

    # Reject LHS function-application notation such as `V(r) = -GM/r` or `B(\nu, T) = ...`
    # instead of silently converting `V(r)` into multiplication `V * r`!
    if is_lhs and len(raw_tokens) >= 4 and raw_tokens[0][0] == "ID" and raw_tokens[0][1].lower() not in _FUNC_NAMES:
        if raw_tokens[1][0] == "(" and raw_tokens[-1][0] == ")":
            # Verify outer parens close only at the very end and contain only variable list (no arithmetic ops)
            depth = 0
            closes_at_end = True
            for k_i in range(1, len(raw_tokens)):
                if raw_tokens[k_i][0] == "(":
                    depth += 1
                elif raw_tokens[k_i][0] == ")":
                    depth -= 1
                    if depth == 0 and k_i != len(raw_tokens) - 1:
                        closes_at_end = False
                        break
            inner_kinds = {tk[0] for tk in raw_tokens[2:-1]}
            if closes_at_end and inner_kinds and inner_kinds.issubset({"ID", ","}):
                raise _UnsupportedAlgebraicError(
                    f"Unsupported function-application notation '{raw_tokens[0][1]}(...)' on LHS; "
                    f"restate as a scalar algebraic variable."
                )

    # Any comma outside supported multi-arg functions (min/max aren't in LaTeX law functions) is unsupported
    if any(k == "," for k, _ in raw_tokens):
        raise _UnsupportedAlgebraicError("Unsupported comma-separated argument/tuple notation in algebraic law.")

    # Expand math-mode juxtaposed single-letter identifiers (e.g., GM -> G * M, RT -> R * T, Ae -> A * e)
    # ONLY when pure ASCII letters without underscores and NOT in protected_multi.
    expanded_tokens: List[Tuple[str, str]] = []
    for kind, text in raw_tokens:
        if (
            kind == "ID"
            and "_" not in text
            and text.isalpha()
            and len(text) >= 2
            and text not in protected_multi
            and text.lower() not in _FUNC_NAMES
        ):
            for idx_c, ch in enumerate(text):
                if idx_c > 0:
                    expanded_tokens.append(("*", "*"))
                expanded_tokens.append(("ID", ch))
        elif kind == "ID" and text.startswith("_"):
            raise _UnsupportedAlgebraicError(f"Detached subscript token '{text}' in LaTeX expression.")
        else:
            expanded_tokens.append((kind, text))

    # Wrap unparenthesized function arguments safely:
    # - `sin(x)` (already parenthesized) -> preserved
    # - `sin^2(theta)` or `sin^2 theta` (positive integer power) -> `(sin(theta))^2`
    # - `sin^-1` -> already rejected above (double-checked here!)
    # - `sin theta_1`, `ln Q_r`, `ln ((m_0)/(m_f))`, `sin 2 theta` (NUM + ID) -> wrapped cleanly
    # - `cos omega t` (unparenthesized multi-symbol product) -> REFUSED honestly as ambiguous!
    fn_wrapped: List[Tuple[str, str]] = []
    idx = 0
    m_len = len(expanded_tokens)
    while idx < m_len:
        kind, text = expanded_tokens[idx]
        if kind == "ID" and text.lower() in _FUNC_NAMES:
            fn_name = text.lower()
            pow_tokens: List[Tuple[str, str]] = []
            nxt = idx + 1
            if nxt + 1 < m_len and expanded_tokens[nxt][0] == "^":
                pow_tokens.append(expanded_tokens[nxt])
                if expanded_tokens[nxt + 1][0] == "(":
                    depth = 0
                    k = nxt + 1
                    while k < m_len:
                        pow_tokens.append(expanded_tokens[k])
                        if expanded_tokens[k][0] == "(":
                            depth += 1
                        elif expanded_tokens[k][0] == ")":
                            depth -= 1
                            if depth == 0:
                                k += 1
                                break
                        k += 1
                    nxt = k
                elif expanded_tokens[nxt + 1][0] == "-" and nxt + 2 < m_len:
                    pow_tokens.extend([expanded_tokens[nxt + 1], expanded_tokens[nxt + 2]])
                    nxt = nxt + 3
                else:
                    pow_tokens.append(expanded_tokens[nxt + 1])
                    nxt = nxt + 2
                # Refuse negative trig exponent (e.g. sin^(-1) -> arcsin, NOT 1/sin!)
                pow_str = "".join(t for _, t in pow_tokens).replace("(", "").replace(")", "")
                if fn_name in ("sin", "cos", "tan") and pow_str == "^-1":
                    raise _UnsupportedAlgebraicError(
                        f"Unsupported inverse trigonometric notation '{fn_name}^-1'."
                    )

            if nxt < m_len and expanded_tokens[nxt][0] == "(":
                depth = 0
                k = nxt
                arg_toks: List[Tuple[str, str]] = []
                while k < m_len:
                    arg_toks.append(expanded_tokens[k])
                    if expanded_tokens[k][0] == "(":
                        depth += 1
                    elif expanded_tokens[k][0] == ")":
                        depth -= 1
                        if depth == 0:
                            k += 1
                            break
                    k += 1
                if pow_tokens:
                    fn_wrapped.append(("(", "("))
                    fn_wrapped.append(("ID", fn_name))
                    fn_wrapped.extend(arg_toks)
                    fn_wrapped.append((")", ")"))
                    fn_wrapped.extend(pow_tokens)
                else:
                    fn_wrapped.append(("ID", fn_name))
                    fn_wrapped.extend(arg_toks)
                idx = k
                continue
            elif nxt < m_len and expanded_tokens[nxt][0] in ("ID", "NUM"):
                arg_toks = [expanded_tokens[nxt]]
                k = nxt + 1
                # Handle unambiguous numeric multiple like `\sin 2\theta` -> `sin(2 * theta)`
                if expanded_tokens[nxt][0] == "NUM" and k < m_len and expanded_tokens[k][0] == "ID" and expanded_tokens[k][1].lower() not in _FUNC_NAMES:
                    arg_toks.append(("*", "*"))
                    arg_toks.append(expanded_tokens[k])
                    k += 1
                # Optional exponent on that single argument atom
                if k + 1 < m_len and expanded_tokens[k][0] == "^":
                    arg_toks.append(expanded_tokens[k])
                    if expanded_tokens[k + 1][0] == "(":
                        depth = 0
                        k += 1
                        while k < m_len:
                            arg_toks.append(expanded_tokens[k])
                            if expanded_tokens[k][0] == "(":
                                depth += 1
                            elif expanded_tokens[k][0] == ")":
                                depth -= 1
                                if depth == 0:
                                    k += 1
                                    break
                            k += 1
                    else:
                        arg_toks.append(expanded_tokens[k + 1])
                        k += 2
                # If immediately followed by another non-function symbol/number (e.g. `\cos \omega t`),
                # grouping is genuinely ambiguous (`cos(omega*t)` vs `cos(omega)*t`) -> refuse honestly!
                if k < m_len:
                    nk, nt = expanded_tokens[k]
                    if nk in ("ID", "NUM") and not (nk == "ID" and nt.lower() in _FUNC_NAMES):
                        raise _UnsupportedAlgebraicError(
                            f"Ambiguous unparenthesized multi-factor argument after '{fn_name}' "
                            f"(wrap argument explicitly in parentheses)."
                        )
                if pow_tokens:
                    fn_wrapped.append(("(", "("))
                fn_wrapped.append(("ID", fn_name))
                fn_wrapped.append(("(", "("))
                fn_wrapped.extend(arg_toks)
                fn_wrapped.append((")", ")"))
                if pow_tokens:
                    fn_wrapped.append((")", ")"))
                    fn_wrapped.extend(pow_tokens)
                idx = k
                continue

        fn_wrapped.append((kind, text))
        idx += 1

    # Insert explicit '*' for implicit multiplication between adjacent value tokens
    final_tokens: List[Tuple[str, str]] = []
    for tk in fn_wrapped:
        if final_tokens:
            prev_k, prev_t = final_tokens[-1]
            curr_k, _ = tk
            prev_is_func = (prev_k == "ID" and prev_t.lower() in _FUNC_NAMES)
            prev_ends_val = (prev_k in ("NUM", ")") or (prev_k == "ID" and not prev_is_func))
            curr_starts_val = curr_k in ("NUM", "ID", "(")
            if prev_ends_val and curr_starts_val:
                if not (prev_is_func and curr_k == "("):
                    final_tokens.append(("*", "*"))
        final_tokens.append(tk)

    parts: List[str] = []
    for kind, text in final_tokens:
        if kind in ("+", "-", "*", "/"):
            parts.append(f" {text} ")
        else:
            parts.append(text)
    rendered = re.sub(r"\s+", " ", "".join(parts)).strip()
    rendered = rendered.replace("( ", "(").replace(" )", ")").replace(" ^ ", "^")
    return rendered


def latex_equation_to_algebraic(
    latex_expr: str,
    *,
    known_latex_symbols: Sequence[str] = (),
) -> LatexParseResult:
    """Convert an external scientific LaTeX equation into exact algebraic form.

    Refuses non-algebraic or ambiguous constructs (ODEs, PDEs, integrals, sums,
    vectors, matrices, inverse trig, LHS function definitions, inequalities)
    explicitly with ``supported=False`` and a clear reason.
    """
    raw = latex_expr.strip()
    if not raw:
        return LatexParseResult(supported=False, unsupported_reason="Empty LaTeX formula.", raw_latex=raw)

    s = raw
    for delim in ("$$", "$"):
        if s.startswith(delim) and s.endswith(delim) and len(s) >= 2 * len(delim):
            s = s[len(delim) : -len(delim)].strip()
    if s.startswith(r"\[") and s.endswith(r"\]"):
        s = s[2:-2].strip()
    if s.startswith(r"\(") and s.endswith(r"\)"):
        s = s[2:-2].strip()
    s = re.sub(r"\\(?:label|tag)\{[^}]*\}", "", s).strip()
    s = re.sub(r"[,.;]\s*$", "", s).strip()

    # Check unsupported constructs BEFORE any transformation (Zero Silent Stripping!)
    for pat, label in _UNSUPPORTED_LATEX_PATTERNS:
        if re.search(pat, s):
            return LatexParseResult(
                supported=False,
                unsupported_reason=f"Unsupported non-algebraic LaTeX construct: {label}.",
                raw_latex=raw,
            )
    # Defining identity \equiv -> '=' BEFORE \over so `p \equiv F \over A` scopes cleanly to RHS!
    s = re.sub(r"\\equiv(?![A-Za-z])", "=", s)

    # Normalize legacy TeX font switches ({\rm d}, {\rm g}, {\it x}) and infix \over -> \frac BEFORE ODE check
    # so `{dp \over dt}`, `\left(dp \over dt\right)`, and `{\rm d}p \over {\rm d}t` are refused identically!
    try:
        s = _unwrap_legacy_tex_font_switches(s)
        s = _replace_all_overs(s)
    except _UnsupportedAlgebraicError as exc:
        return LatexParseResult(
            supported=False,
            unsupported_reason=str(exc),
            raw_latex=raw,
        )
    if _contains_ode_fraction(s):
        return LatexParseResult(
            supported=False,
            unsupported_reason="Unsupported differential equation (ordinary derivative d/dx quotient).",
            raw_latex=raw,
        )

    if "=" not in s:
        return LatexParseResult(
            supported=False,
            unsupported_reason="Formula does not contain an equality '='.",
            raw_latex=raw,
        )

    known_ascii: Set[str] = set()
    for ks in known_latex_symbols:
        norm = normalize_latex_symbol(ks)
        if norm:
            known_ascii.add(norm)

    raw_sides = [seg.strip() for seg in s.split("=") if seg.strip()]
    if len(raw_sides) < 2:
        return LatexParseResult(
            supported=False,
            unsupported_reason="Equation must have non-empty LHS and RHS around '='.",
            raw_latex=raw,
        )

    try:
        parsed_sides = [
            _parse_single_latex_side(side, known_ascii, is_lhs=(idx_s == 0))
            for idx_s, side in enumerate(raw_sides)
        ]
    except _UnsupportedAlgebraicError as exc:
        return LatexParseResult(
            supported=False,
            unsupported_reason=str(exc),
            raw_latex=raw,
        )

    for side in parsed_sides:
        if "\\" in side:
            return LatexParseResult(
                supported=False,
                unsupported_reason=f"Unresolved LaTeX macro remained after normalization: '{side}'.",
                raw_latex=raw,
            )

    if len(parsed_sides) == 2:
        primary = f"{parsed_sides[0]} = {parsed_sides[1]}"
        alternates: List[str] = []
    else:
        pairs: List[str] = []
        for i_s in range(len(parsed_sides)):
            for j_s in range(i_s + 1, len(parsed_sides)):
                pairs.append(f"{parsed_sides[i_s]} = {parsed_sides[j_s]}")
        primary = pairs[0]
        alternates = pairs[1:]

    # Collect variable identifiers across all normalized sides
    # Keep 'e' if it was explicitly declared in known_latex_symbols (e.g. elementary charge!)
    all_eq_text = " = ".join(parsed_sides)
    syms: List[str] = []
    for m_id in re.finditer(r"[A-Za-z_][A-Za-z0-9_]*", all_eq_text):
        tok = m_id.group(0)
        if tok.lower() in _FUNC_NAMES or tok == "pi":
            continue
        if tok == "e" and "e" not in known_ascii:
            continue
        if tok not in syms:
            syms.append(tok)

    return LatexParseResult(
        supported=True,
        equation=primary,
        alternate_equations=tuple(alternates),
        symbols=tuple(syms),
        raw_latex=raw,
    )


__all__ = [
    "LatexParseResult",
    "latex_equation_to_algebraic",
    "normalize_latex_symbol",
]
