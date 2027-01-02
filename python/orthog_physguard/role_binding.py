# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Orthogonal Component-Variable-Role Binding Store backed by Clifford Cl(N,0).

Demonstrates and enforces the central Orthog-PhysGuard mechanism across any
engineering domain:
  1. Encodes nested (component, role) -> symbol/value payload bindings into
     mutually orthogonal Clifford Cl(N,0) basis blades:
         S = sum_i e_{comp(i)} * (e_{role(i)} * v_i)
  2. Recovers any requested (component, role) payload via exact two-stage
     grade-1 back-product recovery:
         v_hat = < e_{role}^dagger < e_{comp}^dagger S >_2 >_1
     with exact zero algebraic crosstalk (0.00e+00 L2 error).
  3. Detects swapped component/role variable assignments EVEN WHEN two
     variables carry IDENTICAL SI physical units (a failure class that
     dimensional analysis alone cannot detect).
  4. Measures matched-payload interference against non-orthogonal / HRR / MAP
     superposition using the exact same payload vectors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import ast
import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .clifford import Multivector, recover_two_stage


@dataclass(frozen=True)
class RoleSlotConstraint:
    """Expression-tree positional & relational role constraint.

    Enforces NOT just that a role's bound symbol appears somewhere in the
    equation, but WHERE and HOW it participates in the AST — catching swaps
    even when BOTH same-unit variables appear in the same equation!

    Supported ``position`` values:
      - ``"lhs"``: symbol must appear on the left-hand side of ``=``
      - ``"rhs"``: symbol must appear on the right-hand side of ``=``
      - ``"numerator"``: symbol must appear in the numerator (positive exponent) on RHS
      - ``"denominator"``: symbol must appear in the denominator (negative exponent) on RHS
      - ``"paired_with"``: symbol must appear in the same multiplicative product term
        as the variable bound to ``partner_role`` (e.g. ``F_tip * L_beam`` catches
        ``M_wall = F_bolt * L_beam + F_tip * d_bolt`` even though both ``F_tip``
        and ``F_bolt`` are present!)
      - ``"positive_term"`` / ``"negative_term"``: additive sign polarity on RHS
        (e.g. ``dE_dt = Q_in - Q_loss`` catches ``dE_dt = Q_loss - Q_in``!)
    """

    component: str
    role: str
    position: str = "any"  # any | lhs | rhs | numerator | denominator | paired_with | positive_term | negative_term
    partner_role: Optional[Tuple[str, str]] = None


def _parse_equation_sides_ast(equation: str) -> Tuple[Optional[ast.AST], Optional[ast.AST], Optional[str]]:
    cleaned = equation.strip().replace("^", "**").replace("·", "*").replace("−", "-")
    if "=" in cleaned:
        lhs_s, rhs_s = cleaned.split("=", 1)
    else:
        lhs_s, rhs_s = "", cleaned
    try:
        lhs_tree = ast.parse(lhs_s.strip(), mode="eval").body if lhs_s.strip() else None
        rhs_tree = ast.parse(rhs_s.strip(), mode="eval").body if rhs_s.strip() else None
        return lhs_tree, rhs_tree, None
    except SyntaxError as exc:
        return None, None, f"AST parse failed for role-tree check: {exc}"


def _collect_ast_symbols(node: Optional[ast.AST]) -> Set[str]:
    if node is None:
        return set()
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _extract_signed_additive_terms(node: ast.AST, sign: int = 1) -> List[Tuple[int, ast.AST]]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _extract_signed_additive_terms(node.left, sign) + _extract_signed_additive_terms(node.right, sign)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub):
        return _extract_signed_additive_terms(node.left, sign) + _extract_signed_additive_terms(node.right, -sign)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return _extract_signed_additive_terms(node.operand, -sign)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _extract_signed_additive_terms(node.operand, sign)
    return [(sign, node)]


_MAX_DISTRIBUTED_TERMS = 64


def _extract_signed_term_symbol_sets(node: ast.AST, sign: int = 1) -> List[Tuple[int, Set[str]]]:
    """Expand additive terms distributively over products and rational numerators.

    Applying the algebraic distributive law (``A * (B - C) = +A*B - A*C`` and
    ``(B - C) / D = +B/D - C/D``) allows ``positive_term`` / ``negative_term``
    role constraints to verify sign polarity inside parenthesized thermodynamic
    differences such as ``m_dot * c_p * (T_sup - T_room)`` or ``m_dot_r * (h_in - h_out)``.
    """
    if isinstance(node, ast.Name):
        return [(sign, {node.id})]
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)) and not isinstance(node.value, bool) and node.value < 0:
            return [(-sign, set())]
        return [(sign, set())]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return _extract_signed_term_symbol_sets(node.operand, -sign)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _extract_signed_term_symbol_sets(node.operand, sign)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Add):
            return _extract_signed_term_symbol_sets(node.left, sign) + _extract_signed_term_symbol_sets(node.right, sign)
        if isinstance(node.op, ast.Sub):
            return _extract_signed_term_symbol_sets(node.left, sign) + _extract_signed_term_symbol_sets(node.right, -sign)
        if isinstance(node.op, ast.Mult):
            left_terms = _extract_signed_term_symbol_sets(node.left, 1)
            right_terms = _extract_signed_term_symbol_sets(node.right, 1)
            if len(left_terms) * len(right_terms) <= _MAX_DISTRIBUTED_TERMS:
                return [
                    (sign * s1 * s2, syms1 | syms2)
                    for s1, syms1 in left_terms
                    for s2, syms2 in right_terms
                ]
            return [(sign, _collect_ast_symbols(node))]
        if isinstance(node.op, ast.Div):
            den_terms = _extract_signed_term_symbol_sets(node.right, 1)
            den_sign = -1 if (den_terms and all(s == -1 for s, _ in den_terms)) else 1
            num_terms = _extract_signed_term_symbol_sets(node.left, sign * den_sign)
            den_syms = _collect_ast_symbols(node.right)
            if len(num_terms) == 1:
                s0, syms0 = num_terms[0]
                return [(s0, syms0 | den_syms)]
            all_num_syms: Set[str] = set()
            for _, syms in num_terms:
                all_num_syms |= syms
            pure_den_syms = den_syms - all_num_syms
            return [(s, syms | pure_den_syms) for s, syms in num_terms]
    return [(sign, _collect_ast_symbols(node))]


def _extract_num_den_factors(node: ast.AST, in_den: bool = False) -> Tuple[Set[str], Set[str]]:
    """Collect symbols appearing in numerator vs denominator positions of an AST subtree."""
    if isinstance(node, ast.Name):
        return (set(), {node.id}) if in_den else ({node.id}, set())
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _extract_num_den_factors(node.operand, in_den)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Mult):
            ln, ld = _extract_num_den_factors(node.left, in_den)
            rn, rd = _extract_num_den_factors(node.right, in_den)
            return ln | rn, ld | rd
        if isinstance(node.op, ast.Div):
            ln, ld = _extract_num_den_factors(node.left, in_den)
            rn, rd = _extract_num_den_factors(node.right, not in_den)
            return ln | rn, ld | rd
        if isinstance(node.op, ast.Pow):
            # Negative numeric exponent flips numerator/denominator role
            neg_exp = (
                isinstance(node.right, ast.UnaryOp)
                and isinstance(node.right.op, ast.USub)
            )
            return _extract_num_den_factors(node.left, (not in_den) if neg_exp else in_den)
    # For additive subexpressions or function calls, propagate current num/den side
    syms = _collect_ast_symbols(node)
    return (set(), syms) if in_den else (syms, set())


def _extract_pure_den_factors(node: ast.AST, in_den: bool = False) -> Set[str]:
    """Collect direct multiplicative denominator factors (excluding additive denominator sums).

    Distinguishes pure denominator placement (e.g. ``W_comp / Q_evap`` or ``Q_evap / Q_evap``)
    from rational ratios where a numerator quantity legitimately reappears inside an additive
    denominator sum (e.g. ``SHR = Q_sens / (Q_sens + Q_lat)``, ``V_out = V_in * R2 / (R1 + R2)``).
    """
    if isinstance(node, ast.Name):
        return {node.id} if in_den else set()
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _extract_pure_den_factors(node.operand, in_den)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Mult):
            return _extract_pure_den_factors(node.left, in_den) | _extract_pure_den_factors(node.right, in_den)
        if isinstance(node.op, ast.Div):
            return _extract_pure_den_factors(node.left, in_den) | _extract_pure_den_factors(node.right, not in_den)
        if isinstance(node.op, ast.Pow):
            neg_exp = isinstance(node.right, ast.UnaryOp) and isinstance(node.right.op, ast.USub)
            return _extract_pure_den_factors(node.left, (not in_den) if neg_exp else in_den)
    return set()


def _extract_product_clusters(node: ast.AST) -> List[Set[str]]:
    """Return symbol sets for each distributively expanded multiplicative monomial cluster."""
    if isinstance(node, ast.Name):
        return [{node.id}]
    if isinstance(node, ast.Constant):
        return [set()]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _extract_product_clusters(node.operand)
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return _extract_product_clusters(node.left) + _extract_product_clusters(node.right)
        if isinstance(node.op, ast.Mult):
            lc = _extract_product_clusters(node.left)
            rc = _extract_product_clusters(node.right)
            if len(lc) * len(rc) <= _MAX_DISTRIBUTED_TERMS:
                return [a | b for a in lc for b in rc]
            return [_collect_ast_symbols(node)]
        if isinstance(node.op, ast.Div):
            lc = _extract_product_clusters(node.left)
            rs = _collect_ast_symbols(node.right)
            return [a | rs for a in lc]
    return [_collect_ast_symbols(node)]


@dataclass(frozen=True)
class BoundRoleEntry:
    component: str
    role: str
    symbol: str
    unit: str
    value_si: Optional[float]
    payload: Tuple[float, ...]


@dataclass(frozen=True)
class RoleRecoveryResult:
    component: str
    role: str
    expected_symbol: str
    recovered_symbol: str
    exact_symbol_match: bool
    l2_error: float
    cosine_similarity: float
    max_crosstalk_interference: float
    unit: str
    expected_value_si: Optional[float]


def _l2_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def _l2_diff(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) * (x - y) for x, y in zip(a, b)))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na = _l2_norm(a)
    nb = _l2_norm(b)
    if na < 1e-15 or nb < 1e-15:
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)) / (na * nb))


class OrthogonalStructureStore:
    """Clifford Cl(N,0) nested component-role-variable superposition & verifier."""

    def __init__(self, payload_dim: int = 8, seed: int = 2026) -> None:
        if payload_dim < 2:
            raise ValueError(f"payload_dim must be >= 2, got {payload_dim}")
        self.payload_dim = payload_dim
        self._rng = random.Random(seed)
        self._components: Dict[str, int] = {}
        self._roles: Dict[str, int] = {}
        self._entries: Dict[Tuple[str, str], BoundRoleEntry] = {}
        self._symbol_to_key: Dict[str, Tuple[str, str]] = {}
        self._symbol_payloads: Dict[str, Tuple[float, ...]] = {}
        self._superposition: Optional[Multivector] = None
        self._comp_offset = 0
        self._role_offset = 0
        self._filler_offset = 0

    def bind(
        self,
        component: str,
        role: str,
        symbol: str,
        unit: str,
        value_si: Optional[float] = None,
    ) -> BoundRoleEntry:
        """Register a (component, role) -> (symbol, unit, value_si) binding."""
        if component not in self._components:
            self._components[component] = len(self._components)
        if role not in self._roles:
            self._roles[role] = len(self._roles)
        if symbol not in self._symbol_payloads:
            raw = [self._rng.gauss(0.0, 1.0) for _ in range(self.payload_dim)]
            nrm = _l2_norm(raw)
            if nrm < 1e-15:
                raw[0] = 1.0
                nrm = 1.0
            self._symbol_payloads[symbol] = tuple(x / nrm for x in raw)
        payload = self._symbol_payloads[symbol]
        entry = BoundRoleEntry(
            component=component,
            role=role,
            symbol=symbol,
            unit=unit,
            value_si=value_si,
            payload=payload,
        )
        self._entries[(component, role)] = entry
        self._symbol_to_key[symbol] = (component, role)
        self._superposition = None
        return entry

    def build_superposition(self) -> Multivector:
        """Assemble S = sum_{(c, r)} e_c * (e_r * v_{c,r}) in Euclidean Cl(N,0)."""
        n_comp = len(self._components)
        n_role = len(self._roles)
        self._comp_offset = 0
        self._role_offset = n_comp
        self._filler_offset = n_comp + n_role

        total = Multivector()
        for (comp, role), entry in self._entries.items():
            ec = Multivector.basis(self._comp_offset + self._components[comp])
            er = Multivector.basis(self._role_offset + self._roles[role])
            fv = Multivector()
            for j, coeff in enumerate(entry.payload):
                fv = fv + Multivector.basis(self._filler_offset + j, coeff)
            total = total + ec * (er * fv)
        self._superposition = total
        return total

    def query(self, component: str, role: str) -> RoleRecoveryResult:
        """Recover the bound payload for (component, role) via two-stage Cl(N,0) back-product."""
        if (component, role) not in self._entries:
            raise KeyError(f"No orthogonal binding registered for ({component!r}, {role!r})")
        if self._superposition is None:
            self.build_superposition()
        assert self._superposition is not None

        entry = self._entries[(component, role)]
        ec = Multivector.basis(self._comp_offset + self._components[component])
        er = Multivector.basis(self._role_offset + self._roles[role])
        rec_mv = recover_two_stage(ec, er, self._superposition)

        rec_vec = tuple(
            float(rec_mv.terms.get(1 << (self._filler_offset + j), 0.0))
            for j in range(self.payload_dim)
        )
        gt_vec = entry.payload
        l2_err = _l2_diff(rec_vec, gt_vec)
        cos_sim = _cosine(rec_vec, gt_vec)

        # Decode nearest symbol from registered symbol codebook
        best_sym = max(
            self._symbol_payloads.keys(),
            key=lambda s: _cosine(rec_vec, self._symbol_payloads[s]),
        )

        # Measure residual leakage onto orthogonal non-target filler coordinates (must be 0.0)
        max_crosstalk = max((abs(a - b) for a, b in zip(rec_vec, gt_vec)), default=0.0)

        return RoleRecoveryResult(
            component=component,
            role=role,
            expected_symbol=entry.symbol,
            recovered_symbol=best_sym,
            exact_symbol_match=(best_sym == entry.symbol),
            l2_error=l2_err,
            cosine_similarity=cos_sim,
            max_crosstalk_interference=max_crosstalk,
            unit=entry.unit,
            expected_value_si=entry.value_si,
        )

    def query_all(self) -> List[RoleRecoveryResult]:
        """Recover every bound (component, role) entry and measure exact recovery + interference."""
        self.build_superposition()
        return [self.query(c, r) for (c, r) in self._entries.keys()]

    def verify_equation_roles(
        self,
        used_variables: Sequence[str],
        required_bindings: Sequence[Tuple[str, str]],
    ) -> Tuple[bool, List[str]]:
        """Check whether an equation uses the exact symbol bound to each required (component, role).

        Catches swapped component/role assignments even when two variables have
        identical physical units (e.g., F_tip [N] vs F_bolt [N], I_b1 [A] vs I_b2 [A]).
        """
        used_set = set(used_variables)
        errors: List[str] = []
        for comp, role in required_bindings:
            rec = self.query(comp, role)
            expected_sym = rec.recovered_symbol
            if expected_sym not in used_set:
                # Check if a same-unit symbol from another component/role was substituted
                same_unit_others = [
                    sym for sym in used_set
                    if sym in self._symbol_to_key
                    and self._entries[self._symbol_to_key[sym]].unit == rec.unit
                    and self._symbol_to_key[sym] != (comp, role)
                ]
                if same_unit_others:
                    other_sym = sorted(same_unit_others)[0]
                    oc, orole = self._symbol_to_key[other_sym]
                    errors.append(
                        f"Orthogonal role mismatch (same-unit swap): required '{expected_sym}' "
                        f"for ({comp}.{role}) [{rec.unit}], but equation used '{other_sym}' "
                        f"from ({oc}.{orole}) [{rec.unit}]. Dimensional analysis alone cannot catch this."
                    )
                else:
                    errors.append(
                        f"Orthogonal role mismatch: required symbol '{expected_sym}' for "
                        f"({comp}.{role}) [{rec.unit}] is missing from the equation."
                    )
        return (len(errors) == 0), errors

    def verify_equation_role_tree(
        self,
        equation: str,
        slot_constraints: Sequence[RoleSlotConstraint],
    ) -> Tuple[bool, List[str]]:
        """Verify component-role bindings directly on the equation's AST.

        Unlike set-membership checks, catches positional, numerator/denominator,
        sign-polarity, and multiplicative-pairing swaps EVEN WHEN both same-unit
        variables appear in the same equation (e.g. ``M_wall = F_bolt*L_beam + F_tip*d_bolt``
        or ``COP_c = W_comp / Q_evap`` or ``dE_dt = Q_loss - Q_in``).
        """
        lhs_tree, rhs_tree, parse_err = _parse_equation_sides_ast(equation)
        if parse_err is not None:
            return False, [parse_err]

        lhs_syms = _collect_ast_symbols(lhs_tree)
        rhs_syms = _collect_ast_symbols(rhs_tree)
        all_syms = lhs_syms | rhs_syms

        rhs_num, rhs_den = _extract_num_den_factors(rhs_tree) if rhs_tree is not None else (set(), set())
        rhs_pure_den = _extract_pure_den_factors(rhs_tree) if rhs_tree is not None else set()
        rhs_signed_terms = _extract_signed_term_symbol_sets(rhs_tree) if rhs_tree is not None else []
        rhs_clusters = _extract_product_clusters(rhs_tree) if rhs_tree is not None else []
        lhs_clusters = _extract_product_clusters(lhs_tree) if lhs_tree is not None else []
        all_clusters = lhs_clusters + rhs_clusters

        errors: List[str] = []
        for slot in slot_constraints:
            rec = self.query(slot.component, slot.role)
            sym = rec.recovered_symbol
            pos = slot.position.lower()

            if pos == "any":
                if sym not in all_syms:
                    errors.append(
                        f"AST role error: expected '{sym}' for ({slot.component}.{slot.role}) [{rec.unit}] in equation."
                    )
            elif pos == "lhs":
                if sym not in lhs_syms:
                    errors.append(
                        f"AST role position error: '{sym}' ({slot.component}.{slot.role}) [{rec.unit}] "
                        f"must be on the LHS of '=' (found LHS={sorted(lhs_syms)})."
                    )
            elif pos == "rhs":
                if sym not in rhs_syms:
                    errors.append(
                        f"AST role position error: '{sym}' ({slot.component}.{slot.role}) [{rec.unit}] "
                        f"must appear on the RHS of '='."
                    )
            elif pos == "numerator":
                if sym not in rhs_num or sym in rhs_pure_den:
                    errors.append(
                        f"AST numerator/denominator swap: '{sym}' ({slot.component}.{slot.role}) [{rec.unit}] "
                        f"must be in the RHS numerator, not denominator (num={sorted(rhs_num)}, den={sorted(rhs_den)})."
                    )
            elif pos == "denominator":
                if sym not in rhs_den:
                    errors.append(
                        f"AST numerator/denominator swap: '{sym}' ({slot.component}.{slot.role}) [{rec.unit}] "
                        f"must be in the RHS denominator (num={sorted(rhs_num)}, den={sorted(rhs_den)})."
                    )
            elif pos == "paired_with":
                if slot.partner_role is None:
                    errors.append(f"RoleSlotConstraint for ({slot.component}.{slot.role}) with position='paired_with' requires partner_role.")
                    continue
                p_rec = self.query(slot.partner_role[0], slot.partner_role[1])
                p_sym = p_rec.recovered_symbol
                paired = any((sym in cl and p_sym in cl) for cl in all_clusters)
                if not paired:
                    errors.append(
                        f"AST term-pairing role swap: '{sym}' ({slot.component}.{slot.role}) [{rec.unit}] "
                        f"must be paired in the same product term as '{p_sym}' ({slot.partner_role[0]}.{slot.partner_role[1]}) [{p_rec.unit}]. "
                        f"Both symbols may be present in the equation, but in swapped structural positions."
                    )
            elif pos in ("positive_term", "negative_term"):
                want_sign = 1 if pos == "positive_term" else -1
                matched = any((sgn == want_sign and sym in syms) for sgn, syms in rhs_signed_terms)
                if not matched:
                    label = "positive (+)" if want_sign == 1 else "negative (-)"
                    errors.append(
                        f"AST sign-polarity role swap: '{sym}' ({slot.component}.{slot.role}) [{rec.unit}] "
                        f"must appear in a {label} additive term on the RHS."
                    )
            else:
                errors.append(f"Unknown RoleSlotConstraint position '{slot.position}'.")

        return (len(errors) == 0), errors

    def compare_matched_payload_interference(self, seed: int = 7) -> Dict[str, Any]:
        """Compare exact Cl(N,0) recovery vs matched-payload HRR & MAP VSA on this exact assembly."""
        import numpy as np

        results = self.query_all()
        k = len(results)
        d = self.payload_dim
        if k == 0:
            return {"k_bindings": 0, "payload_dim": d}

        payloads = np.array([self._entries[(r.component, r.role)].payload for r in results], dtype=np.float64)
        rng = np.random.default_rng(seed)

        # Exact Clifford Cl(N,0)
        cl_max_l2 = max(r.l2_error for r in results)
        cl_min_cos = min(r.cosine_similarity for r in results)
        cl_blades = len(self._superposition.terms) if self._superposition is not None else 0
        # Sparse storage accounting: 8-byte uint64 blade mask + 8-byte float64 coeff per active blade
        cl_bytes = cl_blades * 16

        # Matched-payload HRR & MAP at matched float budget D = max(d, k * d), using shared orthonormal
        # embedding E (D x d) so every method stores & recovers the EXACT SAME d-dimensional payloads!
        d_budget = max(d, k * d)
        q_mat, _ = np.linalg.qr(rng.standard_normal((d_budget, d)))
        emb = q_mat[:, :d]  # E^T E = I_d
        embedded = payloads @ emb.T  # (k, d_budget)

        # HRR circular convolution
        hrr_roles = rng.standard_normal((k, d_budget)) / math.sqrt(d_budget)
        sup_hrr = np.zeros(d_budget, dtype=np.float64)
        for i in range(k):
            sup_hrr += np.fft.irfft(np.fft.rfft(hrr_roles[i]) * np.fft.rfft(embedded[i]), n=d_budget)
        hrr_l2s, hrr_coss = [], []
        for i in range(k):
            k_inv = np.roll(hrr_roles[i][::-1], 1)
            rec_emb = np.fft.irfft(np.fft.rfft(k_inv) * np.fft.rfft(sup_hrr), n=d_budget)
            rec_d = rec_emb @ emb
            hrr_l2s.append(float(np.linalg.norm(rec_d - payloads[i])))
            hrr_coss.append(_cosine(rec_d, payloads[i]))

        # MAP bipolar VSA
        map_roles = rng.choice([-1.0, 1.0], size=(k, d_budget))
        sup_map = np.sum(map_roles * embedded, axis=0)
        map_l2s, map_coss = [], []
        for i in range(k):
            rec_d = (map_roles[i] * sup_map) @ emb
            map_l2s.append(float(np.linalg.norm(rec_d - payloads[i])))
            map_coss.append(_cosine(rec_d, payloads[i]))

        return {
            "k_bindings": k,
            "payload_dim": d,
            "matched_vector_dim": d_budget,
            "clifford_cl_n0": {
                "max_l2_error": cl_max_l2,
                "min_cosine": cl_min_cos,
                "exact_recovery_rate": sum(1 for r in results if r.exact_symbol_match) / k,
                "active_blades": cl_blades,
                "storage_bytes_with_indices": cl_bytes,
            },
            "hrr_matched_payload": {
                "mean_l2_error": round(float(np.mean(hrr_l2s)), 6),
                "min_cosine": round(float(min(hrr_coss)), 6),
                "storage_bytes": int(d_budget * 8),
            },
            "map_vsa_matched_payload": {
                "mean_l2_error": round(float(np.mean(map_l2s)), 6),
                "min_cosine": round(float(min(map_coss)), 6),
                "storage_bytes": int(d_budget * 8),
            },
        }


__all__ = [
    "BoundRoleEntry",
    "OrthogonalStructureStore",
    "RoleRecoveryResult",
    "RoleSlotConstraint",
]
