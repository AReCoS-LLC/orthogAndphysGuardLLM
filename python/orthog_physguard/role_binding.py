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

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .clifford import Multivector, recover_two_stage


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


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-15 or nb < 1e-15:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class OrthogonalStructureStore:
    """Clifford Cl(N,0) nested component-role-variable superposition & verifier."""

    def __init__(self, payload_dim: int = 8, seed: int = 2026) -> None:
        if payload_dim < 2:
            raise ValueError(f"payload_dim must be >= 2, got {payload_dim}")
        self.payload_dim = payload_dim
        self._rng = np.random.default_rng(seed)
        self._components: Dict[str, int] = {}
        self._roles: Dict[str, int] = {}
        self._entries: Dict[Tuple[str, str], BoundRoleEntry] = {}
        self._symbol_to_key: Dict[str, Tuple[str, str]] = {}
        self._symbol_payloads: Dict[str, np.ndarray] = {}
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
            vec = self._rng.standard_normal(self.payload_dim)
            vec = vec / np.linalg.norm(vec)
            self._symbol_payloads[symbol] = vec
        payload = tuple(float(x) for x in self._symbol_payloads[symbol])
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

        rec_vec = np.array(
            [rec_mv.terms.get(1 << (self._filler_offset + j), 0.0) for j in range(self.payload_dim)],
            dtype=np.float64,
        )
        gt_vec = np.array(entry.payload, dtype=np.float64)
        l2_err = float(np.linalg.norm(rec_vec - gt_vec))
        cos_sim = _cosine(rec_vec, gt_vec)

        # Decode nearest symbol from registered symbol codebook
        best_sym = max(
            self._symbol_payloads.keys(),
            key=lambda s: _cosine(rec_vec, self._symbol_payloads[s]),
        )

        # Measure residual leakage onto orthogonal non-target filler coordinates (must be 0.0)
        residual = rec_vec - gt_vec
        max_crosstalk = float(np.max(np.abs(residual)))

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

    def compare_matched_payload_interference(self, seed: int = 7) -> Dict[str, Any]:
        """Compare exact Cl(N,0) recovery vs matched-payload HRR & MAP VSA on this exact assembly."""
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
]
