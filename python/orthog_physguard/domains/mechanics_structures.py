# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Mechanics & Structures Domain Verification Package.

Checks first-principles structural/mechanical invariants under stated assumptions:
  1. Operating limits & physical positivity (A > 0, I > 0, E > 0, sigma_y > 0, L > 0, m > 0, SF > 0)
  2. Dimensional-gated numeric consistency (never compares incompatible dimensions)
  3. Static equilibrium & cantilever/bracket reaction checks (regime == 'static')
  4. Axial/bending stress & elastic yield checks (sigma <= sigma_y under elastic_regime)
  5. Strain energy & kinetic energy checks (flagging elastic law misuse under plastic regime)
  6. Orthogonal component-role consistency (catches same-unit swapped component variables)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Set

from ..expr_engine import ExpressionAnalysis, VariableSpec
from ..registry import EquipmentContext, StatePointSpec
from ..units import RationalDimVec
from .thermo_hvac import DomainCheckResult, DomainPackage, _KNOWN_EXACT_CONSTANTS, _get_val_si

_STRESS_DIM = RationalDimVec.from_ints(1, -1, -2, 0, 0, 0, 0)
_FORCE_DIM = RationalDimVec.from_ints(1, 1, -2, 0, 0, 0, 0)
_MOMENT_DIM = RationalDimVec.from_ints(1, 2, -2, 0, 0, 0, 0)
_AREA_DIM = RationalDimVec.from_ints(0, 2, 0, 0, 0, 0, 0)
_INERTIA_DIM = RationalDimVec.from_ints(0, 4, 0, 0, 0, 0, 0)
_LENGTH_DIM = RationalDimVec.from_ints(0, 1, 0, 0, 0, 0, 0)
_MASS_DIM = RationalDimVec.from_ints(1, 0, 0, 0, 0, 0, 0)
_STIFF_DIM = RationalDimVec.from_ints(1, 0, -2, 0, 0, 0, 0)

_POSITIVE_MECH_SYMBOLS = {
    "a", "a_cs", "a_bolt", "a_rod", "a_flange", "i_xx", "i_yy", "j_polar",
    "l", "l_beam", "l_arm", "c_dist", "d_bolt", "e_mod", "g_mod", "sigma_y",
    "sf", "safety_factor", "k_spring", "m", "m_block", "m_cart",
}


class MechanicsStructuresDomain(DomainPackage):
    """Mechanics & Structures physical invariant verifier."""

    name = "mechanics_structures"
    description = (
        "Mechanics and Structures verification package (static equilibrium, axial/bending/torsional "
        "stress, elastic yield limits, strain/kinetic energy, and orthogonal component-role checks)."
    )
    default_assumptions: Dict[str, Any] = {
        "regime": "static",          # static | dynamic
        "elastic_regime": True,      # linear elastic Hookean material
        "small_deflections": True,
        "isotropic_homogeneous": True,
    }
    available_rules = (
        "operating_limits",
        "numeric_consistency",
        "static_equilibrium",
        "stress_and_yield",
        "energy_and_work",
        "role_consistency",
    )

    def check(
        self,
        equation: str,
        analysis: ExpressionAnalysis,
        variables: Mapping[str, VariableSpec],
        assumptions: Optional[Mapping[str, Any]] = None,
        rules: Optional[Sequence[str]] = None,
        *,
        equipment: Optional[EquipmentContext] = None,
        state_points: Optional[Mapping[str, StatePointSpec]] = None,
        rel_tol: float = 1e-3,
        abs_tol: float = 1e-9,
    ) -> DomainCheckResult:
        res = DomainCheckResult()
        merged = dict(self.default_assumptions)
        if assumptions:
            merged.update(assumptions)
        res.active_assumptions = {
            k: v for k, v in merged.items()
            if k not in ("orthogonal_store", "required_roles")
        }

        enabled: Set[str] = set(self.available_rules) if rules is None else set(rules)
        unknown = enabled - set(self.available_rules)
        if unknown:
            res.detected_errors.append(
                f"Unknown mechanics_structures rule(s): {', '.join(sorted(unknown))}."
            )
            return res
        res.rules_applied = sorted(enabled)

        if "operating_limits" in enabled:
            self._check_operating_limits(variables, res)
        if "numeric_consistency" in enabled:
            self._check_numeric_consistency(equation, analysis, rel_tol, abs_tol, res)
        if "static_equilibrium" in enabled:
            self._check_static_equilibrium(equation, analysis, variables, merged, rel_tol, res)
        if "stress_and_yield" in enabled:
            self._check_stress_and_yield(equation, analysis, variables, merged, rel_tol, res)
        if "energy_and_work" in enabled:
            self._check_energy_and_work(equation, analysis, variables, merged, res)
        if "role_consistency" in enabled:
            self._check_role_consistency(analysis, merged, res)

        self._collect_unverified_aspects(analysis, variables, merged, res)
        return res

    def _check_operating_limits(self, variables: Mapping[str, VariableSpec], res: DomainCheckResult) -> None:
        checked = False
        err_before = len(res.detected_errors)
        for sym, spec in variables.items():
            val = spec.value_si()
            if val is None:
                continue
            checked = True
            low = sym.lower()
            dims = spec.unit_spec().dims
            if spec.min_si is not None and val < spec.min_si:
                res.detected_errors.append(f"Operating limit violation: '{sym}' = {val:g} SI < min_si = {spec.min_si:g} SI.")
            if spec.max_si is not None and val > spec.max_si:
                res.detected_errors.append(f"Operating limit violation: '{sym}' = {val:g} SI > max_si = {spec.max_si:g} SI.")
            if low in _POSITIVE_MECH_SYMBOLS or dims in (_AREA_DIM, _INERTIA_DIM, _MASS_DIM, _STIFF_DIM):
                if val <= 0.0:
                    res.detected_errors.append(f"Physical limit violation: '{sym}' = {val:g} SI must be strictly > 0.")
        if checked and len(res.detected_errors) == err_before:
            res.satisfied_constraints.append("Mechanical operating limits & positive geometry/material properties satisfied.")

    def _check_numeric_consistency(
        self,
        equation: str,
        analysis: ExpressionAnalysis,
        rel_tol: float,
        abs_tol: float,
        res: DomainCheckResult,
    ) -> None:
        if not analysis.dimensional_consistent:
            res.numerical_status = "unverified"
            res.numerical_details.append("Numeric comparison skipped: dimensional mismatch prevents comparing incompatible quantities.")
            return
        if not analysis.unit_scale_consistent:
            res.numerical_status = "unverified"
            res.numerical_details.append("Numeric comparison skipped: unit-scale mismatch must be resolved first.")
            return
        if "=" not in equation or analysis.lhs_value_si is None or analysis.rhs_value_si is None:
            res.numerical_status = "unverified"
            res.numerical_details.append("Numeric recomputation skipped: one or more variables lack numeric values.")
            return
        lhs, rhs = analysis.lhs_value_si, analysis.rhs_value_si
        diff = abs(lhs - rhs)
        scale = max(abs(lhs), abs(rhs), 1e-12)
        if diff > max(abs_tol, rel_tol * scale):
            res.numerical_status = "failed"
            msg = (
                f"Numeric equation mismatch: LHS evaluates to {lhs:.6g} SI while RHS evaluates to "
                f"{rhs:.6g} SI (residual {diff:.4g} SI, relative error {diff / scale * 100.0:.2f}% > "
                f"rel_tol {rel_tol * 100.0:.2f}%)."
            )
            res.numerical_details.append(msg)
            res.detected_errors.append(msg)
        else:
            res.numerical_status = "passed"
            msg = f"Independent SI recomputation passed (LHS = {lhs:.6g} SI, RHS = {rhs:.6g} SI, rel_err = {diff / scale:.2e} <= {rel_tol:g})."
            res.numerical_details.append(msg)
            res.satisfied_constraints.append(msg)

    def _check_static_equilibrium(
        self,
        equation: str,
        analysis: ExpressionAnalysis,
        variables: Mapping[str, VariableSpec],
        assumptions: Mapping[str, Any],
        rel_tol: float,
        res: DomainCheckResult,
    ) -> None:
        regime = str(assumptions.get("regime", "static")).lower()
        used_low = {s.lower() for s in analysis.used_variables}
        # Flag static zero-net-force equation when dynamic acceleration is specified
        if regime == "dynamic":
            has_accel = any(k in used_low for k in ("a_acc", "accel", "a_x", "dv_dt", "f_net"))
            if not has_accel and any(k in used_low for k in ("f_applied", "r_wall", "f_tip")):
                res.detected_errors.append(
                    "Dynamic regime assumption violation: equation assumes static equilibrium "
                    "(zero inertial term m*a) despite regime='dynamic'."
                )
        else:
            f_tip = _get_val_si(variables, "F_tip", "F_load")
            r_wall = _get_val_si(variables, "R_wall", "R_support")
            l_beam = _get_val_si(variables, "L_beam", "L_arm")
            m_wall = _get_val_si(variables, "M_wall", "M_root")
            if f_tip is not None and r_wall is not None and "r_wall" in used_low:
                if abs(r_wall - f_tip) > max(1e-9, rel_tol * max(abs(r_wall), abs(f_tip), 1.0)):
                    res.detected_errors.append(
                        f"Static vertical force equilibrium violation: R_wall = {r_wall:.4g} N != F_tip = {f_tip:.4g} N."
                    )
                else:
                    res.satisfied_constraints.append("Static vertical force equilibrium satisfied (R_wall == F_tip).")
            if f_tip is not None and l_beam is not None and m_wall is not None and "m_wall" in used_low:
                expected_m = f_tip * l_beam
                if abs(m_wall - expected_m) > max(1e-9, rel_tol * max(abs(m_wall), abs(expected_m), 1.0)):
                    res.detected_errors.append(
                        f"Static cantilever root moment violation: M_wall = {m_wall:.4g} N*m != F_tip*L_beam = {expected_m:.4g} N*m."
                    )
                else:
                    res.satisfied_constraints.append("Static moment equilibrium satisfied (M_wall == F_tip * L_beam).")

    def _check_stress_and_yield(
        self,
        equation: str,
        analysis: ExpressionAnalysis,
        variables: Mapping[str, VariableSpec],
        assumptions: Mapping[str, Any],
        rel_tol: float,
        res: DomainCheckResult,
    ) -> None:
        elastic = bool(assumptions.get("elastic_regime", True))
        used_low = {s.lower() for s in analysis.used_variables}
        if not elastic and any(k in used_low for k in ("e_mod", "k_spring", "eps_strain", "sigma_b")):
            res.detected_errors.append(
                "Elasticity assumption violation: linear elastic stress/stiffness relation applied "
                "while elastic_regime=False (plastic/yielding regime requires elastoplastic model)."
            )
            return

        sigma_y = _get_val_si(variables, "sigma_y", "S_y")
        sf = _get_val_si(variables, "SF", "safety_factor")
        sigma_val = _get_val_si(variables, "sigma", "sigma_b", "sigma_axial", "sigma_bolt")
        if sf is not None and sf < 1.0 - rel_tol:
            res.detected_errors.append(
                f"Yield safety factor violation: SF = {sf:g} < 1.0 under elastic_regime=True "
                "(applied stress exceeds material yield strength)."
            )
        if sigma_val is not None and sigma_y is not None:
            allowable = min(sigma_y, sigma_y / sf) if (sf is not None and sf > 0) else sigma_y
            if abs(sigma_val) > allowable * (1.0 + rel_tol):
                res.detected_errors.append(
                    f"Yield / allowable stress violation: |sigma| = {abs(sigma_val):.4g} Pa exceeds "
                    f"allowable stress {allowable:.4g} Pa (sigma_y={sigma_y:.4g} Pa"
                    + (f", SF={sf:g}" if sf is not None else "") + ")."
                )
            else:
                res.satisfied_constraints.append(
                    f"Elastic yield check passed: |sigma| = {abs(sigma_val):.4g} Pa <= allowable {allowable:.4g} Pa."
                )

    def _check_energy_and_work(
        self,
        equation: str,
        analysis: ExpressionAnalysis,
        variables: Mapping[str, VariableSpec],
        assumptions: Mapping[str, Any],
        res: DomainCheckResult,
    ) -> None:
        used_low = {s.lower() for s in analysis.used_variables}
        if not bool(assumptions.get("elastic_regime", True)) and ("u_el" in used_low or "u_strain" in used_low):
            res.detected_errors.append(
                "Elastic strain energy relation U_el = 0.5*k*x^2 invalid when elastic_regime=False."
            )

    def _check_role_consistency(
        self,
        analysis: ExpressionAnalysis,
        assumptions: Mapping[str, Any],
        res: DomainCheckResult,
    ) -> None:
        store = assumptions.get("orthogonal_store")
        req_roles = assumptions.get("required_roles")
        if store is not None and req_roles:
            ok, errs = store.verify_equation_roles(analysis.used_variables, req_roles)
            if ok:
                res.satisfied_constraints.append(
                    f"Orthogonal Cl(N,0) component-role verification passed for {len(req_roles)} required binding(s)."
                )
            else:
                res.detected_errors.extend(errs)

    def _collect_unverified_aspects(
        self,
        analysis: ExpressionAnalysis,
        variables: Mapping[str, VariableSpec],
        assumptions: Mapping[str, Any],
        res: DomainCheckResult,
    ) -> None:
        suspicious = [
            c for c in analysis.dimensionless_multipliers
            if abs(c) not in (0.0, 1.0)
            and all(abs(abs(c) - k) > 1e-6 for k in _KNOWN_EXACT_CONSTANTS)
        ]
        if suspicious:
            res.unverified_aspects.append(
                f"Unverified dimensionless multiplier(s) {suspicious}: dimensional consistency cannot confirm arbitrary constants."
            )
        missing_vals = [s for s in analysis.used_variables if variables[s].value is None]
        if missing_vals:
            res.unverified_aspects.append(
                f"No numeric operating values provided for [{', '.join(missing_vals)}]; only symbolic/dimensional checks were evaluated."
            )


__all__ = ["MechanicsStructuresDomain"]
