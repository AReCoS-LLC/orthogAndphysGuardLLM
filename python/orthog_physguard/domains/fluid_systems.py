# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Fluid Systems (Pump-and-Pipe Network) Domain Verification Package.

Checks first-principles fluid-mechanical invariants under stated assumptions:
  1. Operating limits (rho > 0, mu > 0, D > 0, L > 0, f > 0, 0 < eta_p <= 1, P_abs > 0)
  2. Dimensional-gated numeric consistency (never compares incompatible dimensions)
  3. Incompressible continuity (Q = A*v, m_dot = rho*Q; flags incompressible misuse)
  4. Extended Bernoulli energy balance & Darcy-Weisbach head loss (flags omitted h_f
     when inviscid=False and friction losses are present)
  5. Pump hydraulic vs shaft power & 2nd-law efficiency ceiling (P_shaft >= P_hyd)
  6. Reynolds number & laminar/turbulent friction regime consistency (flags f=64/Re when Re > 4000)
  7. Orthogonal component-role consistency (catches same-unit swapped pressures/velocities)
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Set

from ..expr_engine import ExpressionAnalysis, VariableSpec
from ..registry import EquipmentContext, StatePointSpec
from ..units import RationalDimVec
from .thermo_hvac import DomainCheckResult, DomainPackage, _KNOWN_EXACT_CONSTANTS, _get_val_si

_DENSITY_DIM = RationalDimVec.from_ints(1, -3, 0, 0, 0, 0, 0)
_VISC_DIM = RationalDimVec.from_ints(1, -1, -1, 0, 0, 0, 0)
_PRESS_DIM = RationalDimVec.from_ints(1, -1, -2, 0, 0, 0, 0)

_POSITIVE_FLUID_SYMBOLS = {
    "rho", "mu", "d", "d_pipe", "d_1", "d_2", "l_pipe", "g", "f_darcy", "a_pipe", "a_1", "a_2",
}


class FluidSystemsDomain(DomainPackage):
    """Pump-and-pipe fluid network physical invariant verifier."""

    name = "fluid_systems"
    description = (
        "Fluid Systems verification package for pump-and-pipe networks "
        "(Bernoulli + pump head + Darcy-Weisbach losses, continuity, pumping power, "
        "Reynolds regime consistency, gauge/absolute pressure, and orthogonal role binding)."
    )
    default_assumptions: Dict[str, Any] = {
        "incompressible": True,
        "steady_flow": True,
        "inviscid": False,         # real viscous pipe flow includes head loss h_f
        "flow_regime": "turbulent",
    }
    available_rules = (
        "operating_limits",
        "numeric_consistency",
        "continuity",
        "bernoulli_and_head_loss",
        "pump_power",
        "reynolds_regime",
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
                f"Unknown fluid_systems rule(s): {', '.join(sorted(unknown))}."
            )
            return res
        res.rules_applied = sorted(enabled)

        if "operating_limits" in enabled:
            self._check_operating_limits(variables, res)
        if "numeric_consistency" in enabled:
            self._check_numeric_consistency(equation, analysis, rel_tol, abs_tol, res)
        if "continuity" in enabled:
            self._check_continuity(analysis, variables, merged, res)
        if "bernoulli_and_head_loss" in enabled:
            self._check_bernoulli_and_loss(analysis, variables, merged, res)
        if "pump_power" in enabled:
            self._check_pump_power(variables, rel_tol, res)
        if "reynolds_regime" in enabled:
            self._check_reynolds_regime(equation, analysis, variables, res)
        if "role_consistency" in enabled:
            self._check_role_consistency(analysis, merged, res)

        self._collect_unverified_aspects(analysis, variables, res)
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
            if low in _POSITIVE_FLUID_SYMBOLS or dims in (_DENSITY_DIM, _VISC_DIM):
                if val <= 0.0:
                    res.detected_errors.append(f"Physical limit violation: '{sym}' = {val:g} SI must be strictly > 0.")
            if dims == _PRESS_DIM and not low.startswith(("dp", "delta_p")) and val <= 0.0:
                res.detected_errors.append(f"Physical limit violation: absolute pressure '{sym}' = {val:g} Pa must be > 0.")
            if low in ("eta_p", "eta_pump", "eta_hyd"):
                if val <= 0.0 or val > 1.0:
                    res.detected_errors.append(f"2nd-Law pump efficiency violation: '{sym}' = {val:g} must lie in (0, 1].")
        if checked and len(res.detected_errors) == err_before:
            res.satisfied_constraints.append("Fluid system operating limits & positive properties satisfied.")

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
            res.numerical_details.append("Numeric comparison skipped: unit-scale or gauge-pressure mismatch must be resolved first.")
            return
        if "=" not in equation or analysis.lhs_value_si is None or analysis.rhs_value_si is None:
            res.numerical_status = "unverified"
            res.numerical_details.append("Numeric recomputation skipped: one or more fluid variables lack numeric values.")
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

    def _check_continuity(
        self,
        analysis: ExpressionAnalysis,
        variables: Mapping[str, VariableSpec],
        assumptions: Mapping[str, Any],
        res: DomainCheckResult,
    ) -> None:
        used_low = {s.lower() for s in analysis.used_variables}
        if not bool(assumptions.get("incompressible", True)):
            if {"a_1", "v_1", "a_2", "v_2"}.issubset(used_low) and "rho" not in used_low and "rho_1" not in used_low:
                res.detected_errors.append(
                    "Compressible flow assumption violation: volumetric continuity A_1*v_1 = A_2*v_2 "
                    "omits density terms when incompressible=False."
                )

    def _check_bernoulli_and_loss(
        self,
        analysis: ExpressionAnalysis,
        variables: Mapping[str, VariableSpec],
        assumptions: Mapping[str, Any],
        res: DomainCheckResult,
    ) -> None:
        used_low = {s.lower() for s in analysis.used_variables}
        inviscid = bool(assumptions.get("inviscid", False))
        h_f = _get_val_si(variables, "h_f", "h_loss")
        if (not inviscid) and (h_f is not None and h_f > 0.0):
            has_bern = any(k in used_low for k in ("p_1", "p_suc")) and any(k in used_low for k in ("p_2", "p_dis"))
            if has_bern and ("h_f" not in used_low and "h_loss" not in used_low):
                res.detected_errors.append(
                    f"Viscous head-loss omission: Bernoulli energy balance omits head loss term h_f = {h_f:.4g} m "
                    "despite inviscid=False."
                )

    def _check_pump_power(
        self,
        variables: Mapping[str, VariableSpec],
        rel_tol: float,
        res: DomainCheckResult,
    ) -> None:
        p_hyd = _get_val_si(variables, "P_hyd")
        p_shaft = _get_val_si(variables, "P_shaft")
        if p_hyd is not None and p_shaft is not None:
            if p_shaft < p_hyd * (1.0 - rel_tol):
                res.detected_errors.append(
                    f"2nd-Law pump power violation: shaft power P_shaft ({p_shaft:.6g} W) < "
                    f"hydraulic power P_hyd ({p_hyd:.6g} W), implying eta_pump > 100%."
                )
            else:
                res.satisfied_constraints.append(
                    f"Pump 2nd-Law power balance satisfied (P_shaft = {p_shaft:.6g} W >= P_hyd = {p_hyd:.6g} W)."
                )

    def _check_reynolds_regime(
        self,
        equation: str,
        analysis: ExpressionAnalysis,
        variables: Mapping[str, VariableSpec],
        res: DomainCheckResult,
    ) -> None:
        re_val = _get_val_si(variables, "Re")
        used_low = {s.lower() for s in analysis.used_variables}
        if re_val is not None and "re" in used_low and "f_darcy" in used_low:
            if "64" in equation and re_val > 4000.0:
                res.detected_errors.append(
                    f"Flow-regime assumption violation: laminar Hagen-Poiseuille relation f = 64/Re "
                    f"applied in turbulent regime (Re = {re_val:.4g} > 4000)."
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
                    f"Orthogonal Cl(N,0) pump/pipe component-role verification passed for {len(req_roles)} required binding(s)."
                )
            else:
                res.detected_errors.extend(errs)

    def _collect_unverified_aspects(
        self,
        analysis: ExpressionAnalysis,
        variables: Mapping[str, VariableSpec],
        res: DomainCheckResult,
    ) -> None:
        # Exclude known fluid constants like 0.5, 2.0, 64.0 (laminar friction) when explicitly laminar
        known = _KNOWN_EXACT_CONSTANTS + (64.0,)
        suspicious = [
            c for c in analysis.dimensionless_multipliers
            if abs(c) not in (0.0, 1.0)
            and all(abs(abs(c) - k) > 1e-6 for k in known)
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


__all__ = ["FluidSystemsDomain"]
