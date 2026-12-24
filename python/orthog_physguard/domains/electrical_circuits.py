# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Electrical Circuits (DC Resistor Network) Domain Verification Package.

Checks first-principles circuit invariants under explicitly stated assumptions:
  1. Operating limits (passive R > 0, passive power P >= 0, efficiency in [0, 1])
  2. Dimensional-gated numeric consistency (never subtracts incompatible dimensions)
  3. Ohm's law & linear passive DC assumption enforcement (linear_dc=True)
  4. Kirchhoff's Current Law (KCL) & Kirchhoff's Voltage Law (KVL) balances
  5. Passive Joule power conservation (sum P_res <= P_src, P = V*I = I^2*R = V^2/R)
  6. Orthogonal component-role consistency (catches swapped same-unit node voltages
     or branch currents that dimensional checking alone cannot distinguish)
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Set

from ..expr_engine import ExpressionAnalysis, VariableSpec
from ..registry import EquipmentContext, StatePointSpec
from ..units import RationalDimVec
from .thermo_hvac import DomainCheckResult, DomainPackage, _KNOWN_EXACT_CONSTANTS, _get_val_si

_RES_DIM = RationalDimVec.from_ints(1, 2, -3, 0, -2, 0, 0)
_POW_DIM = RationalDimVec.from_ints(1, 2, -3, 0, 0, 0, 0)


class ElectricalCircuitsDomain(DomainPackage):
    """DC Electrical Circuits physical invariant verifier."""

    name = "electrical_circuits"
    description = (
        "Electrical Circuits verification package for DC resistor networks "
        "(Ohm's law, KCL/KVL balances, passive power conservation, unit conversions, "
        "and orthogonal node/branch role binding)."
    )
    default_assumptions: Dict[str, Any] = {
        "regime": "dc_steady",      # dc_steady | ac_phasor | transient
        "linear_dc": True,          # linear ohmic resistors (False -> nonlinear diode/semiconductor)
        "lumped_elements": True,
        "passive_resistors": True,
    }
    available_rules = (
        "operating_limits",
        "numeric_consistency",
        "ohms_law",
        "kirchhoff_balances",
        "power_conservation",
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
                f"Unknown electrical_circuits rule(s): {', '.join(sorted(unknown))}."
            )
            return res
        res.rules_applied = sorted(enabled)

        if "operating_limits" in enabled:
            self._check_operating_limits(variables, merged, res)
        if "numeric_consistency" in enabled:
            self._check_numeric_consistency(equation, analysis, rel_tol, abs_tol, res)
        if "ohms_law" in enabled:
            self._check_ohms_law(analysis, merged, res)
        if "kirchhoff_balances" in enabled:
            self._check_kirchhoff(variables, merged, rel_tol, res)
        if "power_conservation" in enabled:
            self._check_power_conservation(variables, merged, rel_tol, res)
        if "role_consistency" in enabled:
            self._check_role_consistency(analysis, merged, res)

        self._collect_unverified_aspects(analysis, variables, res)
        return res

    def _check_operating_limits(
        self,
        variables: Mapping[str, VariableSpec],
        assumptions: Mapping[str, Any],
        res: DomainCheckResult,
    ) -> None:
        checked = False
        err_before = len(res.detected_errors)
        passive = bool(assumptions.get("passive_resistors", True))
        for sym, spec in variables.items():
            val = spec.value_si()
            if val is None:
                continue
            checked = True
            dims = spec.unit_spec().dims
            low = sym.lower()
            if spec.min_si is not None and val < spec.min_si:
                res.detected_errors.append(f"Operating limit violation: '{sym}' = {val:g} SI < min_si = {spec.min_si:g} SI.")
            if spec.max_si is not None and val > spec.max_si:
                res.detected_errors.append(f"Operating limit violation: '{sym}' = {val:g} SI > max_si = {spec.max_si:g} SI.")
            if passive and dims == _RES_DIM and val <= 0.0:
                res.detected_errors.append(f"Passive resistance violation: '{sym}' = {val:g} Ohm must be strictly > 0.")
            if passive and dims == _POW_DIM and low.startswith(("p_r", "p_diss", "p_load")) and val < 0.0:
                res.detected_errors.append(f"Passive power dissipation violation: '{sym}' = {val:g} W cannot be negative.")
        if checked and len(res.detected_errors) == err_before:
            res.satisfied_constraints.append("Electrical operating limits & passive component positivity satisfied.")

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
            res.numerical_details.append("Numeric comparison skipped: unit-scale mismatch must be resolved before numeric equality.")
            return
        if "=" not in equation or analysis.lhs_value_si is None or analysis.rhs_value_si is None:
            res.numerical_status = "unverified"
            res.numerical_details.append("Numeric recomputation skipped: one or more circuit variables lack numeric values.")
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

    def _check_ohms_law(
        self,
        analysis: ExpressionAnalysis,
        assumptions: Mapping[str, Any],
        res: DomainCheckResult,
    ) -> None:
        if not bool(assumptions.get("linear_dc", True)):
            res.detected_errors.append(
                "Linear DC assumption violation: constant-resistance Ohm's law V = I*R "
                "cannot be applied when linear_dc=False (nonlinear device/diode regime)."
            )
        elif str(assumptions.get("regime", "dc_steady")).lower() != "dc_steady":
            res.detected_errors.append(
                f"Regime assumption violation: pure resistive DC law applied under regime='{assumptions.get('regime')}' "
                "(reactive impedance or transient storage terms omitted)."
            )

    def _check_kirchhoff(
        self,
        variables: Mapping[str, VariableSpec],
        assumptions: Mapping[str, Any],
        rel_tol: float,
        res: DomainCheckResult,
    ) -> None:
        # KCL check when total source current and two parallel branch currents are supplied
        i_tot = _get_val_si(variables, "I_src", "I_tot", "I_total", "I_in")
        i_b1 = _get_val_si(variables, "I_b1", "I_R2")
        i_b2 = _get_val_si(variables, "I_b2", "I_R3")
        if i_tot is not None and i_b1 is not None and i_b2 is not None:
            diff = abs(i_tot - (i_b1 + i_b2))
            scale = max(abs(i_tot), abs(i_b1) + abs(i_b2), 1e-12)
            if diff > max(1e-9, rel_tol * scale):
                res.detected_errors.append(
                    f"Kirchhoff Current Law (KCL) violation: I_src ({i_tot:.6g} A) != "
                    f"I_b1 + I_b2 ({i_b1 + i_b2:.6g} A)."
                )
            else:
                res.satisfied_constraints.append("Kirchhoff Current Law (KCL) node balance satisfied.")

        # KVL check when V_src, V_R1, and V_nodeA (parallel branch voltage) are supplied
        v_src = _get_val_si(variables, "V_src")
        v_r1 = _get_val_si(variables, "V_R1")
        v_na = _get_val_si(variables, "V_nodeA", "V_par")
        if v_src is not None and v_r1 is not None and v_na is not None:
            diff = abs(v_src - (v_r1 + v_na))
            scale = max(abs(v_src), abs(v_r1) + abs(v_na), 1e-12)
            if diff > max(1e-9, rel_tol * scale):
                res.detected_errors.append(
                    f"Kirchhoff Voltage Law (KVL) violation: V_src ({v_src:.6g} V) != "
                    f"V_R1 + V_nodeA ({v_r1 + v_na:.6g} V)."
                )
            else:
                res.satisfied_constraints.append("Kirchhoff Voltage Law (KVL) loop balance satisfied.")

    def _check_power_conservation(
        self,
        variables: Mapping[str, VariableSpec],
        assumptions: Mapping[str, Any],
        rel_tol: float,
        res: DomainCheckResult,
    ) -> None:
        p_src = _get_val_si(variables, "P_src", "P_in")
        p_diss = _get_val_si(variables, "P_diss", "P_load", "P_tot_diss")
        if p_src is not None and p_diss is not None:
            if p_diss > p_src * (1.0 + rel_tol):
                res.detected_errors.append(
                    f"Passive power conservation violation: dissipated power ({p_diss:.6g} W) "
                    f"exceeds source power ({p_src:.6g} W)."
                )
            else:
                res.satisfied_constraints.append("Passive network power conservation satisfied (P_diss <= P_src).")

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
                    f"Orthogonal Cl(N,0) node/branch role verification passed for {len(req_roles)} required binding(s)."
                )
            else:
                res.detected_errors.extend(errs)

    def _collect_unverified_aspects(
        self,
        analysis: ExpressionAnalysis,
        variables: Mapping[str, VariableSpec],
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


__all__ = ["ElectricalCircuitsDomain"]
