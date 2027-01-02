# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Thermodynamics, Heat Transfer, and HVAC-R Domain Verification Package.

Checks first-principles physical constraints under explicitly stated modeling
assumptions and equipment context:
  1. Operating limits & physical positivity (T > 0 K, P > 0 Pa, 0 <= eps <= 1,
     positive geometry/transport properties, caller-defined min_si/max_si bounds)
  2. Numeric equality / algebraic residual verification with exposed tolerances
  3. 1st-Law mass & energy balances + Steady-state vs Transient storage terms
  4. Compressor power, pressure ratio, and isentropic/mechanical efficiency rules
  5. 2nd-Law Carnot ceilings (COP_c, COP_h, COP_h == COP_c + 1, eta_th)
  6. Heat-exchanger LMTD, pinch, temperature-cross, and non-counterflow F-factor
  7. Empirical convection correlation validity ranges (Dittus-Boelter Re/Pr)
  8. Optional CoolProp refrigerant state-point & compressor isentropic checks
  9. Honest reporting of unverified aspects (arbitrary dimensionless multipliers,
     unverified assumptions, missing numeric operating points)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from ..expr_engine import ExpressionAnalysis, VariableSpec, _isAnalyticalConstant
from ..properties.coolprop_bridge import verify_compressor_coolprop, verify_state_points_coolprop
from ..registry import EquipmentContext, StatePointSpec
from ..units import RationalDimVec


@dataclass
class DomainCheckResult:
    satisfied_constraints: List[str] = field(default_factory=list)
    detected_errors: List[str] = field(default_factory=list)
    unverified_aspects: List[str] = field(default_factory=list)
    active_assumptions: Dict[str, Any] = field(default_factory=dict)
    rules_applied: List[str] = field(default_factory=list)
    numerical_status: str = "unverified"  # passed | failed | unverified
    numerical_details: List[str] = field(default_factory=list)
    coolprop_properties: Dict[str, Dict[str, float]] = field(default_factory=dict)


class DomainPackage:
    """Base interface for plug-in engineering domain verification packages."""

    name: str = "base"
    description: str = ""
    default_assumptions: Dict[str, Any] = {}
    available_rules: Tuple[str, ...] = ()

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
        raise NotImplementedError


_TEMP_DIM = RationalDimVec.from_ints(0, 0, 0, 1, 0, 0, 0)
_PRESS_DIM = RationalDimVec.from_ints(1, -1, -2, 0, 0, 0, 0)
_AREA_DIM = RationalDimVec.from_ints(0, 2, 0, 0, 0, 0, 0)
_MASS_FLOW_DIM = RationalDimVec.from_ints(1, 0, -1, 0, 0, 0, 0)
_HTC_DIM = RationalDimVec.from_ints(1, 0, -3, -1, 0, 0, 0)
_KTH_DIM = RationalDimVec.from_ints(1, 1, -3, -1, 0, 0, 0)
_CP_DIM = RationalDimVec.from_ints(0, 2, -2, -1, 0, 0, 0)

_POSITIVE_SYMBOLS: Set[str] = {
    "a", "a_area", "area", "u", "u_overall", "h_conv", "h_c", "k_th", "k",
    "l", "l_char", "d", "d_h", "r_pipe", "c_p", "cp", "cv", "c_v",
    "rho", "mu", "nu", "sigma_sb",
}
_UNIT_INTERVAL_SYMBOLS: Set[str] = {
    "eps_rad", "emissivity", "epsilon", "eps_hx", "eta", "eta_is", "eta_mech",
    "eta_th", "eta_vol", "f_lmtd", "f_corr", "x_quality", "x_q", "rh", "phi_rh",
}
_HUMIDITY_RATIO_SYMBOLS: Set[str] = {
    "w_hum", "w_air", "w_in", "w_out", "w_sup", "w_room", "w_ra", "w_sa", "omega_hum",
}
_STORAGE_SYMBOLS: Set[str] = {
    "de_dt", "du_dt", "dm_dt", "dt_dt", "dq_storage", "m_cv", "c_th", "d_e_dt", "d_u_dt",
}
_DIFF_TEMP_PREFIXES = ("dt", "delta_t", "deltat", "lmtd", "mtd")
_DIFF_PRESS_PREFIXES = ("dp", "delta_p", "deltap")
_KNOWN_EXACT_CONSTANTS = (
    0.5, 1.0 / 3.0, 2.0, 3.0, 4.0, 8.0, 12.0,
    math.pi, 2.0 * math.pi, 4.0 * math.pi, math.pi ** 2,
)


def checkNumericConsistencyShared(
    equation: str,
    analysis: ExpressionAnalysis,
    rel_tol: float,
    abs_tol: float,
    res: DomainCheckResult,
) -> None:
    """Evaluate Stage 3 numeric equality under the matched unit convention (quantity SI or numeric_value raw)."""
    if not analysis.dimensional_consistent:
        res.numerical_status = "unverified"
        res.numerical_details.append(
            "Numeric comparison skipped: dimensional mismatch prevents meaningful comparison "
            "across incompatible physical dimensions."
        )
        return

    if not analysis.unit_scale_consistent:
        res.numerical_status = "unverified"
        res.numerical_details.append(
            "Numeric comparison skipped: unit-scale or reference-convention mismatch must be "
            "resolved before evaluating numeric equality."
        )
        return

    conv = analysis.unitConventionMatched or "coherent_si"
    if conv == "numeric_value":
        lhs, rhs = analysis.lhsValueRaw, analysis.rhsValueRaw
        unitTag = "stated units (numeric_value convention)"
    else:
        lhs, rhs = analysis.lhs_value_si, analysis.rhs_value_si
        unitTag = f"SI ({conv} convention)"

    if "=" not in equation or lhs is None or rhs is None:
        res.numerical_status = "unverified"
        res.numerical_details.append(
            "Numeric recomputation skipped: one or more equation variables lack numeric values."
        )
        return

    diff = abs(lhs - rhs)
    scale = max(abs(lhs), abs(rhs), 1e-12)
    if diff > max(abs_tol, rel_tol * scale):
        res.numerical_status = "failed"
        msg = (
            f"Numeric equation mismatch: LHS evaluates to {lhs:.6g} {unitTag} while RHS evaluates to "
            f"{rhs:.6g} {unitTag} (residual {diff:.4g}, relative error {diff / scale * 100.0:.2f}% > "
            f"rel_tol {rel_tol * 100.0:.2f}%)."
        )
        res.numerical_details.append(msg)
        res.detected_errors.append(msg)
    else:
        res.numerical_status = "passed"
        msg = (
            f"Independent recomputation passed under {conv} convention "
            f"(LHS = {lhs:.6g}, RHS = {rhs:.6g} in {unitTag}, rel_err = {diff / scale:.2e} <= {rel_tol:g})."
        )
        res.numerical_details.append(msg)
        res.satisfied_constraints.append(msg)


def findUnverifiedMultipliers(
    analysis: ExpressionAnalysis,
    *,
    extraExact: Sequence[float] = (),
) -> List[float]:
    """Identify unexplained non-analytical dimensionless multipliers.

    When the equation matched via ``numeric_value`` convention (non-coherent stated units with
    verified literal conversion factors), literal conversion factors are already verified by
    Stage 3 and are not flagged as unexplained empirical constants.
    """
    if analysis.unitConventionMatched == "numeric_value":
        return []
    out: List[float] = []
    for mult in analysis.dimensionless_multipliers:
        if _isAnalyticalConstant(mult):
            continue
        if any(math.isclose(abs(mult), c, rel_tol=1e-3) for c in extraExact):
            continue
        out.append(mult)
    return out


def _get_val_si(variables: Mapping[str, VariableSpec], *names: str) -> Optional[float]:
    for n in names:
        if n in variables:
            v = variables[n].value_si()
            if v is not None:
                return v
    return None


def _lhs_symbol(equation: str) -> Optional[str]:
    if "=" not in equation:
        return None
    lhs = equation.split("=", 1)[0].strip()
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", lhs):
        return lhs
    return None


class ThermoHVACDomain(DomainPackage):
    """Thermodynamics, Heat Transfer, and HVAC-R physical verification package."""

    name = "thermo_hvac"
    description = (
        "Thermodynamics, Heat Transfer, and HVAC-R physical invariant checker "
        "(1st/2nd Law, steady-state vs transient storage, compressor efficiency, "
        "Carnot COP ceilings, HX LMTD/pinch/F-factor, operating limits, correlation "
        "ranges, and optional CoolProp refrigerant verification)."
    )
    default_assumptions: Dict[str, Any] = {
        "steady_state": True,
        "regime": "steady_state",  # steady_state | transient
        "adiabatic_shell": True,
        "flow_arrangement": "counterflow",  # counterflow | parallel | crossflow | shell_and_tube | unspecified
        "single_phase": True,
        "constant_cp": True,
        "neglect_ke_pe": True,
    }
    available_rules = (
        "operating_limits",
        "numeric_consistency",
        "energy_balance",
        "transient_regime",
        "compressor",
        "second_law_carnot",
        "hx_thermodynamics",
        "correlations",
        "coolprop_properties",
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
        if equipment is not None:
            merged["regime"] = equipment.regime
            merged["steady_state"] = (equipment.regime == "steady_state")
            if equipment.refrigerant and "refrigerant" not in merged:
                merged["refrigerant"] = equipment.refrigerant
        else:
            # Synchronize steady_state and regime consistently
            if "regime" in (assumptions or {}):
                merged["steady_state"] = (str(merged["regime"]).lower() == "steady_state")
            elif "steady_state" in (assumptions or {}):
                merged["regime"] = "steady_state" if bool(merged["steady_state"]) else "transient"

        res.active_assumptions = {
            k: v for k, v in merged.items()
            if k not in ("orthogonal_store", "required_roles")
        }

        enabled: Set[str] = set(self.available_rules) if rules is None else set(rules)
        unknown_rules = enabled - set(self.available_rules)
        if unknown_rules:
            res.detected_errors.append(
                f"Unknown thermo_hvac rule(s): {', '.join(sorted(unknown_rules))}. "
                f"Available rules: {', '.join(self.available_rules)}."
            )
            return res
        res.rules_applied = sorted(enabled)

        if "operating_limits" in enabled:
            self._check_operating_limits(variables, res)
        if "numeric_consistency" in enabled:
            self._check_numeric_consistency(equation, analysis, rel_tol, abs_tol, res)
        if "energy_balance" in enabled:
            self._check_energy_and_mass_balances(equation, analysis, variables, merged, rel_tol, abs_tol, res)
        if "transient_regime" in enabled:
            self._check_transient_regime(equation, analysis, variables, merged, equipment, res)
        if "compressor" in enabled:
            self._check_compressor(variables, rel_tol, res)
        if "second_law_carnot" in enabled:
            self._check_second_law_carnot(equation, analysis, variables, res)
        if "hx_thermodynamics" in enabled:
            self._check_hx_thermodynamics(equation, analysis, variables, merged, equipment, res)
        if "correlations" in enabled:
            self._check_correlations(equation, analysis, variables, res)
        if "coolprop_properties" in enabled:
            self._check_coolprop(variables, merged, equipment, state_points, max(rel_tol, 1e-2), abs_tol, res)
        if "role_consistency" in enabled:
            store = merged.get("orthogonal_store")
            req_roles = merged.get("required_roles")
            if store is not None and req_roles:
                ok, errs = store.verify_equation_roles(analysis.used_variables, req_roles)
                if ok:
                    res.satisfied_constraints.append(
                        f"Orthogonal Cl(N,0) component-role verification passed for {len(req_roles)} required binding(s)."
                    )
                else:
                    res.detected_errors.extend(errs)

        self._collect_unverified_aspects(equation, analysis, variables, merged, res)
        return res

    def _check_operating_limits(
        self, variables: Mapping[str, VariableSpec], res: DomainCheckResult
    ) -> None:
        checked_any = False
        err_before = len(res.detected_errors)
        for sym, spec in variables.items():
            val_si = spec.value_si()
            if val_si is None:
                continue
            checked_any = True
            uspec = spec.unit_spec()
            low = sym.lower()

            if spec.min_si is not None and val_si < spec.min_si:
                res.detected_errors.append(
                    f"Operating limit violation: '{sym}' = {val_si:g} SI is below min_si = {spec.min_si:g} SI."
                )
            if spec.max_si is not None and val_si > spec.max_si:
                res.detected_errors.append(
                    f"Operating limit violation: '{sym}' = {val_si:g} SI exceeds max_si = {spec.max_si:g} SI."
                )

            is_diff_ref = spec.reference_convention.lower() == "difference"
            if (
                uspec.dims == _TEMP_DIM
                and not is_diff_ref
                and not low.startswith(_DIFF_TEMP_PREFIXES)
                and uspec.symbol not in ("dK", "dC", "dF")
            ):
                if val_si <= 0.0:
                    res.detected_errors.append(
                        f"3rd-Law / absolute temperature violation: '{sym}' = {spec.value:g} {spec.unit} "
                        f"({val_si:g} K) must be strictly > 0 K."
                    )

            if uspec.dims == _PRESS_DIM and not is_diff_ref and not low.startswith(_DIFF_PRESS_PREFIXES):
                if val_si <= 0.0:
                    res.detected_errors.append(
                        f"Physical limit violation: absolute pressure '{sym}' = {val_si:g} Pa must be > 0 Pa."
                    )

            if low in _POSITIVE_SYMBOLS or uspec.dims in (_AREA_DIM, _HTC_DIM, _KTH_DIM, _CP_DIM):
                if val_si <= 0.0:
                    res.detected_errors.append(
                        f"Physical limit violation: '{sym}' = {val_si:g} SI must be strictly positive (> 0)."
                    )

            if uspec.dims == _MASS_FLOW_DIM and val_si < 0.0:
                res.detected_errors.append(
                    f"Physical limit violation: mass flow rate '{sym}' = {val_si:g} kg/s cannot be negative."
                )

            if low in _UNIT_INTERVAL_SYMBOLS and uspec.dims.is_dimensionless():
                if val_si < 0.0 or val_si > 1.0:
                    res.detected_errors.append(
                        f"Physical bound violation: '{sym}' = {val_si:g} must lie in [0, 1]."
                    )

            if (low in _HUMIDITY_RATIO_SYMBOLS or (low == "w" and uspec.dims.is_dimensionless())) and uspec.dims.is_dimensionless():
                if val_si < 0.0:
                    res.detected_errors.append(
                        f"Physical mass-conservation violation: humidity ratio '{sym}' = {val_si:g} cannot be negative."
                    )

        if checked_any and len(res.detected_errors) == err_before:
            res.satisfied_constraints.append(
                "Operating limits & physical positivity satisfied for all supplied numeric variables."
            )

    def _check_numeric_consistency(
        self,
        equation: str,
        analysis: ExpressionAnalysis,
        rel_tol: float,
        abs_tol: float,
        res: DomainCheckResult,
    ) -> None:
        checkNumericConsistencyShared(equation, analysis, rel_tol, abs_tol, res)

    def _check_energy_and_mass_balances(
        self,
        equation: str,
        analysis: ExpressionAnalysis,
        variables: Mapping[str, VariableSpec],
        assumptions: Mapping[str, Any],
        rel_tol: float,
        abs_tol: float,
        res: DomainCheckResult,
    ) -> None:
        steady = bool(assumptions.get("steady_state", True))
        adiabatic = bool(assumptions.get("adiabatic_shell", True))
        single_phase = bool(assumptions.get("single_phase", True))

        used_low = {s.lower() for s in analysis.used_variables}
        if not single_phase and ("c_p" in used_low or "cp" in used_low):
            has_latent = bool(used_low & {"h_fg", "h_in", "h_out", "dh", "delta_h", "x_quality"})
            if not has_latent:
                res.detected_errors.append(
                    "Thermodynamic model error under single_phase=False: sensible heat formula using 'c_p' "
                    "cannot describe two-phase boiling/condensation without latent enthalpy ('h_fg' or 'h_out - h_in')."
                )

        if steady and adiabatic:
            q_hot = _get_val_si(variables, "Q_hot", "Q_dot_hot", "Q_h")
            q_cold = _get_val_si(variables, "Q_cold", "Q_dot_cold", "Q_c")
            if q_hot is not None and q_cold is not None:
                denom = max(abs(q_hot), abs(q_cold), 1e-12)
                rel = abs(q_hot - q_cold) / denom
                if rel > rel_tol:
                    res.detected_errors.append(
                        f"1st-Law HX energy balance violation (steady_state=True, adiabatic_shell=True): "
                        f"Q_hot = {q_hot:g} W != Q_cold = {q_cold:g} W ({rel * 100.0:.2f}% imbalance)."
                    )
                else:
                    res.satisfied_constraints.append(
                        f"1st-Law adiabatic HX energy balance satisfied (Q_hot = Q_cold = {q_hot:g} W)."
                    )

        if steady:
            q_cond = _get_val_si(variables, "Q_cond", "Q_dot_cond", "Q_H")
            q_evap = _get_val_si(variables, "Q_evap", "Q_dot_evap", "Q_L")
            w_comp = _get_val_si(variables, "W_comp", "W_dot_comp", "W_in", "W_dot")
            if q_cond is not None and q_evap is not None and w_comp is not None:
                expected = q_evap + w_comp
                denom = max(abs(q_cond), abs(expected), 1e-12)
                rel = abs(q_cond - expected) / denom
                if rel > rel_tol:
                    res.detected_errors.append(
                        f"1st-Law cycle energy balance violation: Q_cond ({q_cond:g} W) must equal "
                        f"Q_evap + W_comp ({q_evap:g} + {w_comp:g} = {expected:g} W)."
                    )
                else:
                    res.satisfied_constraints.append(
                        f"1st-Law cycle energy balance satisfied (Q_cond = Q_evap + W_comp = {q_cond:g} W)."
                    )

            m_in = _get_val_si(variables, "m_dot_in", "m_in")
            m_out = _get_val_si(variables, "m_dot_out", "m_out")
            if m_in is not None and m_out is not None:
                denom = max(abs(m_in), abs(m_out), 1e-12)
                if abs(m_in - m_out) / denom > rel_tol:
                    res.detected_errors.append(
                        f"Steady-state mass conservation violation: m_dot_in ({m_in:g} kg/s) != m_dot_out ({m_out:g} kg/s)."
                    )
                else:
                    res.satisfied_constraints.append(
                        f"Steady-state mass conservation satisfied (m_dot_in = m_dot_out = {m_in:g} kg/s)."
                    )

        # Instantaneous 1st-Law moist-air coil identities hold in both steady-state and transient regimes
        q_tot = _get_val_si(variables, "Q_total", "Q_tot", "Q_coil")
        q_sens = _get_val_si(variables, "Q_sens", "Q_sensible")
        q_lat = _get_val_si(variables, "Q_lat", "Q_latent")
        if q_tot is not None and q_sens is not None and q_lat is not None:
            expected_tot = q_sens + q_lat
            denom = max(abs(q_tot), abs(expected_tot), 1e-12)
            if abs(q_tot - expected_tot) > max(abs_tol, rel_tol * denom):
                res.detected_errors.append(
                    f"1st-Law coil sensible/latent energy balance violation: Q_total ({q_tot:g} W) must equal "
                    f"Q_sens + Q_lat ({q_sens:g} + {q_lat:g} = {expected_tot:g} W)."
                )
            else:
                res.satisfied_constraints.append(
                    f"1st-Law coil sensible/latent energy balance satisfied (Q_total = Q_sens + Q_lat = {q_tot:g} W)."
                )

        shr = _get_val_si(variables, "SHR")
        q_ref_tot = q_tot if q_tot is not None else (
            (q_sens + q_lat) if (q_sens is not None and q_lat is not None) else None
        )
        if shr is not None and q_sens is not None and q_ref_tot is not None and abs(q_ref_tot) > 1e-12:
            shr_expected = q_sens / q_ref_tot
            if abs(shr - shr_expected) > max(abs_tol, rel_tol * max(abs(shr_expected), 1.0)):
                res.detected_errors.append(
                    f"Sensible Heat Ratio mismatch: reported SHR = {shr:.4f}, "
                    f"but Q_sens / Q_total = {shr_expected:.4f}."
                )
            else:
                res.satisfied_constraints.append(
                    f"Sensible Heat Ratio consistency satisfied (SHR = {shr:.4f})."
                )

    def _check_transient_regime(
        self,
        equation: str,
        analysis: ExpressionAnalysis,
        variables: Mapping[str, VariableSpec],
        assumptions: Mapping[str, Any],
        equipment: Optional[EquipmentContext],
        res: DomainCheckResult,
    ) -> None:
        regime = str(assumptions.get("regime", "steady_state")).lower()
        used_low = {s.lower() for s in analysis.used_variables}
        has_storage = bool(used_low & _STORAGE_SYMBOLS)

        if regime == "transient":
            if not has_storage:
                res.detected_errors.append(
                    "Transient control-volume error (regime='transient'): energy/mass balance equation omits "
                    "a storage/accumulation term (e.g. dE_dt, dU_dt, dm_dt, or C_th * dT_dt)."
                )
            else:
                res.satisfied_constraints.append(
                    "Transient storage term present in control-volume balance (regime='transient')."
                )
            if equipment is not None and not equipment.control_volume:
                res.unverified_aspects.append(
                    "Transient problem declared without an explicit control_volume boundary specification."
                )
        else:
            # Steady state: any explicitly supplied nonzero storage rate violates steady_state=True
            for sym in ("dE_dt", "dU_dt", "dm_dt", "dT_dt"):
                val = _get_val_si(variables, sym)
                if val is not None and abs(val) > 1e-12:
                    res.detected_errors.append(
                        f"Steady-state assumption violation: '{sym}' = {val:g} SI is nonzero under regime='steady_state'."
                    )

    def _check_compressor(
        self,
        variables: Mapping[str, VariableSpec],
        rel_tol: float,
        res: DomainCheckResult,
    ) -> None:
        p_suc = _get_val_si(variables, "P_suc", "P_1", "P_in")
        p_dis = _get_val_si(variables, "P_dis", "P_2", "P_out")
        h_suc = _get_val_si(variables, "h_suc", "h_1")
        h_dis = _get_val_si(variables, "h_dis", "h_2")
        h_dis_s = _get_val_si(variables, "h_dis_s", "h_2s")
        eta_is = _get_val_si(variables, "eta_is")
        eta_mech = _get_val_si(variables, "eta_mech")
        m_dot = _get_val_si(variables, "m_dot", "m_dot_ref")
        w_comp = _get_val_si(variables, "W_comp", "W_dot_comp")

        if p_suc is not None and p_dis is not None:
            if p_dis <= p_suc:
                res.detected_errors.append(
                    f"Compressor pressure-ratio error: discharge P_dis ({p_dis:g} Pa) must exceed suction P_suc ({p_suc:g} Pa)."
                )
            else:
                res.satisfied_constraints.append(
                    f"Compressor pressure rise satisfied (P_dis / P_suc = {p_dis / p_suc:.3f} > 1)."
                )

        if h_suc is not None and h_dis is not None:
            if h_dis <= h_suc:
                res.detected_errors.append(
                    f"Compressor enthalpy error: discharge enthalpy h_dis ({h_dis:g} J/kg) must exceed suction h_suc ({h_suc:g} J/kg)."
                )
            if h_dis_s is not None:
                if h_dis < h_dis_s - 1e-6:
                    res.detected_errors.append(
                        f"2nd-Law compressor violation: actual discharge enthalpy h_dis ({h_dis:g} J/kg) "
                        f"< isentropic h_dis_s ({h_dis_s:g} J/kg)."
                    )
                elif eta_is is not None and h_dis > h_suc:
                    eta_calc = (h_dis_s - h_suc) / (h_dis - h_suc)
                    if abs(eta_is - eta_calc) > max(1e-3, rel_tol * abs(eta_calc)):
                        res.detected_errors.append(
                            f"Compressor isentropic efficiency mismatch: reported eta_is = {eta_is:.4f}, "
                            f"but (h_dis_s - h_suc)/(h_dis - h_suc) = {eta_calc:.4f}."
                        )
                    else:
                        res.satisfied_constraints.append(
                            f"Compressor isentropic efficiency verified (eta_is = {eta_is:.4f})."
                        )

            if m_dot is not None and w_comp is not None:
                mech = 1.0 if eta_mech is None else eta_mech
                if mech > 0.0:
                    w_expected = m_dot * (h_dis - h_suc) / mech
                    denom = max(abs(w_comp), abs(w_expected), 1e-12)
                    if abs(w_comp - w_expected) / denom > rel_tol:
                        res.detected_errors.append(
                            f"Compressor power balance mismatch: W_comp = {w_comp:g} W != "
                            f"m_dot*(h_dis - h_suc)/eta_mech = {w_expected:g} W."
                        )
                    else:
                        res.satisfied_constraints.append(
                            f"Compressor shaft power balance satisfied (W_comp = {w_comp:g} W)."
                        )

    def _check_second_law_carnot(
        self,
        equation: str,
        analysis: ExpressionAnalysis,
        variables: Mapping[str, VariableSpec],
        res: DomainCheckResult,
    ) -> None:
        t_evap = _get_val_si(variables, "T_evap", "T_L", "T_cold")
        t_cond = _get_val_si(variables, "T_cond", "T_H", "T_hot")

        lhs_sym = _lhs_symbol(equation)
        cop_c = _get_val_si(variables, "COP_c", "COP_cooling", "COP_R")
        if cop_c is None and lhs_sym in ("COP_c", "COP_cooling", "COP_R") and analysis.rhs_value_si is not None:
            cop_c = analysis.rhs_value_si

        cop_h = _get_val_si(variables, "COP_h", "COP_heating", "COP_HP")
        if cop_h is None and lhs_sym in ("COP_h", "COP_heating", "COP_HP") and analysis.rhs_value_si is not None:
            cop_h = analysis.rhs_value_si

        eta_th = _get_val_si(variables, "eta_th")
        if eta_th is None and lhs_sym == "eta_th" and analysis.rhs_value_si is not None:
            eta_th = analysis.rhs_value_si

        if cop_c is not None and cop_h is not None:
            if abs(cop_h - (cop_c + 1.0)) > 1e-2:
                res.detected_errors.append(
                    f"1st-Law heat-pump identity violation: COP_h ({cop_h:.3f}) must equal COP_c + 1 ({cop_c + 1.0:.3f})."
                )
            else:
                res.satisfied_constraints.append(
                    f"Heat-pump cycle identity satisfied (COP_h = COP_c + 1 = {cop_h:.3f})."
                )

        if t_evap is not None and t_cond is not None:
            if t_evap <= 0.0 or t_cond <= 0.0:
                return
            if t_cond <= t_evap:
                res.detected_errors.append(
                    f"2nd-Law reservoir ordering error: T_cond ({t_cond:.2f} K) must exceed T_evap ({t_evap:.2f} K)."
                )
                return

            carnot_c = t_evap / (t_cond - t_evap)
            carnot_h = t_cond / (t_cond - t_evap)
            carnot_eta = 1.0 - (t_evap / t_cond)

            if cop_c is not None:
                if cop_c <= 0.0 or cop_c > carnot_c * (1.0 + 1e-6):
                    res.detected_errors.append(
                        f"2nd-Law Carnot violation: cooling COP_c = {cop_c:.3f} exceeds the Carnot ceiling "
                        f"T_evap/(T_cond - T_evap) = {carnot_c:.3f} (at T_evap={t_evap:.2f} K, T_cond={t_cond:.2f} K)."
                    )
                else:
                    res.satisfied_constraints.append(
                        f"2nd-Law cooling Carnot bound satisfied (COP_c = {cop_c:.3f} <= Carnot {carnot_c:.3f})."
                    )

            if cop_h is not None:
                if cop_h < 1.0 - 1e-6 or cop_h > carnot_h * (1.0 + 1e-6):
                    res.detected_errors.append(
                        f"2nd-Law Carnot violation: heating COP_h = {cop_h:.3f} violates [1.0, Carnot={carnot_h:.3f}] "
                        f"(at T_evap={t_evap:.2f} K, T_cond={t_cond:.2f} K)."
                    )
                else:
                    res.satisfied_constraints.append(
                        f"2nd-Law heating Carnot bound satisfied (1.0 <= COP_h = {cop_h:.3f} <= Carnot {carnot_h:.3f})."
                    )

            if eta_th is not None:
                if eta_th <= 0.0 or eta_th > carnot_eta * (1.0 + 1e-6):
                    res.detected_errors.append(
                        f"2nd-Law Carnot violation: thermal efficiency eta_th = {eta_th:.4f} exceeds "
                        f"Carnot limit 1 - T_L/T_H = {carnot_eta:.4f}."
                    )
                else:
                    res.satisfied_constraints.append(
                        f"2nd-Law heat-engine Carnot bound satisfied (eta_th = {eta_th:.4f} <= {carnot_eta:.4f})."
                    )

    def _check_hx_thermodynamics(
        self,
        equation: str,
        analysis: ExpressionAnalysis,
        variables: Mapping[str, VariableSpec],
        assumptions: Mapping[str, Any],
        equipment: Optional[EquipmentContext],
        res: DomainCheckResult,
    ) -> None:
        flow = str(assumptions.get("flow_arrangement", "counterflow")).lower()

        # Gibbs phase-equilibrium ordering for matched-pressure zeotropic/pure saturation pairs:
        # at any constant subcritical pressure P < P_crit, T_dew(P) >= T_bubble(P) always holds.
        sat_pairs = (
            ("isobaric", ("T_dew",), ("T_bubble", "T_bub")),
            ("evaporator", ("T_dew_evap",), ("T_bubble_evap", "T_bub_evap")),
            ("condenser", ("T_dew_cond",), ("T_bubble_cond", "T_bub_cond")),
        )
        for label, dew_names, bub_names in sat_pairs:
            t_dew = _get_val_si(variables, *dew_names)
            t_bub = _get_val_si(variables, *bub_names)
            if t_dew is not None and t_bub is not None:
                if t_dew < t_bub - 1e-6:
                    res.detected_errors.append(
                        f"Thermodynamic phase-equilibrium violation ({label}): dew-point temperature "
                        f"T_dew ({t_dew:.2f} K) < bubble-point temperature T_bubble ({t_bub:.2f} K); "
                        f"at constant subcritical pressure T_dew >= T_bubble always holds (check bubble/dew swap)."
                    )
                else:
                    res.satisfied_constraints.append(
                        f"Isobaric saturation ordering satisfied ({label}: T_dew = {t_dew:.2f} K >= "
                        f"T_bubble = {t_bub:.2f} K, glide = {t_dew - t_bub:.2f} K)."
                    )

        # Subcritical saturation enthalpy ordering: latent heat h_fg = h_g - h_f >= 0 always holds.
        h_f_val = _get_val_si(variables, "h_f")
        h_g_val = _get_val_si(variables, "h_g")
        if h_f_val is not None and h_g_val is not None:
            if h_g_val < h_f_val - 1e-6:
                res.detected_errors.append(
                    f"Thermodynamic saturation enthalpy violation: saturated vapor h_g ({h_g_val:g} J/kg) "
                    f"< saturated liquid h_f ({h_f_val:g} J/kg); check for swapped h_f/h_g."
                )
            else:
                res.satisfied_constraints.append(
                    f"Saturation enthalpy ordering satisfied (h_g = {h_g_val:g} >= h_f = {h_f_val:g} J/kg)."
                )

        # Supercritical vs subcritical pressure boundary relative to P_crit:
        # above P_crit there is no two-phase vapor dome, saturation temperature, subcooling, or h_fg.
        used_low = {s.lower() for s in analysis.used_variables}
        p_crit = _get_val_si(variables, "P_crit", "p_crit")
        p_gc = _get_val_si(variables, "P_gc", "P_high")
        p_cond = _get_val_si(variables, "P_cond", "P_dis")
        p_evap = _get_val_si(variables, "P_evap", "P_suc")
        p_gen = _get_val_si(variables, "P")
        p_high = p_gc if p_gc is not None else p_cond

        is_gas_cooler_eq = equipment is not None and equipment.equipment_type.lower() == "gas_cooler"
        is_transcrit_decl = bool(assumptions.get("transcritical", False))
        if "supercritical" in assumptions:
            is_supercrit_decl = bool(assumptions["supercritical"])
        else:
            is_supercrit_decl = is_gas_cooler_eq and not is_transcrit_decl

        high_side_two_phase = {
            "t_sat_cond", "t_dew_cond", "t_bubble_cond", "t_bub_cond",
            "deltat_sc", "delta_t_sc", "dt_sc", "h_fg_cond",
        }
        low_side_two_phase = {
            "t_sat_evap", "t_dew_evap", "t_bubble_evap", "t_bub_evap",
            "deltat_sh", "delta_t_sh", "dt_sh", "h_fg_evap",
        }
        generic_two_phase = {
            "h_fg", "x_quality", "x_q", "t_sat", "t_dew", "t_bubble", "t_bub",
            "deltat_glide", "delta_t_glide",
        }
        all_two_phase = high_side_two_phase | low_side_two_phase | generic_two_phase

        reported_high_two_phase = False
        reported_low_two_phase = False
        reported_gen_two_phase = False

        if is_supercrit_decl:
            p_sup = p_high if p_high is not None else p_gen
            if p_crit is not None and p_sup is not None:
                if p_sup <= p_crit:
                    res.detected_errors.append(
                        f"Supercritical pressure-regime violation: fluid pressure ({p_sup:g} Pa) "
                        f"<= critical pressure P_crit ({p_crit:g} Pa); supercritical gas cooling requires P > P_crit."
                    )
                else:
                    res.satisfied_constraints.append(
                        f"Supercritical pressure regime satisfied (P = {p_sup:g} Pa > P_crit = {p_crit:g} Pa)."
                    )
            bad_two_phase = sorted(used_low & all_two_phase)
            if bad_two_phase:
                res.detected_errors.append(
                    f"Supercritical phase-boundary error: two-phase saturation variable(s) {bad_two_phase} "
                    f"are undefined at supercritical pressure (P > P_crit has no phase dome or latent heat; "
                    f"use enthalpy difference h_in - h_out)."
                )
                reported_high_two_phase = True
                reported_low_two_phase = True
                reported_gen_two_phase = True
        elif is_transcrit_decl:
            if p_crit is not None and p_high is not None:
                if p_high <= p_crit:
                    res.detected_errors.append(
                        f"Transcritical high-side pressure violation: high-side pressure ({p_high:g} Pa) "
                        f"<= critical pressure P_crit ({p_crit:g} Pa); transcritical heat rejection requires P_high > P_crit."
                    )
                else:
                    res.satisfied_constraints.append(
                        f"Transcritical supercritical high-side pressure satisfied (P_high = {p_high:g} Pa > P_crit = {p_crit:g} Pa)."
                    )
            bad_high = sorted(used_low & high_side_two_phase)
            if bad_high:
                res.detected_errors.append(
                    f"Supercritical phase-boundary error: high-side two-phase variable(s) {bad_high} "
                    f"are undefined in a transcritical cycle (high side operates above P_crit; use gas-cooler enthalpy difference)."
                )
                reported_high_two_phase = True

        # Transcritical cycles always require a subcritical evaporator (P_evap < P_crit),
        # even when supercritical=True is also passed for the high-side component.
        if is_transcrit_decl and p_crit is not None and p_evap is not None:
            if p_evap >= p_crit:
                res.detected_errors.append(
                    f"Transcritical evaporator pressure violation: evaporator pressure ({p_evap:g} Pa) "
                    f">= critical pressure P_crit ({p_crit:g} Pa); transcritical evaporation must remain subcritical (P_evap < P_crit)."
                )
            else:
                res.satisfied_constraints.append(
                    f"Transcritical subcritical evaporator pressure satisfied (P_evap = {p_evap:g} Pa < P_crit = {p_crit:g} Pa)."
                )

        # Pressure-driven critical-point guards run unconditionally whenever P_crit is supplied
        if p_crit is not None:
            if p_high is not None and p_high >= p_crit and not reported_high_two_phase:
                bad_cond = sorted(used_low & high_side_two_phase)
                if bad_cond:
                    res.detected_errors.append(
                        f"Supercritical phase-boundary error: high-side pressure ({p_high:g} Pa) >= P_crit "
                        f"({p_crit:g} Pa), so subcritical saturation variable(s) {bad_cond} are undefined."
                    )
            if p_evap is not None and p_evap >= p_crit and not reported_low_two_phase:
                bad_evap = sorted(used_low & (low_side_two_phase | generic_two_phase))
                if bad_evap:
                    res.detected_errors.append(
                        f"Supercritical phase-boundary error: evaporator pressure ({p_evap:g} Pa) >= P_crit "
                        f"({p_crit:g} Pa), so subcritical saturation variable(s) {bad_evap} are undefined."
                    )
            if p_gen is not None and p_gen >= p_crit and not reported_gen_two_phase:
                bad_gen = sorted(used_low & all_two_phase)
                if bad_gen:
                    res.detected_errors.append(
                        f"Supercritical phase-boundary error: pressure P ({p_gen:g} Pa) >= P_crit "
                        f"({p_crit:g} Pa), so two-phase variable(s) {bad_gen} are undefined."
                    )

        t_h_in = _get_val_si(variables, "T_h_in", "T_hot_in")
        t_h_out = _get_val_si(variables, "T_h_out", "T_hot_out")
        t_c_in = _get_val_si(variables, "T_c_in", "T_cold_in")
        t_c_out = _get_val_si(variables, "T_c_out", "T_cold_out")

        if all(t is not None for t in (t_h_in, t_h_out, t_c_in, t_c_out)):
            assert t_h_in is not None and t_h_out is not None and t_c_in is not None and t_c_out is not None
            hx_err = False
            if t_h_out > t_h_in:
                res.detected_errors.append(
                    f"2nd-Law HX error: hot stream outlet T_h_out ({t_h_out:.2f} K) > inlet T_h_in ({t_h_in:.2f} K)."
                )
                hx_err = True
            if t_c_out < t_c_in:
                res.detected_errors.append(
                    f"2nd-Law HX error: cold stream outlet T_c_out ({t_c_out:.2f} K) < inlet T_c_in ({t_c_in:.2f} K)."
                )
                hx_err = True
            if t_c_out >= t_h_in:
                res.detected_errors.append(
                    f"2nd-Law HX temperature cross: cold outlet T_c_out ({t_c_out:.2f} K) >= hot inlet T_h_in ({t_h_in:.2f} K)."
                )
                hx_err = True
            if t_h_out <= t_c_in:
                res.detected_errors.append(
                    f"2nd-Law HX temperature cross: hot outlet T_h_out ({t_h_out:.2f} K) <= cold inlet T_c_in ({t_c_in:.2f} K)."
                )
                hx_err = True
            if flow == "parallel" and t_h_out < t_c_out:
                res.detected_errors.append(
                    f"2nd-Law parallel-flow HX temperature cross: T_h_out ({t_h_out:.2f} K) < T_c_out ({t_c_out:.2f} K) "
                    f"is physically impossible in parallel flow."
                )
                hx_err = True
            if not hx_err:
                res.satisfied_constraints.append(
                    f"2nd-Law HX terminal temperature ordering & pinch satisfied ({flow})."
                )

        dt1 = _get_val_si(variables, "dT1", "delta_T1")
        dt2 = _get_val_si(variables, "dT2", "delta_T2")
        if dt1 is not None and dt1 <= 0.0:
            res.detected_errors.append(
                f"2nd-Law LMTD pinch violation: terminal temperature approach dT1 = {dt1:g} K must be > 0 K."
            )
        if dt2 is not None and dt2 <= 0.0:
            res.detected_errors.append(
                f"2nd-Law LMTD pinch violation: terminal temperature approach dT2 = {dt2:g} K must be > 0 K."
            )
        if dt1 is not None and dt2 is not None and dt1 > 0.0 and dt2 > 0.0:
            if math.isclose(dt1, dt2, rel_tol=1e-9) and ("ln" in analysis.used_functions or "log" in analysis.used_functions):
                res.detected_errors.append(
                    "LMTD removable singularity: dT1 == dT2 causes 0/0 in (dT1 - dT2)/ln(dT1/dT2); use LMTD = dT1 directly."
                )
            else:
                res.satisfied_constraints.append(
                    f"Positive HX terminal temperature approaches satisfied (dT1 = {dt1:g} K, dT2 = {dt2:g} K)."
                )

        used_low = {s.lower() for s in analysis.used_variables}
        is_lmtd_eq = (
            ("u" in used_low or "u_overall" in used_low)
            and bool(used_low & {"a", "a_area", "area"})
            and (bool(used_low & {"lmtd", "dt_lm"}) or ("dt1" in used_low and "dt2" in used_low and "ln" in analysis.used_functions))
        )
        if is_lmtd_eq and flow in ("crossflow", "shell_and_tube"):
            has_f = bool(used_low & {"f", "f_lmtd", "f_corr"})
            if not has_f:
                res.detected_errors.append(
                    f"Missing heat-exchanger geometry factor: flow_arrangement='{flow}' requires the "
                    f"LMTD correction factor F (0 < F <= 1), e.g. Q_dot = U * A_area * F * LMTD."
                )
            else:
                res.satisfied_constraints.append(
                    f"Non-counterflow LMTD correction factor included for flow_arrangement='{flow}'."
                )

    def _check_correlations(
        self,
        equation: str,
        analysis: ExpressionAnalysis,
        variables: Mapping[str, VariableSpec],
        res: DomainCheckResult,
    ) -> None:
        used_low = {s.lower() for s in analysis.used_variables}
        if "re" in used_low and "pr" in used_low and ("nu" in used_low or "0.8" in equation):
            re_val = _get_val_si(variables, "Re")
            pr_val = _get_val_si(variables, "Pr")
            if re_val is not None:
                if re_val < 10000.0:
                    res.detected_errors.append(
                        f"Correlation validity violation: turbulent Dittus-Boelter (Re^0.8) requires "
                        f"Re >= 10,000, got Re = {re_val:g} (laminar/transitional regime)."
                    )
                else:
                    res.satisfied_constraints.append(
                        f"Turbulent Reynolds number range satisfied (Re = {re_val:g} >= 10,000)."
                    )
            if pr_val is not None:
                if pr_val < 0.6 or pr_val > 160.0:
                    res.detected_errors.append(
                        f"Correlation validity violation: Dittus-Boelter requires 0.6 <= Pr <= 160, got Pr = {pr_val:g}."
                    )
                else:
                    res.satisfied_constraints.append(
                        f"Prandtl number correlation range satisfied (0.6 <= Pr = {pr_val:g} <= 160)."
                    )

    def _check_coolprop(
        self,
        variables: Mapping[str, VariableSpec],
        assumptions: Mapping[str, Any],
        equipment: Optional[EquipmentContext],
        state_points: Optional[Mapping[str, StatePointSpec]],
        rel_tol: float,
        abs_tol: float,
        res: DomainCheckResult,
    ) -> None:
        p_atm = 101325.0 if equipment is None else equipment.p_atm_pa
        if state_points:
            cp_res = verify_state_points_coolprop(
                state_points, p_atm_pa=p_atm, rel_tol=rel_tol, abs_tol=abs_tol
            )
            res.satisfied_constraints.extend(cp_res.satisfied)
            res.detected_errors.extend(cp_res.errors)
            res.unverified_aspects.extend(cp_res.unverified)
            res.coolprop_properties.update(cp_res.computed_properties)

        # Automatic compressor isentropic check via CoolProp when refrigerant & state variables exist
        refrigerant = assumptions.get("refrigerant") or (equipment.refrigerant if equipment else None)
        if refrigerant:
            p_suc = _get_val_si(variables, "P_suc", "P_1")
            t_suc = _get_val_si(variables, "T_suc", "T_1")
            p_dis = _get_val_si(variables, "P_dis", "P_2")
            h_dis = _get_val_si(variables, "h_dis", "h_2")
            eta_is = _get_val_si(variables, "eta_is")
            if p_suc is not None and t_suc is not None and p_dis is not None and p_dis > p_suc and t_suc > 0:
                comp_res = verify_compressor_coolprop(
                    refrigerant=str(refrigerant),
                    p_suc_pa=p_suc,
                    t_suc_k=t_suc,
                    p_dis_pa=p_dis,
                    h_dis_j_kg=h_dis,
                    eta_is=eta_is,
                    rel_tol=rel_tol,
                )
                res.satisfied_constraints.extend(comp_res.satisfied)
                res.detected_errors.extend(comp_res.errors)
                res.unverified_aspects.extend(comp_res.unverified)
                res.coolprop_properties.update(comp_res.computed_properties)

    def _collect_unverified_aspects(
        self,
        equation: str,
        analysis: ExpressionAnalysis,
        variables: Mapping[str, VariableSpec],
        assumptions: Mapping[str, Any],
        res: DomainCheckResult,
    ) -> None:
        used_low = {s.lower() for s in analysis.used_variables}
        is_dittus = ("nu" in used_low and "re" in used_low and "pr" in used_low)
        unexplained = findUnverifiedMultipliers(
            analysis,
            extraExact=(0.023,) if is_dittus else (),
        )
        if unexplained:
            vals = ", ".join(f"{m:g}" for m in unexplained)
            res.unverified_aspects.append(
                f"Unverified dimensionless multiplier(s) ({vals}): dimensional analysis cannot confirm "
                f"whether an arbitrary dimensionless coefficient is physically correct."
            )

        numeric_used = [s for s in analysis.used_variables if variables[s].value is not None]
        if not numeric_used:
            res.unverified_aspects.append(
                "No numeric operating-point values supplied: dimensional and unit-scale consistency were checked, "
                "but numeric equality, Carnot/pinch limits, and correlation validity ranges remain unverified."
            )

        res.unverified_aspects.append(
            f"Modeling assumptions accepted as stated (not independently derived from geometry/CFD): "
            f"regime='{assumptions.get('regime')}', single_phase={assumptions.get('single_phase')}, "
            f"constant_cp={assumptions.get('constant_cp')}, flow_arrangement='{assumptions.get('flow_arrangement')}'."
        )
