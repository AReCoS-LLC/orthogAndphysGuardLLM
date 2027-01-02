# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Optional CoolProp Refrigerant Property & Compressor Isentropic Verification Bridge.

Automatically active when ``CoolProp`` is installed; degrades cleanly with an
explicit ``unverified`` notice when ``CoolProp`` is absent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
from typing import Any, Callable, Dict, List, Mapping, Optional

from ..registry import StatePointSpec
from ..units import parse_unit

HAS_COOLPROP: bool = importlib.util.find_spec("CoolProp") is not None
_PROPS_SI_CACHE: Optional[Callable[..., Any]] = None


def _get_props_si() -> Optional[Callable[..., Any]]:
    """Lazy-load CoolProp.PropsSI only when a thermodynamic state check runs."""
    global _PROPS_SI_CACHE, HAS_COOLPROP
    if _PROPS_SI_CACHE is not None:
        return _PROPS_SI_CACHE
    if not HAS_COOLPROP:
        return None
    try:
        from CoolProp.CoolProp import PropsSI  # type: ignore[import-not-found]
    except ImportError:
        HAS_COOLPROP = False
        return None
    _PROPS_SI_CACHE = PropsSI
    return _PROPS_SI_CACHE


def __getattr__(name: str) -> Any:
    if name == "PropsSI":
        return _get_props_si()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass
class CoolPropCheckResult:
    available: bool
    satisfied: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    unverified: List[str] = field(default_factory=list)
    computed_properties: Dict[str, Dict[str, float]] = field(default_factory=dict)


def _check_close(
    label: str,
    reported_si: float,
    computed_si: float,
    unit_label: str,
    rel_tol: float,
    abs_tol: float,
    res: CoolPropCheckResult,
) -> None:
    diff = abs(reported_si - computed_si)
    scale = max(abs(computed_si), abs(reported_si), 1e-12)
    if diff > max(abs_tol, rel_tol * scale):
        res.errors.append(
            f"CoolProp property mismatch on {label}: reported {reported_si:.6g} {unit_label}, "
            f"CoolProp exact = {computed_si:.6g} {unit_label} "
            f"(error {diff / scale * 100.0:.2f}% > tol {rel_tol * 100.0:.2f}%)."
        )
    else:
        res.satisfied.append(
            f"CoolProp verified {label} = {reported_si:.6g} {unit_label} (exact {computed_si:.6g} {unit_label})."
        )


def verify_state_points_coolprop(
    state_points: Mapping[str, StatePointSpec],
    *,
    p_atm_pa: float = 101325.0,
    rel_tol: float = 1e-2,
    abs_tol: float = 1e-6,
) -> CoolPropCheckResult:
    """Independently verify refrigerant state points against CoolProp PropsSI."""
    if not state_points:
        return CoolPropCheckResult(available=HAS_COOLPROP)
    props_si = _get_props_si()
    if props_si is None:
        return CoolPropCheckResult(
            available=False,
            unverified=[
                "CoolProp is not installed: refrigerant state-point properties could not be independently verified "
                "(install with `pip install CoolProp`)."
            ],
        )

    res = CoolPropCheckResult(available=True)
    for name, sp in state_points.items():
        fluid = sp.refrigerant
        p_si = None if sp.P is None else parse_unit(sp.P_unit).to_si(sp.P, p_atm_pa=p_atm_pa)
        t_si = None if sp.T is None else parse_unit(sp.T_unit).to_si(sp.T, p_atm_pa=p_atm_pa)
        q_val = sp.Q

        # Determine valid independent state pair
        pair = None
        if p_si is not None and t_si is not None:
            pair = ("P", p_si, "T", t_si)
        elif p_si is not None and q_val is not None:
            pair = ("P", p_si, "Q", q_val)
        elif t_si is not None and q_val is not None:
            pair = ("T", t_si, "Q", q_val)
        else:
            res.unverified.append(
                f"State point '{name}' ({fluid}) lacks two independent thermodynamic properties (e.g. P & T or P & Q)."
            )
            continue

        try:
            k1, v1, k2, v2 = pair
            computed: Dict[str, float] = {}
            if p_si is None and k1 == "T" and k2 == "Q":
                p_si = float(props_si("P", "T", v1, "Q", v2, fluid))
                computed["P_Pa"] = p_si

            is_supercritical = False
            is_below_triple = False
            t_bub_err: Optional[str] = None
            t_dew_err: Optional[str] = None
            if p_si is not None:
                p_crit: Optional[float] = None
                p_triple: Optional[float] = None
                try:
                    p_crit = float(props_si("Pcrit", fluid))
                    computed["P_crit_Pa"] = p_crit
                except Exception:
                    p_crit = None
                try:
                    computed["T_crit_K"] = float(props_si("Tcrit", fluid))
                except Exception:
                    pass
                try:
                    p_triple = float(props_si("ptriple", fluid))
                    computed["P_triple_Pa"] = p_triple
                except Exception:
                    p_triple = None

                is_supercritical = (p_crit is not None and p_si >= p_crit)
                is_below_triple = (p_triple is not None and p_si < p_triple)
                if p_crit is not None:
                    computed["is_supercritical"] = 1.0 if is_supercritical else 0.0
                if p_triple is not None:
                    computed["is_below_triple"] = 1.0 if is_below_triple else 0.0

                if is_supercritical:
                    if q_val is not None:
                        res.errors.append(
                            f"CoolProp supercritical regime violation on {name}.Q ({fluid}): "
                            f"liquid-vapor two-phase quality Q = {q_val:g} is undefined at "
                            f"P = {p_si:.6g} Pa >= P_crit = {p_crit:.6g} Pa."
                        )
                    for field_label, rep_val in (
                        ("T_sat", sp.reported_T_sat),
                        ("T_dew", sp.reported_T_dew),
                        ("T_bubble", sp.reported_T_bubble),
                    ):
                        if rep_val is not None:
                            res.errors.append(
                                f"CoolProp supercritical regime violation on {name}.{field_label} ({fluid}): "
                                f"P = {p_si:.6g} Pa >= P_crit = {p_crit:.6g} Pa; saturation temperature is undefined above P_crit."
                            )
                elif is_below_triple:
                    if q_val is not None:
                        res.errors.append(
                            f"CoolProp sub-triple-point regime violation on {name}.Q ({fluid}): "
                            f"liquid-vapor two-phase quality Q = {q_val:g} does not exist at "
                            f"P = {p_si:.6g} Pa < P_triple = {p_triple:.6g} Pa (solid-vapor sublimation regime)."
                        )
                    for field_label, rep_val in (
                        ("T_sat", sp.reported_T_sat),
                        ("T_dew", sp.reported_T_dew),
                        ("T_bubble", sp.reported_T_bubble),
                    ):
                        if rep_val is not None:
                            res.errors.append(
                                f"CoolProp sub-triple-point regime violation on {name}.{field_label} ({fluid}): "
                                f"P = {p_si:.6g} Pa < P_triple = {p_triple:.6g} Pa; liquid-vapor saturation does not exist below triple pressure."
                            )
                else:
                    try:
                        t_bub = float(props_si("T", "P", p_si, "Q", 0.0, fluid))
                        computed["T_bubble_K"] = t_bub
                        computed["T_sat_K"] = t_bub
                    except Exception as exc:
                        t_bub_err = str(exc)
                    try:
                        t_dew = float(props_si("T", "P", p_si, "Q", 1.0, fluid))
                        computed["T_dew_K"] = t_dew
                    except Exception as exc:
                        t_dew_err = str(exc)
                    if "T_dew_K" in computed and "T_bubble_K" in computed:
                        computed["glide_K"] = computed["T_dew_K"] - computed["T_bubble_K"]

            # Refuse to evaluate or certify CoolProp's extrapolated metastable liquid-vapor properties
            # when a two-phase quality Q is requested outside the physical vapor dome (P >= P_crit or P < P_triple).
            if q_val is not None and (is_supercritical or is_below_triple):
                res.computed_properties[name] = computed
                continue

            h_exact = float(props_si("H", k1, v1, k2, v2, fluid))
            s_exact = float(props_si("S", k1, v1, k2, v2, fluid))
            rho_exact = float(props_si("D", k1, v1, k2, v2, fluid))
            computed["H_J_kg"] = h_exact
            computed["S_J_kgK"] = s_exact
            computed["rho_kg_m3"] = rho_exact
            res.computed_properties[name] = computed

            if sp.reported_h is not None:
                rep_h = parse_unit(sp.h_unit).to_si(sp.reported_h)
                _check_close(f"{name}.h ({fluid})", rep_h, h_exact, "J/kg", rel_tol, abs_tol, res)
            if sp.reported_s is not None:
                rep_s = parse_unit(sp.s_unit).to_si(sp.reported_s)
                _check_close(f"{name}.s ({fluid})", rep_s, s_exact, "J/(kg*K)", rel_tol, abs_tol, res)
            if sp.reported_rho is not None:
                rep_rho = parse_unit(sp.rho_unit).to_si(sp.reported_rho)
                _check_close(f"{name}.rho ({fluid})", rep_rho, rho_exact, "kg/m^3", rel_tol, abs_tol, res)
            if sp.reported_cp is not None:
                cp_exact = float(props_si("C", k1, v1, k2, v2, fluid))
                computed["cp_J_kgK"] = cp_exact
                rep_cp = parse_unit(sp.cp_unit).to_si(sp.reported_cp)
                _check_close(f"{name}.c_p ({fluid})", rep_cp, cp_exact, "J/(kg*K)", rel_tol, abs_tol, res)
            if not is_supercritical and not is_below_triple:
                if sp.reported_T_sat is not None:
                    if "T_sat_K" in computed:
                        rep_tsat = parse_unit(sp.T_sat_unit).to_si(sp.reported_T_sat)
                        _check_close(f"{name}.T_sat ({fluid})", rep_tsat, computed["T_sat_K"], "K", rel_tol, abs_tol, res)
                    else:
                        detail = f" ({t_bub_err})" if t_bub_err else ""
                        res.errors.append(f"CoolProp saturation temperature T_sat could not be verified for state '{name}' ({fluid}){detail}.")
                if sp.reported_T_dew is not None:
                    if "T_dew_K" in computed:
                        rep_tdew = parse_unit(sp.T_dew_unit).to_si(sp.reported_T_dew)
                        _check_close(f"{name}.T_dew ({fluid})", rep_tdew, computed["T_dew_K"], "K", rel_tol, abs_tol, res)
                    else:
                        detail = f" ({t_dew_err})" if t_dew_err else ""
                        res.errors.append(f"CoolProp dew-point temperature T_dew could not be verified for state '{name}' ({fluid}){detail}.")
                if sp.reported_T_bubble is not None:
                    if "T_bubble_K" in computed:
                        rep_tbub = parse_unit(sp.T_bubble_unit).to_si(sp.reported_T_bubble)
                        _check_close(f"{name}.T_bubble ({fluid})", rep_tbub, computed["T_bubble_K"], "K", rel_tol, abs_tol, res)
                    else:
                        detail = f" ({t_bub_err})" if t_bub_err else ""
                        res.errors.append(f"CoolProp bubble-point temperature T_bubble could not be verified for state '{name}' ({fluid}){detail}.")
        except Exception as exc:
            res.errors.append(f"CoolProp evaluation failed for state '{name}' ({fluid}): {exc}")

    return res


def verify_compressor_coolprop(
    *,
    refrigerant: str,
    p_suc_pa: float,
    t_suc_k: float,
    p_dis_pa: float,
    h_dis_j_kg: Optional[float] = None,
    eta_is: Optional[float] = None,
    rel_tol: float = 1e-2,
) -> CoolPropCheckResult:
    """Verify compressor suction->discharge thermodynamics via exact isentropic path."""
    props_si = _get_props_si()
    if props_si is None:
        return CoolPropCheckResult(
            available=False,
            unverified=[f"CoolProp not installed: {refrigerant} compressor isentropic check skipped."],
        )

    res = CoolPropCheckResult(available=True)
    try:
        h_suc = float(props_si("H", "P", p_suc_pa, "T", t_suc_k, refrigerant))
        s_suc = float(props_si("S", "P", p_suc_pa, "T", t_suc_k, refrigerant))
        h_dis_s = float(props_si("H", "P", p_dis_pa, "S", s_suc, refrigerant))
        res.computed_properties["compressor"] = {
            "h_suc_J_kg": h_suc,
            "s_suc_J_kgK": s_suc,
            "h_dis_s_J_kg": h_dis_s,
            "dh_s_J_kg": h_dis_s - h_suc,
        }
        if h_dis_j_kg is not None:
            if h_dis_j_kg < h_dis_s - 1e-3:
                res.errors.append(
                    f"2nd-Law compressor violation ({refrigerant}): reported discharge enthalpy "
                    f"h_dis = {h_dis_j_kg:.1f} J/kg < isentropic minimum h_dis_s = {h_dis_s:.1f} J/kg "
                    f"(implies impossible eta_is > 100%)."
                )
            else:
                eta_implied = (h_dis_s - h_suc) / max(h_dis_j_kg - h_suc, 1e-12)
                res.computed_properties["compressor"]["eta_is_implied"] = eta_implied
                res.satisfied.append(
                    f"CoolProp verified compressor 2nd-Law discharge ({refrigerant}: h_dis={h_dis_j_kg:.1f} >= h_dis_s={h_dis_s:.1f} J/kg, implied eta_is={eta_implied:.3f})."
                )
                if eta_is is not None:
                    _check_close(
                        f"compressor.eta_is ({refrigerant})",
                        eta_is,
                        eta_implied,
                        "1",
                        rel_tol,
                        1e-4,
                        res,
                    )
    except Exception as exc:
        res.errors.append(f"CoolProp compressor check failed for {refrigerant}: {exc}")
    return res
