# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Stage 5: Exact Symbolic Governing-Equation & Term-Level Law Verification.

Dimensional analysis guarantees unit consistency, and Clifford Cl(N,0) AST
binding guarantees component-role assignment integrity. Neither alone catches
a dimensionally valid symbolic equation (with zero numeric values) that carries:
  - a wrong exact constant factor (e.g., ``KE = m * v^2``, ``delta_tip = F_tip * L_beam^3 / (E_mod * I_xx)``,
    ``P_cr = E_mod * I_xx / L_eff^2``, or rounded decimal ``0.33`` instead of exact ``1/3``),
  - an inverted sign (e.g., ``Q_dot = h_conv * A_area * (T1 + T2)``, ``dE_dt = Q_loss - Q_in``),
  - a missing physical term (e.g., Bernoulli missing ``(1/2) * rho * v^2``),
  - a spurious physical term (e.g., ``F = m * a + F_drag``),
  - a wrong functional form or exponent (e.g., arithmetic mean vs counterflow LMTD).

This module verifies a proposed algebraic equation directly against a curated
registry of 72 canonical first-principles governing laws using exact rational
symbolic algebra in SymPy (never ``eval()``, never ``nsimplify`` decimal rounding).
Valid algebraic rearrangements (``a = F / m``, ``m = F / a``, ``F - m*a = 0``,
``F/(m*a) = 1``, ``2*KE = m*v^2``, ``omega_n^2 = k_stiff/m_mass``, reordered
Bernoulli terms) and unfamiliar symbol names mapped via ``symbol_map`` or
``OrthogonalStructureStore`` pass with exact mathematical equivalence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .role_binding import OrthogonalStructureStore


SUPPORTED_LAW_FUNCTIONS: Set[str] = {
    "sqrt", "cbrt", "abs", "ln", "log", "log10", "exp", "sin", "cos", "tan",
}
UNSUPPORTED_LAW_KEYWORDS: Set[str] = {
    "integrate", "integral", "diff", "deriv", "derivative", "sum", "prod", "limit", "lim",
}
_ROLE_STOP_WORDS: Set[str] = {
    "a", "an", "and", "at", "by", "for", "from", "of", "on", "the", "to", "with", "in",
}


@dataclass(frozen=True)
class GoverningLaw:
    """Canonical first-principles governing equation specification."""

    law_id: str
    name: str
    domain: str
    canonical_equation: str
    canonical_symbols: Dict[str, str]
    required_assumptions: Tuple[str, ...] = ()
    positive_symbols: Tuple[str, ...] = ()
    source: str = "curated_core"
    source_id: str = ""
    source_url: str = ""
    trust_tier: str = "curated_first_principles"
    symbol_dimensions: Dict[str, str] = field(default_factory=dict)
    dimensional_self_check: str = "not_checked"
    raw_latex: str = ""
    revision_id: str = ""
    alternate_equations: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "law_id": self.law_id,
            "name": self.name,
            "domain": self.domain,
            "canonical_equation": self.canonical_equation,
            "canonical_symbols": dict(self.canonical_symbols),
            "required_assumptions": list(self.required_assumptions),
            "positive_symbols": list(self.positive_symbols),
            "source": self.source,
            "source_id": self.source_id,
            "source_url": self.source_url,
            "trust_tier": self.trust_tier,
            "symbol_dimensions": dict(self.symbol_dimensions),
            "dimensional_self_check": self.dimensional_self_check,
            "raw_latex": self.raw_latex,
            "revision_id": self.revision_id,
            "alternate_equations": list(self.alternate_equations),
        }


@dataclass
class LawVerificationResult:
    """Structured result of exact symbolic governing-law verification."""

    law_id: str
    status: str  # "passed" | "failed" | "unverified"
    algebraically_equivalent: bool
    defect_type: str  # none | constant_factor | sign_inversion | missing_term | spurious_term | functional_form_or_exponent | missing_symbol | parse_error | unknown_law | unsupported_external_law | external_source_dimension_error
    summary: str
    diagnostics: List[str] = field(default_factory=list)
    feedback: str = ""
    canonical_equation: str = ""
    symbol_mapping: Dict[str, str] = field(default_factory=dict)
    law_source: str = "curated_core"
    law_source_id: str = ""
    law_source_url: str = ""
    law_trust_tier: str = "curated_first_principles"
    law_dimensional_self_check: str = "not_checked"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "law_id": self.law_id,
            "status": self.status,
            "algebraically_equivalent": self.algebraically_equivalent,
            "defect_type": self.defect_type,
            "summary": self.summary,
            "diagnostics": list(self.diagnostics),
            "feedback": self.feedback,
            "canonical_equation": self.canonical_equation,
            "symbol_mapping": dict(self.symbol_mapping),
            "law_source": self.law_source,
            "law_source_id": self.law_source_id,
            "law_source_url": self.law_source_url,
            "law_trust_tier": self.law_trust_tier,
            "law_dimensional_self_check": self.law_dimensional_self_check,
        }


# ---------------------------------------------------------------------------
# Curated First-Principles Governing-Law Registry (72 laws, 4 domains)
# ---------------------------------------------------------------------------

def _default_laws() -> List[GoverningLaw]:
    return [
        # --- Classical Mechanics & Structures (10) ---
        GoverningLaw(
            law_id="newton_second_law",
            name="Newton's Second Law",
            domain="mechanics_structures",
            canonical_equation="F = m * a",
            canonical_symbols={
                "F": "net force",
                "m": "mass",
                "a": "acceleration",
            },
            required_assumptions=("constant_mass", "inertial_frame"),
            positive_symbols=("m",),
        ),
        GoverningLaw(
            law_id="kinetic_energy",
            name="Translational Kinetic Energy",
            domain="mechanics_structures",
            canonical_equation="KE = (1/2) * m * v^2",
            canonical_symbols={
                "KE": "kinetic energy",
                "m": "mass",
                "v": "speed velocity",
            },
            required_assumptions=("non_relativistic", "rigid_body_translation"),
            positive_symbols=("m",),
        ),
        GoverningLaw(
            law_id="potential_energy",
            name="Gravitational Potential Energy",
            domain="mechanics_structures",
            canonical_equation="PE = m * g * h",
            canonical_symbols={
                "PE": "gravitational potential energy",
                "m": "mass",
                "g": "gravitational acceleration",
                "h": "elevation height",
            },
            required_assumptions=("uniform_gravitational_field",),
            positive_symbols=("m", "g"),
        ),
        GoverningLaw(
            law_id="cantilever_tip_moment",
            name="Cantilever Wall Reaction Moment (Tip Load)",
            domain="mechanics_structures",
            canonical_equation="M_wall = F_tip * L_beam",
            canonical_symbols={
                "M_wall": "wall root reaction bending moment",
                "F_tip": "beam tip transverse force",
                "L_beam": "beam length span",
            },
            required_assumptions=("static_equilibrium", "point_load_at_free_tip"),
            positive_symbols=("L_beam",),
        ),
        GoverningLaw(
            law_id="cantilever_tip_deflection",
            name="Euler-Bernoulli Cantilever Tip Deflection",
            domain="mechanics_structures",
            canonical_equation="delta_tip = F_tip * L_beam^3 / (3 * E_mod * I_xx)",
            canonical_symbols={
                "delta_tip": "beam tip deflection",
                "F_tip": "beam tip transverse force",
                "L_beam": "beam length span",
                "E_mod": "young modulus elastic",
                "I_xx": "area moment inertia",
            },
            required_assumptions=("linear_elastic", "uniform_cross_section", "small_deflection", "point_load_at_free_tip"),
            positive_symbols=("L_beam", "E_mod", "I_xx"),
        ),
        GoverningLaw(
            law_id="euler_buckling",
            name="Euler Critical Buckling Load",
            domain="mechanics_structures",
            canonical_equation="P_cr = pi^2 * E_mod * I_xx / L_eff^2",
            canonical_symbols={
                "P_cr": "critical buckling load",
                "E_mod": "young modulus elastic",
                "I_xx": "area moment inertia",
                "L_eff": "effective column length",
            },
            required_assumptions=("linear_elastic", "slender_column", "ideal_axial_load"),
            positive_symbols=("E_mod", "I_xx", "L_eff"),
        ),
        GoverningLaw(
            law_id="bending_stress",
            name="Elastic Flexure (Bending Stress)",
            domain="mechanics_structures",
            canonical_equation="sigma_b = M_root * c_outer / I_xx",
            canonical_symbols={
                "sigma_b": "bending normal stress",
                "M_root": "root bending moment",
                "c_outer": "outer fiber distance",
                "I_xx": "area moment inertia",
            },
            required_assumptions=("linear_elastic", "symmetric_cross_section", "pure_bending"),
            positive_symbols=("c_outer", "I_xx"),
        ),
        GoverningLaw(
            law_id="axial_stress",
            name="Uniform Axial Stress",
            domain="mechanics_structures",
            canonical_equation="sigma_ax = F_axial / A_sec",
            canonical_symbols={
                "sigma_ax": "axial normal stress",
                "F_axial": "axial force",
                "A_sec": "cross sectional area",
            },
            required_assumptions=("uniform_stress_distribution", "centric_axial_load"),
            positive_symbols=("A_sec",),
        ),
        GoverningLaw(
            law_id="hookes_law",
            name="Uniaxial Hooke's Law",
            domain="mechanics_structures",
            canonical_equation="sigma_ax = E_mod * eps_ax",
            canonical_symbols={
                "sigma_ax": "axial normal stress",
                "E_mod": "young modulus elastic",
                "eps_ax": "axial strain",
            },
            required_assumptions=("linear_elastic", "isotropic", "uniaxial_stress"),
            positive_symbols=("E_mod",),
        ),
        GoverningLaw(
            law_id="harmonic_frequency",
            name="Undamped Harmonic Natural Frequency",
            domain="mechanics_structures",
            canonical_equation="omega_n = sqrt(k_stiff / m_mass)",
            canonical_symbols={
                "omega_n": "natural angular frequency",
                "k_stiff": "spring stiffness constant",
                "m_mass": "mass",
            },
            required_assumptions=("linear_spring", "undamped_sdof"),
            positive_symbols=("omega_n", "k_stiff", "m_mass"),
        ),
        # --- Thermodynamics & HVAC-R (9) ---
        GoverningLaw(
            law_id="newton_cooling",
            name="Newton's Law of Cooling (Convection)",
            domain="thermo_hvac",
            canonical_equation="Q_dot = h_conv * A_area * (T1 - T2)",
            canonical_symbols={
                "Q_dot": "heat transfer rate",
                "h_conv": "convective heat transfer coefficient",
                "A_area": "surface area",
                "T1": "hot surface temperature 1",
                "T2": "ambient fluid temperature 2",
            },
            required_assumptions=("steady_state", "uniform_surface_temperature"),
            positive_symbols=("h_conv", "A_area", "T1", "T2"),
        ),
        GoverningLaw(
            law_id="counterflow_lmtd",
            name="Counterflow Heat-Exchanger LMTD Equation",
            domain="thermo_hvac",
            canonical_equation="Q_dot = U * A_area * (dT1 - dT2) / ln(dT1 / dT2)",
            canonical_symbols={
                "Q_dot": "heat transfer rate",
                "U": "overall heat transfer coefficient",
                "A_area": "heat exchanger surface area",
                "dT1": "terminal temperature difference 1",
                "dT2": "terminal temperature difference 2",
            },
            required_assumptions=("steady_state", "counterflow", "constant_U", "constant_cp", "dT1_ne_dT2"),
            positive_symbols=("U", "A_area", "dT1", "dT2"),
        ),
        GoverningLaw(
            law_id="sensible_heat",
            name="Sensible Heat Transfer Rate",
            domain="thermo_hvac",
            canonical_equation="Q_dot = m_dot * c_p * (T_out - T_in)",
            canonical_symbols={
                "Q_dot": "sensible heat transfer rate",
                "m_dot": "mass flow rate",
                "c_p": "specific heat constant pressure",
                "T_out": "outlet temperature",
                "T_in": "inlet temperature",
            },
            required_assumptions=("steady_state", "single_phase", "constant_cp"),
            positive_symbols=("m_dot", "c_p", "T_out", "T_in"),
        ),
        GoverningLaw(
            law_id="stefan_boltzmann",
            name="Stefan-Boltzmann Radiative Heat Transfer",
            domain="thermo_hvac",
            canonical_equation="Q_dot = eps_rad * sigma_SB * A_area * (T1^4 - T2^4)",
            canonical_symbols={
                "Q_dot": "radiative heat transfer rate",
                "eps_rad": "surface emissivity",
                "sigma_SB": "stefan boltzmann constant",
                "A_area": "radiating surface area",
                "T1": "hot surface absolute temperature 1",
                "T2": "surroundings absolute temperature 2",
            },
            required_assumptions=("gray_diffuse_surface", "small_object_in_large_enclosure", "absolute_kelvin_temperatures"),
            positive_symbols=("eps_rad", "sigma_SB", "A_area", "T1", "T2"),
        ),
        GoverningLaw(
            law_id="ideal_gas",
            name="Ideal Gas Law",
            domain="thermo_hvac",
            canonical_equation="P * V = n * R_u * T",
            canonical_symbols={
                "P": "absolute pressure",
                "V": "volume",
                "n": "moles amount substance",
                "R_u": "universal gas constant",
                "T": "absolute temperature",
            },
            required_assumptions=("ideal_gas", "absolute_pressure", "absolute_kelvin_temperature"),
            positive_symbols=("P", "V", "n", "R_u", "T"),
        ),
        GoverningLaw(
            law_id="cylindrical_conduction",
            name="Steady 1D Cylindrical Wall Conduction",
            domain="thermo_hvac",
            canonical_equation="q_pipe = 2 * pi * k_ins * L_run * (T_inner - T_outer) / ln(r_out / r_in)",
            canonical_symbols={
                "q_pipe": "radial pipe heat transfer rate",
                "k_ins": "insulation thermal conductivity",
                "L_run": "pipe run length",
                "T_inner": "inner wall temperature",
                "T_outer": "outer wall temperature",
                "r_out": "outer radius",
                "r_in": "inner radius",
            },
            required_assumptions=("steady_state", "1d_radial", "constant_k", "no_heat_generation"),
            positive_symbols=("k_ins", "L_run", "T_inner", "T_outer", "r_out", "r_in"),
        ),
        GoverningLaw(
            law_id="cooling_cop",
            name="Cooling Coefficient of Performance",
            domain="thermo_hvac",
            canonical_equation="COP_c = Q_evap / W_comp",
            canonical_symbols={
                "COP_c": "cooling coefficient performance",
                "Q_evap": "evaporator cooling capacity heat",
                "W_comp": "compressor electrical input power",
            },
            required_assumptions=("steady_state", "positive_compressor_work"),
            positive_symbols=("Q_evap", "W_comp"),
        ),
        GoverningLaw(
            law_id="heating_cop",
            name="Heating Coefficient of Performance",
            domain="thermo_hvac",
            canonical_equation="COP_h = Q_cond / W_comp",
            canonical_symbols={
                "COP_h": "heating coefficient performance",
                "Q_cond": "condenser heating capacity heat",
                "W_comp": "compressor electrical input power",
            },
            required_assumptions=("steady_state", "positive_compressor_work"),
            positive_symbols=("Q_cond", "W_comp"),
        ),
        GoverningLaw(
            law_id="transient_energy_balance",
            name="Transient Control-Volume Energy Balance",
            domain="thermo_hvac",
            canonical_equation="dE_dt = Q_in - Q_loss",
            canonical_symbols={
                "dE_dt": "stored energy change rate",
                "Q_in": "heat energy inflow rate",
                "Q_loss": "heat energy loss outflow rate",
            },
            required_assumptions=("no_shaft_work_or_mass_flow",),
            positive_symbols=(),
        ),
        # --- Electrical Circuits (6) ---
        GoverningLaw(
            law_id="ohms_law",
            name="Ohm's Law",
            domain="electrical_circuits",
            canonical_equation="V = I * R",
            canonical_symbols={
                "V": "voltage drop",
                "I": "electric current",
                "R": "electrical resistance",
            },
            required_assumptions=("ohmic_resistor", "dc_or_rms_resistive"),
            positive_symbols=("R",),
        ),
        GoverningLaw(
            law_id="joule_power",
            name="Joule Resistive Heating Power (Current Form)",
            domain="electrical_circuits",
            canonical_equation="P = I^2 * R",
            canonical_symbols={
                "P": "dissipated electrical power",
                "I": "electric current",
                "R": "electrical resistance",
            },
            required_assumptions=("ohmic_resistor", "dc_or_rms_values"),
            positive_symbols=("R",),
        ),
        GoverningLaw(
            law_id="resistive_power_v",
            name="Resistive Electrical Power (Voltage Form)",
            domain="electrical_circuits",
            canonical_equation="P = V^2 / R",
            canonical_symbols={
                "P": "dissipated electrical power",
                "V": "voltage drop",
                "R": "electrical resistance",
            },
            required_assumptions=("ohmic_resistor", "dc_or_rms_values"),
            positive_symbols=("R",),
        ),
        GoverningLaw(
            law_id="electric_power_vi",
            name="Electrical Power (Voltage-Current Product)",
            domain="electrical_circuits",
            canonical_equation="P = V * I",
            canonical_symbols={
                "P": "electrical power",
                "V": "voltage",
                "I": "electric current",
            },
            required_assumptions=("dc_or_unity_power_factor",),
            positive_symbols=(),
        ),
        GoverningLaw(
            law_id="voltage_divider",
            name="Unloaded Resistive Voltage Divider",
            domain="electrical_circuits",
            canonical_equation="V_out = V_in * R2 / (R1 + R2)",
            canonical_symbols={
                "V_out": "output voltage",
                "V_in": "input supply voltage",
                "R1": "upper series resistance 1",
                "R2": "lower output resistance 2",
            },
            required_assumptions=("unloaded_output", "ohmic_resistors"),
            positive_symbols=("R1", "R2"),
        ),
        GoverningLaw(
            law_id="kcl_two_branch",
            name="Kirchhoff's Current Law (Two Branches)",
            domain="electrical_circuits",
            canonical_equation="I_total = I_b1 + I_b2",
            canonical_symbols={
                "I_total": "total node current",
                "I_b1": "branch current 1",
                "I_b2": "branch current 2",
            },
            required_assumptions=("lumped_node", "consistent_reference_directions"),
            positive_symbols=(),
        ),
        # --- Fluid Systems (7) ---
        GoverningLaw(
            law_id="bernoulli_steady",
            name="Steady Incompressible Bernoulli Equation",
            domain="fluid_systems",
            canonical_equation="P_1 + (1/2) * rho * v_1^2 + rho * g * z_1 = P_2 + (1/2) * rho * v_2^2 + rho * g * z_2",
            canonical_symbols={
                "P_1": "upstream static pressure 1",
                "P_2": "downstream static pressure 2",
                "rho": "fluid density",
                "v_1": "upstream flow speed velocity 1",
                "v_2": "downstream flow speed velocity 2",
                "g": "gravitational acceleration",
                "z_1": "upstream elevation height 1",
                "z_2": "downstream elevation height 2",
            },
            required_assumptions=("steady_state", "incompressible", "inviscid", "along_streamline", "no_shaft_work"),
            positive_symbols=("rho", "g"),
        ),
        GoverningLaw(
            law_id="darcy_weisbach",
            name="Darcy-Weisbach Friction Head Loss",
            domain="fluid_systems",
            canonical_equation="h_f = f_d * (L_pipe / D_pipe) * (v^2 / (2 * g))",
            canonical_symbols={
                "h_f": "friction head loss",
                "f_d": "darcy friction factor",
                "L_pipe": "pipe length",
                "D_pipe": "pipe hydraulic diameter",
                "v": "mean flow velocity",
                "g": "gravitational acceleration",
            },
            required_assumptions=("steady_state", "incompressible", "fully_developed_pipe_flow"),
            positive_symbols=("f_d", "L_pipe", "D_pipe", "g"),
        ),
        GoverningLaw(
            law_id="reynolds_number",
            name="Reynolds Number",
            domain="fluid_systems",
            canonical_equation="Re = rho * v * D / mu",
            canonical_symbols={
                "Re": "reynolds number",
                "rho": "fluid density",
                "v": "flow velocity",
                "D": "characteristic diameter",
                "mu": "dynamic viscosity",
            },
            required_assumptions=("newtonian_fluid",),
            positive_symbols=("rho", "D", "mu"),
        ),
        GoverningLaw(
            law_id="dynamic_pressure",
            name="Incompressible Dynamic Pressure",
            domain="fluid_systems",
            canonical_equation="P_dyn = (1/2) * rho * v^2",
            canonical_symbols={
                "P_dyn": "dynamic pressure",
                "rho": "fluid density",
                "v": "flow speed velocity",
            },
            required_assumptions=("incompressible",),
            positive_symbols=("rho",),
        ),
        GoverningLaw(
            law_id="torricelli_velocity",
            name="Torricelli Efflux Velocity",
            domain="fluid_systems",
            canonical_equation="v_jet = sqrt(2 * g * H)",
            canonical_symbols={
                "v_jet": "efflux jet velocity",
                "g": "gravitational acceleration",
                "H": "hydraulic head height",
            },
            required_assumptions=("steady_state", "incompressible", "inviscid", "large_open_tank"),
            positive_symbols=("v_jet", "g", "H"),
        ),
        GoverningLaw(
            law_id="pump_shaft_power",
            name="Pump Shaft Input Power",
            domain="fluid_systems",
            canonical_equation="W_shaft = rho * g * Q_vol * H_pump / eta_pump",
            canonical_symbols={
                "W_shaft": "pump shaft input power",
                "rho": "fluid density",
                "g": "gravitational acceleration",
                "Q_vol": "volumetric flow rate",
                "H_pump": "pump total head",
                "eta_pump": "pump overall efficiency",
            },
            required_assumptions=("steady_state", "incompressible"),
            positive_symbols=("rho", "g", "Q_vol", "H_pump", "eta_pump"),
        ),
        GoverningLaw(
            law_id="continuity_area",
            name="1D Incompressible Continuity Equation",
            domain="fluid_systems",
            canonical_equation="Q_vol = A_pipe * v",
            canonical_symbols={
                "Q_vol": "volumetric flow rate",
                "A_pipe": "pipe cross sectional flow area",
                "v": "mean flow velocity",
            },
            required_assumptions=("steady_state", "incompressible", "uniform_velocity_profile"),
            positive_symbols=("A_pipe",),
        ),
        # --- Extended Mechanics, Structures & Vibrations (+5 -> 15) ---
        GoverningLaw(
            law_id="spring_potential_energy",
            name="Linear Elastic Spring Potential Energy",
            domain="mechanics_structures",
            canonical_equation="U_s = (1/2) * k_s * x^2",
            canonical_symbols={"U_s": "elastic strain energy", "k_s": "spring stiffness", "x": "displacement"},
            required_assumptions=("linear_elastic_spring",),
            positive_symbols=("k_s",),
        ),
        GoverningLaw(
            law_id="torsional_shear_stress",
            name="Circular Shaft Torsional Shear Stress",
            domain="mechanics_structures",
            canonical_equation="tau_max = T_torq * r_outer / J_polar",
            canonical_symbols={"tau_max": "maximum shear stress", "T_torq": "applied torque", "r_outer": "outer radius", "J_polar": "polar moment of inertia"},
            required_assumptions=("circular_cross_section", "linear_elastic"),
            positive_symbols=("r_outer", "J_polar"),
        ),
        GoverningLaw(
            law_id="centripetal_acceleration",
            name="Centripetal Acceleration",
            domain="mechanics_structures",
            canonical_equation="a_c = v^2 / r_path",
            canonical_symbols={"a_c": "centripetal acceleration", "v": "tangential speed", "r_path": "radius of curvature"},
            required_assumptions=("circular_path",),
            positive_symbols=("r_path",),
        ),
        GoverningLaw(
            law_id="damped_natural_frequency",
            name="Underdamped Natural Frequency",
            domain="mechanics_structures",
            canonical_equation="omega_d = omega_n * sqrt(1 - zeta^2)",
            canonical_symbols={"omega_d": "damped natural frequency", "omega_n": "undamped natural frequency", "zeta": "damping ratio"},
            required_assumptions=("underdamped_0_lt_zeta_lt_1", "linear_viscous_damping"),
            positive_symbols=("omega_d", "omega_n"),
        ),
        GoverningLaw(
            law_id="simply_supported_center_deflection",
            name="Simply Supported Beam Center Deflection (UDL)",
            domain="mechanics_structures",
            canonical_equation="delta_max = 5 * w_dist * L_beam^4 / (384 * E_mod * I_xx)",
            canonical_symbols={"delta_max": "maximum center deflection", "w_dist": "uniform distributed load per length", "L_beam": "beam span", "E_mod": "young modulus", "I_xx": "area moment inertia"},
            required_assumptions=("simply_supported", "uniform_distributed_load", "linear_elastic", "small_deflection"),
            positive_symbols=("L_beam", "E_mod", "I_xx"),
        ),
        # --- Extended Thermodynamics & Heat Transfer (+5 -> 14) ---
        GoverningLaw(
            law_id="fourier_conduction_1d",
            name="Fourier 1D Plane-Wall Conduction",
            domain="thermo_hvac",
            canonical_equation="Q_dot = k_th * A_area * (T1 - T2) / L_wall",
            canonical_symbols={"Q_dot": "conductive heat rate", "k_th": "thermal conductivity", "A_area": "wall area", "T1": "hot face temperature", "T2": "cold face temperature", "L_wall": "wall thickness"},
            required_assumptions=("steady_state", "1d_conduction", "constant_k"),
            positive_symbols=("k_th", "A_area", "L_wall"),
        ),
        GoverningLaw(
            law_id="carnot_cooling_cop",
            name="Carnot Cooling Coefficient of Performance",
            domain="thermo_hvac",
            canonical_equation="COP_carnot = T_evap / (T_cond - T_evap)",
            canonical_symbols={"COP_carnot": "carnot cooling cop", "T_evap": "cold reservoir absolute temp", "T_cond": "hot reservoir absolute temp"},
            required_assumptions=("reversible_carnot_cycle", "absolute_kelvin_temperatures", "T_cond_gt_T_evap"),
            positive_symbols=("T_evap", "T_cond"),
        ),
        GoverningLaw(
            law_id="carnot_heat_engine_efficiency",
            name="Carnot Heat-Engine Thermal Efficiency",
            domain="thermo_hvac",
            canonical_equation="eta_carnot = 1 - T_cold / T_hot",
            canonical_symbols={"eta_carnot": "carnot thermal efficiency", "T_cold": "sink absolute temp", "T_hot": "source absolute temp"},
            required_assumptions=("reversible_carnot_engine", "absolute_kelvin_temperatures"),
            positive_symbols=("T_cold", "T_hot"),
        ),
        GoverningLaw(
            law_id="compressor_isentropic_efficiency",
            name="Adiabatic Compressor Isentropic Efficiency",
            domain="thermo_hvac",
            canonical_equation="eta_is = (h_dis_s - h_suc) / (h_dis - h_suc)",
            canonical_symbols={"eta_is": "isentropic efficiency", "h_dis_s": "isentropic discharge enthalpy", "h_dis": "actual discharge enthalpy", "h_suc": "suction enthalpy"},
            required_assumptions=("adiabatic_compressor", "steady_flow"),
            positive_symbols=("eta_is",),
        ),
        GoverningLaw(
            law_id="latent_heat_rate",
            name="Phase-Change Latent Heat Transfer Rate",
            domain="thermo_hvac",
            canonical_equation="Q_dot = m_dot * h_fg",
            canonical_symbols={"Q_dot": "latent heat rate", "m_dot": "mass flow rate", "h_fg": "latent enthalpy of vaporization"},
            required_assumptions=("isobaric_complete_phase_change",),
            positive_symbols=("m_dot", "h_fg"),
        ),
        # --- Extended Electrical Circuits & Electromagnetics (+4 -> 10) ---
        GoverningLaw(
            law_id="capacitor_energy",
            name="Capacitor Stored Electrostatic Energy",
            domain="electrical_circuits",
            canonical_equation="E_cap = (1/2) * C_cap * V^2",
            canonical_symbols={"E_cap": "stored energy", "C_cap": "capacitance", "V": "voltage"},
            required_assumptions=("linear_time_invariant_capacitor",),
            positive_symbols=("C_cap",),
        ),
        GoverningLaw(
            law_id="inductor_energy",
            name="Inductor Stored Magnetic Energy",
            domain="electrical_circuits",
            canonical_equation="E_ind = (1/2) * L_ind * I^2",
            canonical_symbols={"E_ind": "stored magnetic energy", "L_ind": "inductance", "I": "current"},
            required_assumptions=("linear_time_invariant_inductor",),
            positive_symbols=("L_ind",),
        ),
        GoverningLaw(
            law_id="rc_time_constant",
            name="First-Order RC Time Constant",
            domain="electrical_circuits",
            canonical_equation="tau_rc = R * C_cap",
            canonical_symbols={"tau_rc": "rc time constant", "R": "resistance", "C_cap": "capacitance"},
            required_assumptions=("lumped_first_order_rc",),
            positive_symbols=("R", "C_cap"),
        ),
        GoverningLaw(
            law_id="rlc_resonant_frequency",
            name="Series/Parallel RLC Angular Resonant Frequency",
            domain="electrical_circuits",
            canonical_equation="omega_0 = 1 / sqrt(L_ind * C_cap)",
            canonical_symbols={"omega_0": "resonant angular frequency", "L_ind": "inductance", "C_cap": "capacitance"},
            required_assumptions=("ideal_lumped_lc_resonance",),
            positive_symbols=("omega_0", "L_ind", "C_cap"),
        ),
        # --- Extended Fluid Systems & Compressible Flow (+4 -> 11) ---
        GoverningLaw(
            law_id="drag_force",
            name="Aerodynamic / Hydrodynamic Drag Force",
            domain="fluid_systems",
            canonical_equation="F_drag = (1/2) * rho * v^2 * C_d * A_ref",
            canonical_symbols={"F_drag": "drag force", "rho": "fluid density", "v": "freestream speed", "C_d": "drag coefficient", "A_ref": "reference area"},
            required_assumptions=("steady_incompressible_drag_definition",),
            positive_symbols=("rho", "C_d", "A_ref"),
        ),
        GoverningLaw(
            law_id="hydrostatic_pressure",
            name="Incompressible Hydrostatic Pressure",
            domain="fluid_systems",
            canonical_equation="P_abs = P_0 + rho * g * h_depth",
            canonical_symbols={"P_abs": "absolute fluid pressure", "P_0": "surface pressure", "rho": "fluid density", "g": "gravitational acceleration", "h_depth": "fluid depth"},
            required_assumptions=("incompressible_fluid", "hydrostatic_equilibrium"),
            positive_symbols=("rho", "g"),
        ),
        GoverningLaw(
            law_id="mach_number",
            name="Ideal-Gas Acoustic Mach Number",
            domain="fluid_systems",
            canonical_equation="Ma = v / sqrt(gamma_gas * R_spec * T_abs)",
            canonical_symbols={"Ma": "mach number", "v": "flow speed", "gamma_gas": "specific heat ratio", "R_spec": "specific gas constant", "T_abs": "absolute static temperature"},
            required_assumptions=("calorically_perfect_ideal_gas", "absolute_kelvin_temperature"),
            positive_symbols=("gamma_gas", "R_spec", "T_abs"),
        ),
        GoverningLaw(
            law_id="hagen_poiseuille_flow",
            name="Hagen-Poiseuille Laminar Circular Pipe Flow",
            domain="fluid_systems",
            canonical_equation="Q_vol = pi * dP * r_pipe^4 / (8 * mu * L_pipe)",
            canonical_symbols={"Q_vol": "volumetric flow rate", "dP": "pressure drop", "r_pipe": "pipe inner radius", "mu": "dynamic viscosity", "L_pipe": "pipe length"},
            required_assumptions=("steady_laminar_newtonian_flow", "circular_pipe", "fully_developed"),
            positive_symbols=("r_pipe", "mu", "L_pipe"),
        ),
        # --- Extended HVAC-R Vapor-Compression, Airside & Electrical Commissioning (+10 -> 60) ---
        GoverningLaw(
            law_id="vapor_compression_energy_balance",
            name="Vapor-Compression Cycle First-Law Energy Balance",
            domain="thermo_hvac",
            canonical_equation="Q_cond = Q_evap + W_comp",
            canonical_symbols={
                "Q_cond": "condenser heat rejection rate",
                "Q_evap": "evaporator cooling heat absorption rate",
                "W_comp": "compressor electrical input power",
            },
            required_assumptions=("steady_state", "adiabatic_shell", "closed_refrigerant_cycle"),
            positive_symbols=("Q_cond", "Q_evap", "W_comp"),
        ),
        GoverningLaw(
            law_id="evaporator_superheat",
            name="Evaporator Suction Superheat",
            domain="thermo_hvac",
            canonical_equation="DeltaT_sh = T_suc - T_sat_evap",
            canonical_symbols={
                "DeltaT_sh": "suction superheat temperature difference",
                "T_suc": "compressor suction line temperature",
                "T_sat_evap": "evaporator saturation temperature",
            },
            required_assumptions=("consistent_temperature_scale",),
            positive_symbols=(),
        ),
        GoverningLaw(
            law_id="condenser_subcooling",
            name="Condenser Liquid-Line Subcooling",
            domain="thermo_hvac",
            canonical_equation="DeltaT_sc = T_sat_cond - T_liq",
            canonical_symbols={
                "DeltaT_sc": "liquid subcooling temperature difference",
                "T_sat_cond": "condenser saturation temperature",
                "T_liq": "condenser liquid line outlet temperature",
            },
            required_assumptions=("consistent_temperature_scale",),
            positive_symbols=(),
        ),
        GoverningLaw(
            law_id="refrigeration_capacity_enthalpy",
            name="Evaporator Refrigeration Capacity (Enthalpy Difference)",
            domain="thermo_hvac",
            canonical_equation="Q_evap = m_dot * (h_evap_out - h_evap_in)",
            canonical_symbols={
                "Q_evap": "evaporator cooling capacity",
                "m_dot": "refrigerant mass flow rate",
                "h_evap_out": "evaporator outlet specific enthalpy",
                "h_evap_in": "evaporator inlet specific enthalpy",
            },
            required_assumptions=("steady_flow", "negligible_ke_pe"),
            positive_symbols=("m_dot",),
        ),
        GoverningLaw(
            law_id="compressor_work_enthalpy",
            name="Adiabatic Compressor Power (Enthalpy Rise)",
            domain="thermo_hvac",
            canonical_equation="W_comp = m_dot * (h_dis - h_suc)",
            canonical_symbols={
                "W_comp": "compressor power input",
                "m_dot": "refrigerant mass flow rate",
                "h_dis": "compressor discharge specific enthalpy",
                "h_suc": "compressor suction specific enthalpy",
            },
            required_assumptions=("steady_flow", "adiabatic_compressor", "negligible_ke_pe"),
            positive_symbols=("m_dot",),
        ),
        GoverningLaw(
            law_id="carnot_heating_cop",
            name="Carnot Heating Coefficient of Performance",
            domain="thermo_hvac",
            canonical_equation="COP_h_carnot = T_cond / (T_cond - T_evap)",
            canonical_symbols={
                "COP_h_carnot": "carnot heating cop",
                "T_cond": "hot condenser absolute temperature",
                "T_evap": "cold evaporator absolute temperature",
            },
            required_assumptions=("reversible_carnot_cycle", "absolute_kelvin_temperatures", "T_cond_gt_T_evap"),
            positive_symbols=("T_cond", "T_evap"),
        ),
        GoverningLaw(
            law_id="airside_sensible_cooling",
            name="Airside Sensible Cooling Capacity",
            domain="thermo_hvac",
            canonical_equation="Q_sens = rho_air * V_dot * c_p_air * (T_ra - T_sa)",
            canonical_symbols={
                "Q_sens": "airside sensible cooling rate",
                "rho_air": "air mass density",
                "V_dot": "air volumetric flow rate",
                "c_p_air": "air constant pressure specific heat",
                "T_ra": "return air dry bulb temperature",
                "T_sa": "supply air dry bulb temperature",
            },
            required_assumptions=("steady_state", "sensible_only", "constant_air_properties"),
            positive_symbols=("rho_air", "V_dot", "c_p_air"),
        ),
        GoverningLaw(
            law_id="fan_affinity_power",
            name="Fan/Pump Cubic Speed Affinity Law (Power)",
            domain="fluid_systems",
            canonical_equation="P_2 = P_1 * (N_2 / N_1)^3",
            canonical_symbols={
                "P_2": "new fan shaft power at speed 2",
                "P_1": "baseline fan shaft power at speed 1",
                "N_2": "new rotational speed frequency 2",
                "N_1": "baseline rotational speed frequency 1",
            },
            required_assumptions=("fixed_system_curve", "constant_fluid_density", "constant_efficiency"),
            positive_symbols=("P_1", "N_1", "N_2"),
        ),
        GoverningLaw(
            law_id="parallel_resistance_two",
            name="Two Resistors in Parallel Equivalent Resistance",
            domain="electrical_circuits",
            canonical_equation="R_eq = (R1 * R2) / (R1 + R2)",
            canonical_symbols={
                "R_eq": "equivalent parallel resistance",
                "R1": "branch resistance 1",
                "R2": "branch resistance 2",
            },
            required_assumptions=("ohmic_resistors", "parallel_connection"),
            positive_symbols=("R1", "R2"),
        ),
        GoverningLaw(
            law_id="three_phase_real_power",
            name="Balanced Three-Phase AC Real Power",
            domain="electrical_circuits",
            canonical_equation="P_3ph = sqrt(3) * V_ll * I_line * PF",
            canonical_symbols={
                "P_3ph": "balanced three phase real power",
                "V_ll": "line to line rms voltage",
                "I_line": "line rms current",
                "PF": "power factor cosine phi",
            },
            required_assumptions=("balanced_three_phase_ac", "sinusoidal_rms"),
            positive_symbols=("V_ll", "I_line"),
        ),
        # --- Extended Textbook HVAC-R, Two-Phase, Psychrometric & Orifice Laws (+12 -> 72) ---
        GoverningLaw(
            law_id="coil_room_sensible_balance",
            name="Coil-to-Room First-Law Sensible Energy Balance",
            domain="thermo_hvac",
            canonical_equation="Q_sup = m_dot_air_eff * c_p_air * (T_sup - T_room)",
            canonical_symbols={
                "Q_sup": "supply air sensible heat rate delivered to room",
                "m_dot_air_eff": "effective air mass flow rate",
                "c_p_air": "air constant pressure specific heat",
                "T_sup": "supply air discharge temperature",
                "T_room": "conditioned room air temperature",
            },
            required_assumptions=("steady_state", "single_phase_air", "constant_cp", "effective_delivered_mass_flow"),
            positive_symbols=("m_dot_air_eff", "c_p_air"),
        ),
        GoverningLaw(
            law_id="zeotropic_dew_superheat",
            name="Zeotropic Refrigerant Dew-Point Suction Superheat",
            domain="thermo_hvac",
            canonical_equation="DeltaT_sh = T_suc - T_dew",
            canonical_symbols={
                "DeltaT_sh": "dew point suction superheat temperature difference",
                "T_suc": "compressor suction vapor temperature",
                "T_dew": "evaporator pressure dew point saturation temperature",
            },
            required_assumptions=("consistent_temperature_scale", "subcritical_pressure", "dew_point_reference_for_vapor_superheat"),
            positive_symbols=(),
        ),
        GoverningLaw(
            law_id="zeotropic_bubble_subcooling",
            name="Zeotropic Refrigerant Bubble-Point Liquid Subcooling",
            domain="thermo_hvac",
            canonical_equation="DeltaT_sc = T_bubble - T_liq",
            canonical_symbols={
                "DeltaT_sc": "bubble point liquid subcooling temperature difference",
                "T_bubble": "condenser pressure bubble point saturation temperature",
                "T_liq": "condenser liquid line outlet temperature",
            },
            required_assumptions=("consistent_temperature_scale", "subcritical_pressure", "bubble_point_reference_for_liquid_subcooling"),
            positive_symbols=(),
        ),
        GoverningLaw(
            law_id="zeotropic_temperature_glide",
            name="Isobaric Zeotropic Temperature Glide",
            domain="thermo_hvac",
            canonical_equation="DeltaT_glide = T_dew - T_bubble",
            canonical_symbols={
                "DeltaT_glide": "isobaric zeotropic temperature glide",
                "T_dew": "isobaric dew point saturation temperature",
                "T_bubble": "isobaric bubble point saturation temperature",
            },
            required_assumptions=("constant_pressure", "subcritical_pressure", "consistent_temperature_scale"),
            positive_symbols=(),
        ),
        GoverningLaw(
            law_id="gas_cooler_enthalpy_balance",
            name="Supercritical Gas-Cooler First-Law Enthalpy Balance",
            domain="thermo_hvac",
            canonical_equation="Q_gc = m_dot_r * (h_in - h_out)",
            canonical_symbols={
                "Q_gc": "gas cooler heat rejection rate",
                "m_dot_r": "refrigerant mass flow rate",
                "h_in": "gas cooler inlet specific enthalpy",
                "h_out": "gas cooler outlet specific enthalpy",
            },
            required_assumptions=("steady_flow", "supercritical_or_single_phase_heat_rejection", "negligible_ke_pe"),
            positive_symbols=("m_dot_r",),
        ),
        GoverningLaw(
            law_id="moist_air_enthalpy",
            name="Psychrometric Moist-Air Specific Enthalpy",
            domain="thermo_hvac",
            canonical_equation="h_ma = c_p_a * T + W * (h_fg0 + c_p_v * T)",
            canonical_symbols={
                "h_ma": "moist air specific enthalpy per dry air mass",
                "c_p_a": "dry air constant pressure specific heat",
                "T": "dry bulb temperature relative to zero celsius enthalpy datum",
                "T_db": "dry bulb temperature",
                "T_0": "zero celsius reference datum temperature",
                "W": "humidity ratio moisture mass per dry air mass",
                "h_fg0": "water vaporization latent enthalpy at zero celsius datum",
                "c_p_v": "water vapor constant pressure specific heat",
            },
            required_assumptions=("ideal_gas_air_vapor_mixture", "zero_celsius_enthalpy_datum", "constant_specific_heats"),
            positive_symbols=("c_p_a", "h_fg0", "c_p_v"),
            alternate_equations=("h_ma = c_p_a * (T_db - T_0) + W * (h_fg0 + c_p_v * (T_db - T_0))",),
        ),
        GoverningLaw(
            law_id="coil_total_energy_balance",
            name="Moist-Air Coil Total Energy Balance (Sensible + Latent)",
            domain="thermo_hvac",
            canonical_equation="Q_total = Q_sens + Q_lat",
            canonical_symbols={
                "Q_total": "total coil heat transfer rate",
                "Q_sens": "sensible heat transfer rate",
                "Q_lat": "latent heat transfer rate",
            },
            required_assumptions=("steady_state", "consistent_heat_sign_convention"),
            positive_symbols=(),
        ),
        GoverningLaw(
            law_id="sensible_heat_ratio",
            name="Coil and Space Sensible Heat Ratio (SHR)",
            domain="thermo_hvac",
            canonical_equation="SHR = Q_sens / (Q_sens + Q_lat)",
            canonical_symbols={
                "SHR": "sensible heat ratio",
                "Q_sens": "sensible heat transfer rate",
                "Q_lat": "latent heat transfer rate",
                "Q_total": "total coil heat transfer rate",
            },
            required_assumptions=("nonzero_total_load",),
            positive_symbols=(),
            alternate_equations=("SHR = Q_sens / Q_total",),
        ),
        GoverningLaw(
            law_id="airside_latent_load",
            name="Airside Latent Heat Transfer Rate (Moisture Removal)",
            domain="thermo_hvac",
            canonical_equation="Q_lat = m_dot_da * h_fg * (W_in - W_out)",
            canonical_symbols={
                "Q_lat": "airside latent heat transfer rate",
                "m_dot_da": "dry air mass flow rate",
                "h_fg": "water latent enthalpy of vaporization",
                "W_in": "inlet air humidity ratio",
                "W_out": "outlet air humidity ratio",
            },
            required_assumptions=("steady_state", "constant_latent_heat"),
            positive_symbols=("m_dot_da", "h_fg"),
        ),
        GoverningLaw(
            law_id="two_phase_mixture_enthalpy",
            name="Two-Phase Vapor-Liquid Mixture Specific Enthalpy",
            domain="thermo_hvac",
            canonical_equation="h_mix = h_f + x_q * (h_g - h_f)",
            canonical_symbols={
                "h_mix": "two phase mixture specific enthalpy",
                "h_f": "saturated liquid specific enthalpy",
                "h_g": "saturated vapor specific enthalpy",
                "x_q": "vapor mass quality fraction",
            },
            required_assumptions=("subcritical_two_phase_equilibrium", "0_le_x_q_le_1"),
            positive_symbols=(),
        ),
        GoverningLaw(
            law_id="compressor_volumetric_mass_flow",
            name="Positive-Displacement Compressor Mass Flow Rate",
            domain="thermo_hvac",
            canonical_equation="m_dot_r = eta_vol * rho_suc * V_disp * N_comp",
            canonical_symbols={
                "m_dot_r": "refrigerant mass flow rate",
                "eta_vol": "compressor volumetric efficiency",
                "rho_suc": "suction vapor density",
                "V_disp": "compressor swept displacement volume per revolution",
                "N_comp": "compressor rotational speed frequency",
            },
            required_assumptions=("positive_displacement_compressor", "steady_state"),
            positive_symbols=("eta_vol", "rho_suc", "V_disp", "N_comp"),
        ),
        GoverningLaw(
            law_id="expansion_valve_orifice_flow",
            name="Incompressible Orifice and Expansion-Valve Mass Flow",
            domain="fluid_systems",
            canonical_equation="m_dot = C_d * A_orf * sqrt(2 * rho * dP)",
            canonical_symbols={
                "m_dot": "mass flow rate through orifice valve",
                "C_d": "discharge flow coefficient",
                "A_orf": "orifice effective flow area",
                "rho": "upstream fluid density",
                "dP": "pressure drop across orifice",
            },
            required_assumptions=("steady_incompressible_orifice_flow", "positive_pressure_drop"),
            positive_symbols=("m_dot", "C_d", "A_orf", "rho", "dP"),
        ),
    ]


GOVERNING_LAWS: Dict[str, GoverningLaw] = {law.law_id: law for law in _default_laws()}


def register_governing_law(law: GoverningLaw) -> None:
    """Register or replace a canonical governing law in the global registry."""
    key = law.law_id.strip()
    if not key:
        raise ValueError("GoverningLaw.law_id must be a non-empty string.")
    if "=" not in law.canonical_equation:
        raise ValueError(f"GoverningLaw '{key}' canonical_equation must contain '='.")
    GOVERNING_LAWS[key] = law


def list_governing_laws(domain: Optional[str] = None) -> List[GoverningLaw]:
    """Return all registered governing laws, optionally filtered by domain."""
    if domain is None:
        return list(GOVERNING_LAWS.values())
    dom = domain.strip().lower()
    return [law for law in GOVERNING_LAWS.values() if law.domain.strip().lower() == dom]


# ---------------------------------------------------------------------------
# Exact Recursive-Descent Tokenizer & AST-Free SymPy Parser (No eval/nsimplify)
# ---------------------------------------------------------------------------

def _tokenize_law_expr(expr: str) -> Tuple[List[Tuple[str, str]], Optional[str]]:
    cleaned = expr.strip().replace("**", "^").replace("·", "*").replace("−", "-")
    if not cleaned:
        return [], "Empty expression."
    for bad in (":=", "==", ">=", "<=", "∫", "∂", "∑"):
        if bad in cleaned:
            return [], f"Unsupported operator '{bad}' in symbolic law expression."

    tokens: List[Tuple[str, str]] = []
    i = 0
    n = len(cleaned)
    while i < n:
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
                return [], f"Malformed numeric literal '{cleaned[start:i]}'."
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
            return [], f"Unsupported character '{ch}' in expression."
    return tokens, None


def _collect_identifiers(
    tokens: Sequence[Tuple[str, str]],
    *,
    allow_e_as_symbol: bool = False,
) -> Tuple[Set[str], Optional[str]]:
    """Extract variable identifiers (excluding function names and builtin constants).

    When ``allow_e_as_symbol=True`` (e.g. a canonical law explicitly declares ``'e'``
    such as elementary charge in the fine-structure constant), ``'e'`` is treated as
    a physical variable rather than Euler's constant ``sp.E``.
    """
    ids: Set[str] = set()
    unsupported: List[str] = []
    n = len(tokens)
    for idx, (kind, text) in enumerate(tokens):
        if kind != "ID":
            continue
        next_is_lparen = (idx + 1 < n and tokens[idx + 1][0] == "(")
        if next_is_lparen:
            if text.lower() not in SUPPORTED_LAW_FUNCTIONS:
                unsupported.append(text)
        else:
            if text.lower() in UNSUPPORTED_LAW_KEYWORDS:
                unsupported.append(text)
            elif text == "pi":
                continue
            elif text == "e" and not allow_e_as_symbol:
                continue
            else:
                ids.add(text)
    if unsupported:
        return set(), f"Unsupported function or symbolic construct(s): {', '.join(unsupported)}."
    return ids, None


def _parse_equation_to_sympy(
    equation: str,
    sp: Any,
    symbol_objs: Mapping[str, Any],
) -> Tuple[Optional[Any], Optional[Any], Optional[str]]:
    """Parse ``lhs = rhs`` directly into exact SymPy expressions.

    Decimal literals are parsed via ``sp.Rational(raw_text)`` so terminating
    decimals like ``0.5`` equal ``1/2`` exactly while approximations like ``0.33``
    remain ``33/100`` and are NEVER silently rounded to ``1/3``.
    """
    tokens, tok_err = _tokenize_law_expr(equation)
    if tok_err is not None:
        return None, None, tok_err

    eq_indices = [idx for idx, (k, _) in enumerate(tokens) if k == "="]
    if len(eq_indices) != 1:
        return None, None, "Equation must contain exactly one '=' separating LHS and RHS."

    func_map: Dict[str, Callable[..., Any]] = {
        "sqrt": sp.sqrt,
        "cbrt": lambda x: x ** sp.Rational(1, 3),
        "abs": sp.Abs,
        "ln": sp.log,
        "log": sp.log,
        "log10": lambda x: sp.log(x, 10),
        "exp": sp.exp,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
    }

    def parse_side(side_tokens: Sequence[Tuple[str, str]]) -> Any:
        if not side_tokens:
            raise SyntaxError("Empty side in equation.")
        pos = [0]

        def peek() -> Optional[Tuple[str, str]]:
            return side_tokens[pos[0]] if pos[0] < len(side_tokens) else None

        def consume(expected: Optional[str] = None) -> Tuple[str, str]:
            if pos[0] >= len(side_tokens):
                raise SyntaxError(f"Unexpected end of expression (expected '{expected}').")
            tk = side_tokens[pos[0]]
            if expected is not None and tk[0] != expected:
                raise SyntaxError(f"Expected '{expected}', got '{tk[1]}'.")
            pos[0] += 1
            return tk

        def parse_add() -> Any:
            left = parse_mul()
            while True:
                tk = peek()
                if tk is None or tk[0] not in ("+", "-"):
                    break
                op = consume()[0]
                right = parse_mul()
                left = left + right if op == "+" else left - right
            return left

        def parse_mul() -> Any:
            left = parse_unary()
            while True:
                tk = peek()
                if tk is None or tk[0] not in ("*", "/"):
                    break
                op = consume()[0]
                right = parse_unary()
                if op == "*":
                    left = left * right
                else:
                    if right == 0:
                        raise ZeroDivisionError("Division by literal zero in equation.")
                    left = left / right
            return left

        def parse_unary() -> Any:
            tk = peek()
            if tk is not None and tk[0] in ("+", "-"):
                op = consume()[0]
                inner = parse_unary()
                return inner if op == "+" else -inner
            return parse_pow()

        def parse_pow() -> Any:
            base = parse_atom()
            tk = peek()
            if tk is not None and tk[0] == "^":
                consume("^")
                # Right-associative exponentiation, allowing unary sign (e.g. x^-2)
                exp_val = parse_unary()
                return base ** exp_val
            return base

        def parse_atom() -> Any:
            tk = peek()
            if tk is None:
                raise SyntaxError("Unexpected end of expression.")
            if tk[0] == "(":
                consume("(")
                inner = parse_add()
                consume(")")
                return inner
            if tk[0] == "NUM":
                raw = consume("NUM")[1]
                if "." not in raw and "e" not in raw and "E" not in raw:
                    return sp.Integer(int(raw))
                return sp.Rational(raw)
            if tk[0] == "ID":
                name = consume("ID")[1]
                nxt = peek()
                if nxt is not None and nxt[0] == "(":
                    consume("(")
                    args: List[Any] = []
                    if peek() is not None and peek()[0] != ")":  # type: ignore[index]
                        args.append(parse_add())
                        while peek() is not None and peek()[0] == ",":  # type: ignore[index]
                            consume(",")
                            args.append(parse_add())
                    consume(")")
                    fn = func_map.get(name.lower())
                    if fn is None:
                        raise ValueError(f"Unsupported function '{name}'.")
                    if len(args) != 1:
                        raise ValueError(f"Function '{name}' expects 1 argument, got {len(args)}.")
                    return fn(args[0])
                if name in symbol_objs:
                    return symbol_objs[name]
                if name == "pi":
                    return sp.pi
                if name == "e":
                    return sp.E
                return sp.Symbol(name, real=True)
            raise SyntaxError(f"Unexpected token '{tk[1]}'.")

        expr = parse_add()
        if pos[0] != len(side_tokens):
            raise SyntaxError(f"Unexpected trailing token '{side_tokens[pos[0]][1]}'.")
        return expr

    try:
        eq_idx = eq_indices[0]
        lhs_expr = parse_side(tokens[:eq_idx])
        rhs_expr = parse_side(tokens[eq_idx + 1:])
        return lhs_expr, rhs_expr, None
    except (SyntaxError, ValueError, ZeroDivisionError) as exc:
        return None, None, str(exc)


# ---------------------------------------------------------------------------
# Role-Based Symbol Mapping via OrthogonalStructureStore
# ---------------------------------------------------------------------------

def _tokenize_role_text(text: str) -> Set[str]:
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    raw = re.findall(r"[A-Za-z0-9]+", spaced.lower())
    out: Set[str] = set()
    for tok in raw:
        if tok in _ROLE_STOP_WORDS:
            continue
        out.add(tok)
    return out


def _resolve_symbol_mapping(
    user_syms: Set[str],
    law: GoverningLaw,
    symbol_map: Optional[Mapping[str, str]],
    orthogonal_store: Optional[OrthogonalStructureStore],
) -> Tuple[Dict[str, str], List[str]]:
    """Build an injective ``{user_symbol: canonical_symbol}`` mapping.

    Precedence:
      1. Explicit ``symbol_map`` entries.
      2. Exact identity match (user symbol already equals a canonical symbol).
      3. Unambiguous optimal bipartite match from ``OrthogonalStructureStore``
         roles (exact canonical key match or maximal token-overlap role match;
         ties are NEVER guessed silently).
    """
    notes: List[str] = []
    mapping: Dict[str, str] = {}
    used_canon: Set[str] = set()
    canon_set = set(law.canonical_symbols.keys())

    # 1. Explicit mapping
    if symbol_map:
        for u_sym, c_sym in symbol_map.items():
            mapping[str(u_sym)] = str(c_sym)
            used_canon.add(str(c_sym))

    # 2. Direct canonical identity for unmapped symbols
    for u_sym in sorted(user_syms):
        if u_sym not in mapping and u_sym in canon_set and u_sym not in used_canon:
            mapping[u_sym] = u_sym
            used_canon.add(u_sym)

    # 3. Automatic role matching from OrthogonalStructureStore
    unmapped_users = sorted(u for u in user_syms if u not in mapping)
    unmapped_canons = sorted(c for c in canon_set if c not in used_canon)
    if orthogonal_store is not None and unmapped_users and unmapped_canons:
        by_sym = {rec.recovered_symbol: rec for rec in orthogonal_store.query_all()}
        matchable_users = [u for u in unmapped_users if u in by_sym]

        def score_pair(u_sym: str, c_sym: str) -> float:
            rec = by_sym[u_sym]
            role_low = rec.role.strip().lower()
            comp_role_low = f"{rec.component}_{rec.role}".strip().lower()
            if role_low == c_sym.lower():
                return 100.0
            if comp_role_low == c_sym.lower():
                return 95.0
            desc = law.canonical_symbols[c_sym]
            desc_tokens = _tokenize_role_text(desc) | _tokenize_role_text(c_sym)
            entry_tokens = _tokenize_role_text(rec.component) | _tokenize_role_text(rec.role)
            role_tokens = _tokenize_role_text(rec.role)
            if role_tokens and role_tokens == _tokenize_role_text(desc):
                return 90.0
            if entry_tokens and entry_tokens == _tokenize_role_text(desc):
                return 88.0
            overlap_all = entry_tokens & desc_tokens
            if not overlap_all:
                return 0.0
            # Penalize digit mismatch when both entry and canonical symbol specify numeric indices
            e_digits = {t for t in entry_tokens if t.isdigit()}
            c_digits = {t for t in desc_tokens if t.isdigit()}
            if e_digits and c_digits and not (e_digits & c_digits):
                return 0.0
            recall_entry = len(overlap_all) / len(entry_tokens)
            jaccard = len(overlap_all) / len(entry_tokens | desc_tokens)
            overlap_role = len(role_tokens & desc_tokens) / len(role_tokens) if role_tokens else 0.0
            return 10.0 * (0.5 * recall_entry + 0.3 * jaccard + 0.2 * overlap_role)

        # Compute exact score matrix and find optimal injective assignment (laws have <= 8 symbols)
        scores: Dict[Tuple[str, str], float] = {}
        for u in matchable_users:
            for c in unmapped_canons:
                sc = score_pair(u, c)
                if sc > 0.0:
                    scores[(u, c)] = sc

        if scores:
            best_score = -1.0
            best_assigns: List[Dict[str, str]] = []
            # Only search over candidate canonical slots with positive edge scores
            if len(matchable_users) <= len(unmapped_canons) and len(unmapped_canons) <= 8:
                for perm in permutations(unmapped_canons, len(matchable_users)):
                    cur: Dict[str, str] = {}
                    total = 0.0
                    for u, c in zip(matchable_users, perm):
                        sc = scores.get((u, c), 0.0)
                        if sc > 0.0:
                            cur[u] = c
                            total += sc
                    if total > best_score + 1e-12:
                        best_score = total
                        best_assigns = [cur]
                    elif abs(total - best_score) <= 1e-12 and cur not in best_assigns:
                        best_assigns.append(cur)
            else:
                # Greedy strictly-dominant fallback for larger custom laws
                cur_g: Dict[str, str] = {}
                taken_c: Set[str] = set()
                for u in matchable_users:
                    cands = sorted(
                        ((sc, c) for (uu, c), sc in scores.items() if uu == u and c not in taken_c),
                        reverse=True,
                    )
                    if not cands:
                        continue
                    if len(cands) >= 2 and abs(cands[0][0] - cands[1][0]) <= 1e-12:
                        notes.append(f"Ambiguous OrthogonalStructureStore role match for '{u}'; supply explicit symbol_map.")
                        continue
                    cur_g[u] = cands[0][1]
                    taken_c.add(cands[0][1])
                best_assigns = [cur_g]

            if len(best_assigns) == 1:
                for u, c in best_assigns[0].items():
                    mapping[u] = c
                    used_canon.add(c)
                if best_assigns[0]:
                    notes.append(f"Resolved {len(best_assigns[0])} symbol(s) via OrthogonalStructureStore role matching.")
            elif len(best_assigns) > 1:
                # Keep only assignments identical across every optimal tie; leave ambiguous pairs unmapped
                common_items = set(best_assigns[0].items())
                for a in best_assigns[1:]:
                    common_items &= set(a.items())
                for u, c in sorted(common_items):
                    mapping[u] = c
                    used_canon.add(c)
                ambig = sorted(u for u in matchable_users if u not in mapping)
                if ambig:
                    notes.append(
                        f"Ambiguous OrthogonalStructureStore role match for {ambig}; supply explicit symbol_map."
                    )

    return mapping, notes


# ---------------------------------------------------------------------------
# Exact Symbolic Equivalence & First-Principles Defect Classification
# ---------------------------------------------------------------------------

def _is_nonzero_finite_const(expr: Any) -> bool:
    if expr is None or expr.free_symbols:
        return False
    return bool(expr.is_finite is True and expr != 0)


def _is_zero_exact(expr: Any, sp: Any) -> bool:
    if expr == 0:
        return True
    if sp.expand(expr) == 0:
        return True
    return bool(sp.simplify(expr) == 0)


def _normalize_ratio(expr: Any, sp: Any) -> Any:
    """Simplify an algebraic ratio strictly under declared real/positive assumptions."""
    if expr is None:
        return None
    r = sp.cancel(expr)
    if r.is_number:
        return r
    if not r.free_symbols:
        return sp.simplify(r)
    if r.has(sp.log, sp.exp, sp.sin, sp.cos, sp.tan, sp.Pow):
        return sp.simplify(sp.expand_log(r, force=False))
    return r


def _decompose_additive_terms(expr: Any, sp: Any) -> Dict[Any, Any]:
    """Expand ``expr`` into ``{symbol_dependent_basis: exact_constant_coeff}``.

    Separates symbol-free constants (including ``pi``, exact rationals, and
    signs) from the symbolic basis term so missing factors like ``2*pi`` or
    ``1/2`` remain on the exact same basis key as the canonical term.
    """
    expanded = sp.expand(expr)
    out: Dict[Any, Any] = {}
    for term in sp.Add.make_args(expanded):
        if term == 0:
            continue
        f_syms = term.free_symbols
        if not f_syms:
            key = sp.Integer(1)
            coeff = term
        else:
            coeff, key = term.as_independent(*f_syms, as_Add=False)
            key = sp.powsimp(key)
        out[key] = sp.simplify(out.get(key, sp.Integer(0)) + coeff)
    # Remove any terms whose combined coefficient simplified to zero
    return {k: v for k, v in out.items() if not _is_zero_exact(v, sp)}


def _format_signed_terms(term_map: Mapping[Any, Any], keys: Sequence[Any]) -> str:
    parts: List[str] = []
    for k in sorted(keys, key=str):
        c = term_map[k]
        if k == 1:
            parts.append(str(c))
        elif c == 1:
            parts.append(str(k))
        elif c == -1:
            parts.append(f"-{k}")
        else:
            parts.append(f"{c}*{k}")
    return ", ".join(parts)


def _check_residual_equivalence(num_p: Any, num_c: Any, sp: Any) -> Tuple[bool, Optional[Any]]:
    """Prove whether ``num_p == k * num_c`` for a nonzero symbol-free constant ``k``."""
    if num_c == 0 or num_p == 0:
        return False, None
    ratio = _normalize_ratio(num_p / num_c, sp)
    if _is_nonzero_finite_const(ratio):
        return True, ratio
    # Try expanded-log forms (handles ln(a/b) vs ln(a) - ln(b) when a, b > 0)
    p_log = sp.expand(sp.expand_log(num_p, force=False))
    c_log = sp.expand(sp.expand_log(num_c, force=False))
    if c_log != 0 and p_log != 0:
        ratio2 = _normalize_ratio(p_log / c_log, sp)
        if _is_nonzero_finite_const(ratio2):
            return True, ratio2
    return False, ratio


def _try_solve_unique(expr: Any, sym: Any, sp: Any) -> Optional[Any]:
    if sym not in expr.free_symbols:
        return None
    try:
        sols = sp.solve(expr, sym)
    except Exception:
        return None
    if not sols or len(sols) != 1:
        return None
    return sols[0]


def _classify_term_map_defect(
    c_terms: Dict[Any, Any],
    p_terms: Dict[Any, Any],
    sp: Any,
    law: GoverningLaw,
    context_label: str,
) -> Optional[Tuple[str, str, List[str], str]]:
    """Compare canonical vs proposed additive term maps up to a uniform nonzero constant scale.

    Clearing denominators via ``sp.together`` multiplies residuals by the LCM of their
    denominators (e.g. Bernoulli with kinetic head ``1/2`` scales by ``2`` while Bernoulli
    missing kinetic head scales by ``1``). Comparing coefficients up to the single shared
    nonzero constant ratio ``alpha = p_k / c_k`` eliminates artificial LCM mismatches from
    first principles while still flagging any non-uniform coefficient as ``constant_factor``
    or flipped sign as ``sign_inversion``.
    """
    if not c_terms or not p_terms:
        return None

    c_keys = set(c_terms)
    p_keys = set(p_terms)
    common = sorted(c_keys & p_keys, key=str)
    if not common:
        return None

    missing = c_keys - p_keys
    extra = p_keys - c_keys

    # Compute exact coefficient ratio p_k / c_k on each shared basis term
    shared_ratios: Dict[Any, Any] = {k: _normalize_ratio(p_terms[k] / c_terms[k], sp) for k in common}

    # Pick the modal constant nonzero scale alpha (most frequent exact ratio among shared terms)
    const_ratios = [r for r in shared_ratios.values() if _is_nonzero_finite_const(r)]
    if const_ratios:
        def _count_matches(cand: Any) -> int:
            return sum(1 for r in const_ratios if _is_zero_exact(r - cand, sp))
        alpha = max(const_ratios, key=_count_matches)
    else:
        alpha = sp.Integer(1)

    # Rescale canonical terms by alpha so both maps live in the exact same residual scaling
    c_scaled = {k: sp.simplify(alpha * v) if not (alpha.is_number and v.is_number) else alpha * v for k, v in c_terms.items()}

    # Case A: identical additive basis terms -> sign inversion or constant factor mismatch
    if c_keys == p_keys:
        diff_keys = [k for k in common if not _is_zero_exact(p_terms[k] - c_scaled[k], sp)]
        if not diff_keys:
            return None
        rel_ratios = {k: _normalize_ratio(p_terms[k] / c_scaled[k], sp) for k in diff_keys}
        if all(r == -1 for r in rel_ratios.values()):
            term_desc = "; ".join(
                f"{k} (proposed coeff {p_terms[k]} vs canonical {c_scaled[k]})"
                for k in sorted(diff_keys, key=str)
            )
            return (
                "sign_inversion",
                f"Sign inversion detected in {context_label}: {len(diff_keys)} term(s) have flipped +/- sign.",
                [f"Flipped sign term(s): {term_desc}."],
                f"Invert the sign of the flagged term(s) ({term_desc}) to match `{law.canonical_equation}`.",
            )
        if all(_is_nonzero_finite_const(r) for r in rel_ratios.values()):
            uniq = sorted({str(r) for r in rel_ratios.values()})
            detail = "; ".join(
                f"{k} (ratio={rel_ratios[k]}: proposed {p_terms[k]} vs canonical {c_scaled[k]})"
                for k in sorted(diff_keys, key=str)
            )
            return (
                "constant_factor",
                f"Constant factor mismatch in {context_label}: proposed coefficient(s) differ by factor(s) {', '.join(uniq)}.",
                [f"Mismatched coefficient(s): {detail}."],
                f"Correct the numerical/symbolic constant factor(s) ({detail}) to match `{law.canonical_equation}`.",
            )
        return None

    # Check whether all shared basis terms match identically after uniform scaling by alpha
    common_exact = all(_is_zero_exact(p_terms[k] - c_scaled[k], sp) for k in common)

    # Case B: exact subset -> missing additive physical term(s)
    if missing and not extra and common_exact:
        miss_txt = _format_signed_terms(c_scaled, list(missing))
        return (
            "missing_term",
            f"Missing additive physical term(s) in {context_label}: {miss_txt}.",
            [f"Canonical equation includes term(s) absent from proposed equation: {miss_txt}."],
            f"Restore the missing term(s) ({miss_txt}) required by `{law.canonical_equation}`.",
        )

    # Case C: exact superset -> spurious additive physical term(s)
    if extra and not missing and common_exact:
        ext_txt = _format_signed_terms(p_terms, list(extra))
        return (
            "spurious_term",
            f"Spurious extra additive term(s) in {context_label}: {ext_txt}.",
            [f"Proposed equation contains extra term(s) not present in `{law.canonical_equation}`: {ext_txt}."],
            f"Remove the spurious term(s) ({ext_txt}) or switch to the governing law that accounts for them (canonical: `{law.canonical_equation}`).",
        )

    return None


def _classify_defect(
    c_lhs: Any,
    c_rhs: Any,
    p_lhs: Any,
    p_rhs: Any,
    c_diff: Any,
    p_diff: Any,
    num_c: Any,
    num_p: Any,
    law: GoverningLaw,
    sp: Any,
    sym_map: Dict[str, str],
) -> LawVerificationResult:
    """Classify a non-equivalent proposed equation from first-principles algebra."""
    c_syms = c_diff.free_symbols
    p_syms = p_diff.free_symbols
    c_names = {s.name for s in c_syms}
    p_names = {s.name for s in p_syms}

    # Check degenerate tautology / zero equation (e.g. F = F or 0 = 0)
    if sp.simplify(p_diff) == 0:
        return LawVerificationResult(
            law_id=law.law_id,
            status="failed",
            algebraically_equivalent=False,
            defect_type="missing_symbol",
            summary="Degenerate identity (e.g., X = X or 0 = 0) does not encode the governing law.",
            diagnostics=[f"Canonical law `{law.canonical_equation}` requires symbols {sorted(c_names)}."],
            feedback=f"Rewrite the relation to express `{law.canonical_equation}` rather than a trivial identity.",
            canonical_equation=law.canonical_equation,
            symbol_mapping=sym_map,
        )

    # Check completely disjoint symbol set (unmapped aliases)
    if not (c_names & p_names):
        return LawVerificationResult(
            law_id=law.law_id,
            status="failed",
            algebraically_equivalent=False,
            defect_type="missing_symbol",
            summary=(
                f"No canonical symbols of `{law.law_id}` matched the proposed equation "
                f"(expected {sorted(c_names)}, found {sorted(p_names)})."
            ),
            diagnostics=[
                f"Canonical symbols: {law.canonical_symbols}.",
                "Supply explicit `symbol_map={user_sym: canonical_sym}` or an `OrthogonalStructureStore` with role bindings.",
            ],
            feedback=(
                f"Map your equation's symbols {sorted(p_names)} to canonical symbols {sorted(c_names)} "
                f"for `{law.canonical_equation}` using `symbol_map` or `orthogonal_store`."
            ),
            canonical_equation=law.canonical_equation,
            symbol_mapping=sym_map,
        )

    # Isolate target canonical symbol when canonical LHS is a single symbol (31/32 laws)
    # or a simple product like ideal_gas (P*V = n*R_u*T)
    target_sym: Optional[Any] = None
    if c_lhs.is_Symbol:
        target_sym = c_lhs
    elif len(c_lhs.free_symbols) == 1:
        target_sym = next(iter(c_lhs.free_symbols))
    elif c_lhs.is_Mul and c_lhs.free_symbols:
        # Deterministic pick: first canonical symbol on LHS (e.g. P in P*V = n*R_u*T)
        first_name = next((n for n in law.canonical_symbols if sp.Symbol(n, real=True, positive=(n in law.positive_symbols)) in c_lhs.free_symbols), None)
        if first_name is not None:
            target_sym = sp.Symbol(first_name, real=True, positive=(first_name in law.positive_symbols))

    e_canon = _try_solve_unique(c_diff, target_sym, sp) if target_sym is not None else None
    e_prop = _try_solve_unique(p_diff, target_sym, sp) if target_sym is not None else None

    if e_canon is not None and e_prop is not None:
        # 1. Exact constant ratio (or global sign inversion ratio == -1)
        if e_canon != 0 and e_prop != 0:
            ratio = _normalize_ratio(e_prop / e_canon, sp)
            if ratio == -1:
                return LawVerificationResult(
                    law_id=law.law_id,
                    status="failed",
                    algebraically_equivalent=False,
                    defect_type="sign_inversion",
                    summary=f"Global sign inversion: proposed `{target_sym}` is exact negative of canonical expression.",
                    diagnostics=[
                        f"Canonical: {target_sym} = {e_canon}",
                        f"Proposed (rearranged): {target_sym} = {e_prop}",
                        "Exact symbolic ratio proposed / canonical = -1.",
                    ],
                    feedback=f"Invert the overall sign so `{target_sym}` matches `{law.canonical_equation}`.",
                    canonical_equation=law.canonical_equation,
                    symbol_mapping=sym_map,
                )
            if _is_nonzero_finite_const(ratio) and ratio != 1:
                inv_note = " (with sign inversion)" if (ratio.is_real and ratio < 0) else ""
                return LawVerificationResult(
                    law_id=law.law_id,
                    status="failed",
                    algebraically_equivalent=False,
                    defect_type="constant_factor",
                    summary=f"Exact constant-factor error{inv_note}: proposed / canonical = {ratio}.",
                    diagnostics=[
                        f"Canonical: {target_sym} = {e_canon}",
                        f"Proposed (rearranged): {target_sym} = {e_prop}",
                        f"Exact symbolic ratio proposed / canonical = {ratio} (expected 1).",
                    ],
                    feedback=(
                        f"Multiply the RHS expression for `{target_sym}` by {sp.simplify(1 / ratio)} "
                        f"to eliminate the exact {ratio}x constant-factor error and match `{law.canonical_equation}`."
                    ),
                    canonical_equation=law.canonical_equation,
                    symbol_mapping=sym_map,
                )

        # 2. Additive term comparison on solved expressions (catches T1+T2, T1^4+T2^4, dE_dt=Q_in, F=m*a+F_drag)
        c_rhs_terms = _decompose_additive_terms(e_canon, sp)
        p_rhs_terms = _decompose_additive_terms(e_prop, sp)
        term_res = _classify_term_map_defect(c_rhs_terms, p_rhs_terms, sp, law, f"`{target_sym}` expression")
        if term_res is not None:
            dtype, summary, diags, fb = term_res
            return LawVerificationResult(
                law_id=law.law_id,
                status="failed",
                algebraically_equivalent=False,
                defect_type=dtype,
                summary=summary,
                diagnostics=[f"Canonical: {target_sym} = {e_canon}", f"Proposed: {target_sym} = {e_prop}"] + diags,
                feedback=fb,
                canonical_equation=law.canonical_equation,
                symbol_mapping=sym_map,
            )

    # 3. Additive term comparison on cleared-numerator residuals (catches Bernoulli AND denominator errors like R1 - R2!)
    c_num_terms = _decompose_additive_terms(num_c, sp)
    p_num_terms = _decompose_additive_terms(num_p, sp)
    res_cls = _classify_term_map_defect(c_num_terms, p_num_terms, sp, law, "governing residual")
    if res_cls is not None:
        dtype, summary, diags, fb = res_cls
        return LawVerificationResult(
            law_id=law.law_id,
            status="failed",
            algebraically_equivalent=False,
            defect_type=dtype,
            summary=summary,
            diagnostics=[f"Canonical residual: {num_c} = 0", f"Proposed residual: {num_p} = 0"] + diags,
            feedback=fb,
            canonical_equation=law.canonical_equation,
            symbol_mapping=sym_map,
        )

    # 4. Missing multiplicative symbol factor (e.g. Q_dot = h_conv * (T1 - T2) missing A_area)
    missing_syms = c_names - p_names
    extra_syms = p_names - c_names
    if missing_syms and e_canon is not None and e_prop is not None and e_prop != 0:
        miss_ratio = _normalize_ratio(e_canon / e_prop, sp)
        if miss_ratio.free_symbols and {s.name for s in miss_ratio.free_symbols}.issubset(missing_syms):
            return LawVerificationResult(
                law_id=law.law_id,
                status="failed",
                algebraically_equivalent=False,
                defect_type="missing_symbol",
                summary=f"Missing required symbol factor(s): {', '.join(sorted(missing_syms))}.",
                diagnostics=[
                    f"Canonical: {target_sym} = {e_canon}",
                    f"Proposed: {target_sym} = {e_prop}",
                    f"Exact missing factor canonical / proposed = {miss_ratio}.",
                ],
                feedback=(
                    f"Include the missing variable(s) {', '.join(sorted(missing_syms))} "
                    f"(missing factor `{miss_ratio}`) to match `{law.canonical_equation}`."
                ),
                canonical_equation=law.canonical_equation,
                symbol_mapping=sym_map,
            )

    # 5. General missing symbol when canonical law variable(s) absent and no extra variables substitute
    if missing_syms and not extra_syms and (e_canon is None or e_prop is None):
        return LawVerificationResult(
            law_id=law.law_id,
            status="failed",
            algebraically_equivalent=False,
            defect_type="missing_symbol",
            summary=f"Missing canonical symbol(s): {', '.join(sorted(missing_syms))}.",
            diagnostics=[
                f"Expected symbols: {sorted(c_names)}",
                f"Proposed symbols: {sorted(p_names)}",
            ],
            feedback=f"Include the missing canonical symbol(s) {sorted(missing_syms)} required by `{law.canonical_equation}`.",
            canonical_equation=law.canonical_equation,
            symbol_mapping=sym_map,
        )

    # 6. Functional form, exponent, inversion, or substituted-variable mismatch
    diags = []
    if e_canon is not None and e_prop is not None:
        diags.append(f"Canonical: {target_sym} = {e_canon}")
        diags.append(f"Proposed: {target_sym} = {e_prop}")
        if e_canon != 0:
            r_expr = _normalize_ratio(e_prop / e_canon, sp)
            diags.append(f"Symbolic ratio proposed / canonical = {r_expr}.")
    else:
        diags.append(f"Canonical residual: {num_c} = 0")
        diags.append(f"Proposed residual: {num_p} = 0")
    if missing_syms:
        diags.append(f"Absent canonical symbol(s): {sorted(missing_syms)}.")
    if extra_syms:
        diags.append(f"Unrecognized/substituted symbol(s): {sorted(extra_syms)}.")

    return LawVerificationResult(
        law_id=law.law_id,
        status="failed",
        algebraically_equivalent=False,
        defect_type="functional_form_or_exponent",
        summary=f"Functional form, exponent, or variable structure does not match `{law.law_id}`.",
        diagnostics=diags,
        feedback=(
            f"Your equation is not algebraically equivalent to `{law.canonical_equation}`. "
            f"Verify exponents, ratios, denominators, and functional forms (e.g. ln, sqrt, powers) from first principles."
        ),
        canonical_equation=law.canonical_equation,
        symbol_mapping=sym_map,
    )


def _attach_law_provenance(res: LawVerificationResult, law: GoverningLaw) -> LawVerificationResult:
    res.law_source = law.source
    res.law_source_id = law.source_id or law.law_id
    res.law_source_url = law.source_url
    res.law_trust_tier = law.trust_tier
    res.law_dimensional_self_check = law.dimensional_self_check
    if law.source != "curated_core":
        prov_note = (
            f"External governing law source: {law.source} ({law.source_id or law.law_id}"
            + (f", {law.source_url}" if law.source_url else "")
            + f", trust_tier={law.trust_tier}, dim_self_check={law.dimensional_self_check})."
        )
        if prov_note not in res.diagnostics:
            res.diagnostics.append(prov_note)
    return res


def _verify_against_single_law_equation(
    equation: str,
    law: GoverningLaw,
    sp: Any,
    user_syms: Set[str],
    symbol_map: Optional[Mapping[str, str]],
    orthogonal_store: Optional[OrthogonalStructureStore],
) -> LawVerificationResult:
    """Verify ``equation`` against one concrete ``GoverningLaw`` instance."""
    resolved_map, map_notes = _resolve_symbol_mapping(user_syms, law, symbol_map, orthogonal_store)

    pos_set = set(law.positive_symbols)
    canon_objs: Dict[str, Any] = {
        name: sp.Symbol(name, real=True, positive=(name in pos_set))
        for name in law.canonical_symbols.keys()
    }
    user_objs: Dict[str, Any] = {}
    for u_sym in user_syms:
        mapped_c = resolved_map.get(u_sym)
        is_pos = (mapped_c in pos_set) if mapped_c is not None else False
        user_objs[u_sym] = sp.Symbol(u_sym, real=True, positive=is_pos)

    c_lhs, c_rhs, c_err = _parse_equation_to_sympy(law.canonical_equation, sp, canon_objs)
    if c_err is not None or c_lhs is None or c_rhs is None:
        return _attach_law_provenance(
            LawVerificationResult(
                law_id=law.law_id,
                status="unverified",
                algebraically_equivalent=False,
                defect_type="parse_error",
                summary=f"Failed to parse canonical law '{law.law_id}': {c_err}",
                diagnostics=[str(c_err)],
                canonical_equation=law.canonical_equation,
                symbol_mapping=resolved_map,
            ),
            law,
        )

    p_lhs_raw, p_rhs_raw, p_err = _parse_equation_to_sympy(equation, sp, user_objs)
    if p_err is not None or p_lhs_raw is None or p_rhs_raw is None:
        return _attach_law_provenance(
            LawVerificationResult(
                law_id=law.law_id,
                status="failed",
                algebraically_equivalent=False,
                defect_type="parse_error",
                summary=f"Failed to parse proposed equation: {p_err}",
                diagnostics=[str(p_err)],
                feedback=f"Fix equation syntax to match a valid algebraic form of `{law.canonical_equation}`.",
                canonical_equation=law.canonical_equation,
                symbol_mapping=resolved_map,
            ),
            law,
        )

    sub_pairs: List[Tuple[Any, Any]] = []
    for u_sym, c_sym in resolved_map.items():
        if u_sym in user_objs and c_sym != u_sym:
            target_obj = canon_objs.get(c_sym) or sp.Symbol(c_sym, real=True, positive=(c_sym in pos_set))
            sub_pairs.append((user_objs[u_sym], target_obj))

    p_lhs = p_lhs_raw.subs(sub_pairs, simultaneous=True) if sub_pairs else p_lhs_raw
    p_rhs = p_rhs_raw.subs(sub_pairs, simultaneous=True) if sub_pairs else p_rhs_raw

    c_diff = c_lhs - c_rhs
    p_diff = p_lhs - p_rhs

    num_c, den_c = sp.fraction(sp.together(c_diff))
    num_p, den_p = sp.fraction(sp.together(p_diff))

    if sp.simplify(den_p) == 0:
        return _attach_law_provenance(
            LawVerificationResult(
                law_id=law.law_id,
                status="failed",
                algebraically_equivalent=False,
                defect_type="parse_error",
                summary="Proposed equation contains an identically zero denominator.",
                diagnostics=[f"Denominator simplified to zero: {den_p}."],
                feedback="Remove the zero denominator and restate the equation.",
                canonical_equation=law.canonical_equation,
                symbol_mapping=resolved_map,
            ),
            law,
        )

    equiv, ratio = _check_residual_equivalence(num_p, num_c, sp)
    if not equiv:
        shared_syms = sorted((c_diff.free_symbols & p_diff.free_symbols), key=str)
        if c_lhs.is_Symbol and c_lhs in shared_syms:
            shared_syms.remove(c_lhs)
            shared_syms.insert(0, c_lhs)
        for s in shared_syms:
            c_sol = _try_solve_unique(c_diff, s, sp)
            p_sol = _try_solve_unique(p_diff, s, sp)
            if c_sol is None or p_sol is None:
                continue
            sol_diff = sp.simplify(sp.expand_log(p_sol - c_sol, force=False))
            if sol_diff == 0:
                equiv = True
                ratio = f"solved({s})"
                break
            if c_lhs.is_Symbol and s == c_lhs:
                break

    if equiv:
        diags = [
            f"Exact algebraic equivalence verified against `{law.canonical_equation}` (ratio/proof: {ratio}).",
        ]
        if law.required_assumptions:
            diags.append(f"Required physical assumptions: {', '.join(law.required_assumptions)}.")
        diags.extend(map_notes)
        return _attach_law_provenance(
            LawVerificationResult(
                law_id=law.law_id,
                status="passed",
                algebraically_equivalent=True,
                defect_type="none",
                summary=f"Equation is algebraically equivalent to `{law.name}` (`{law.canonical_equation}`).",
                diagnostics=diags,
                feedback=f"Exact symbolic governing law `{law.law_id}` verified. No revision needed.",
                canonical_equation=law.canonical_equation,
                symbol_mapping=resolved_map,
            ),
            law,
        )

    res = _classify_defect(c_lhs, c_rhs, p_lhs, p_rhs, c_diff, p_diff, num_c, num_p, law, sp, resolved_map)
    res.diagnostics.extend(map_notes)
    return _attach_law_provenance(res, law)


def _resolve_external_law(
    law_id: str,
    *,
    allow_external_lookup: bool,
    knowledge_hub: Optional[Any],
) -> Tuple[Optional[GoverningLaw], Optional[LawVerificationResult]]:
    """Resolve an un-hardcoded governing law via cached/live external knowledge sources."""
    from .sources import get_default_hub

    hub = knowledge_hub if knowledge_hub is not None else get_default_hub()
    try:
        cand = hub.lookup_law(law_id, allow_online=allow_external_lookup)
    except Exception as exc:
        return None, LawVerificationResult(
            law_id=law_id,
            status="unverified",
            algebraically_equivalent=False,
            defect_type="unknown_law",
            summary=f"External lookup for governing law '{law_id}' failed: {exc}",
            diagnostics=[str(exc)],
            feedback=f"Check network/offline configuration or register '{law_id}' locally with `register_governing_law()`.",
        )

    if cand is None:
        return None, None

    if not cand.supported:
        return None, LawVerificationResult(
            law_id=cand.law_id,
            status="unverified",
            algebraically_equivalent=False,
            defect_type="unsupported_external_law",
            summary=(
                f"External law '{cand.name}' ({cand.qid}) uses non-algebraic notation and cannot be verified "
                f"by the algebraic Stage 5 engine: {cand.unsupported_reason}"
            ),
            diagnostics=[
                f"Raw LaTeX: {cand.raw_latex}",
                f"Source: {cand.source} ({cand.source_url})",
            ],
            feedback="Reformulate into an explicit algebraic relation or verify with a specialized PDE/symbolic tool.",
            law_source=cand.source,
            law_source_id=cand.qid,
            law_source_url=cand.source_url,
            law_trust_tier=cand.trust_tier,
            law_dimensional_self_check=cand.dimensional_self_check,
        )

    if cand.dimensional_self_check == "failed":
        return None, LawVerificationResult(
            law_id=cand.law_id,
            status="unverified",
            algebraically_equivalent=False,
            defect_type="external_source_dimension_error",
            summary=(
                f"Refused to trust external law '{cand.name}' ({cand.qid}) because it failed Orthog-PhysGuard's "
                f"7D rational SI dimensional self-check (e.g. non-SI/CGS convention or source defect)."
            ),
            diagnostics=list(cand.dimensional_self_check_notes) + [
                f"Candidate equation: {cand.canonical_equation}",
                f"Source: {cand.source} ({cand.source_url})",
            ],
            feedback=(
                f"External source entry '{cand.qid}' failed 7D SI dimensional consistency; "
                f"supply a verified SI canonical equation via `register_governing_law()` or a custom knowledge pack."
            ),
            canonical_equation=cand.canonical_equation,
            law_source=cand.source,
            law_source_id=cand.qid,
            law_source_url=cand.source_url,
            law_trust_tier=cand.trust_tier,
            law_dimensional_self_check=cand.dimensional_self_check,
        )

    law = GoverningLaw(
        law_id=cand.law_id,
        name=cand.name,
        domain=cand.domain,
        canonical_equation=cand.canonical_equation,
        canonical_symbols=dict(cand.canonical_symbols),
        required_assumptions=(),
        positive_symbols=cand.positive_symbols,
        source=cand.source,
        source_id=cand.qid,
        source_url=cand.source_url,
        trust_tier=cand.trust_tier,
        symbol_dimensions=dict(cand.symbol_dimensions),
        dimensional_self_check=cand.dimensional_self_check,
        raw_latex=cand.raw_latex,
        revision_id=cand.revision_id,
        alternate_equations=cand.alternate_equations,
    )
    return law, None


def verify_governing_law(
    equation: str,
    law_id: str,
    *,
    symbol_map: Optional[Mapping[str, str]] = None,
    orthogonal_store: Optional[OrthogonalStructureStore] = None,
    allow_external_lookup: bool = False,
    knowledge_hub: Optional[Any] = None,
) -> LawVerificationResult:
    """Verify ``equation`` symbolically against canonical governing law ``law_id``.

    Parameters
    ----------
    equation:
        Proposed algebraic equation (e.g. ``"a = F / m"`` or ``"KE = m * v^2"``).
    law_id:
        Identifier registered in ``GOVERNING_LAWS`` (e.g. ``"newton_second_law"``)
        or an external law query / Wikidata QID (e.g. ``"Coulomb's law"``, ``"Q83152"``)
        when cached locally or ``allow_external_lookup=True``.
    symbol_map:
        Optional mapping ``{user_symbol: canonical_symbol}`` for unfamiliar aliases.
    orthogonal_store:
        Optional ``OrthogonalStructureStore`` providing role bindings for automatic
        injective symbol matching when ``symbol_map`` is omitted or partial.
    allow_external_lookup:
        If ``True``, resolve un-hardcoded laws on demand from external sources of truth
        (Wikidata ``P2534``/``P7235``/``P4020``, TheorIA) with automatic 7D SI self-verification.
    """
    law: Optional[GoverningLaw] = GOVERNING_LAWS.get(law_id)
    if law is None:
        ext_law, early_err = _resolve_external_law(
            law_id,
            allow_external_lookup=allow_external_lookup,
            knowledge_hub=knowledge_hub,
        )
        if early_err is not None:
            return early_err
        law = ext_law

    if law is None:
        return LawVerificationResult(
            law_id=law_id,
            status="unverified",
            algebraically_equivalent=False,
            defect_type="unknown_law",
            summary=f"Unknown governing law '{law_id}'.",
            diagnostics=[
                f"Available curated laws ({len(GOVERNING_LAWS)}): {', '.join(sorted(GOVERNING_LAWS.keys()))}.",
                "Pass allow_external_lookup=True (or run `lookup_governing_law`) to resolve un-hardcoded laws from Wikidata / external knowledge sources.",
            ],
            feedback=(
                f"Supply a registered law_id, pass `allow_external_lookup=True` to look up '{law_id}' "
                f"from Wikidata/external sources, or register it with `register_governing_law()`."
            ),
        )

    try:
        import sympy as sp  # type: ignore[import-not-found]
    except ImportError:
        return _attach_law_provenance(
            LawVerificationResult(
                law_id=law.law_id,
                status="unverified",
                algebraically_equivalent=False,
                defect_type="unknown_law",
                summary="SymPy is not installed; exact symbolic governing-law verification could not run.",
                diagnostics=["Install optional dependency with: pip install 'orthog-physguard[sympy]'."],
                feedback="Install sympy to enable Stage 5 exact symbolic governing-law verification.",
                canonical_equation=law.canonical_equation,
            ),
            law,
        )

    # Tokenize proposed equation upfront to discover user symbols & reject unsupported constructs
    p_tokens, p_tok_err = _tokenize_law_expr(equation)
    if p_tok_err is not None:
        return _attach_law_provenance(
            LawVerificationResult(
                law_id=law.law_id,
                status="failed",
                algebraically_equivalent=False,
                defect_type="parse_error",
                summary=p_tok_err,
                diagnostics=[p_tok_err],
                feedback=f"Express the equation in supported algebraic syntax (canonical: `{law.canonical_equation}`).",
                canonical_equation=law.canonical_equation,
            ),
            law,
        )
    e_is_var = ("e" in law.canonical_symbols) or bool(symbol_map and ("e" in symbol_map or "e" in symbol_map.values()))
    user_syms, unsup_err = _collect_identifiers(p_tokens, allow_e_as_symbol=e_is_var)
    if unsup_err is not None:
        return _attach_law_provenance(
            LawVerificationResult(
                law_id=law.law_id,
                status="failed",
                algebraically_equivalent=False,
                defect_type="parse_error",
                summary=unsup_err,
                diagnostics=[unsup_err],
                feedback=f"Use supported algebraic functions ({', '.join(sorted(SUPPORTED_LAW_FUNCTIONS))}).",
                canonical_equation=law.canonical_equation,
            ),
            law,
        )

    # If the law carries chained alternate equalities (e.g. Snell's law: sin(theta_1)/sin(theta_2) = v_1/v_2 = n_2/n_1),
    # test candidate pairwise equations ordered by symbol overlap with the proposed equation.
    candidate_laws: List[GoverningLaw] = [law]
    if law.alternate_equations:
        mapped_user = {symbol_map.get(s, s) if symbol_map else s for s in user_syms}
        all_eqs = [law.canonical_equation] + list(law.alternate_equations)
        scored_eqs: List[Tuple[int, str, Dict[str, str]]] = []
        for eq_cand in all_eqs:
            toks_c, err_c = _tokenize_law_expr(eq_cand)
            if err_c is not None:
                continue
            syms_c, err_s = _collect_identifiers(toks_c, allow_e_as_symbol=e_is_var)
            if err_s is not None or not syms_c:
                continue
            overlap = len(syms_c & mapped_user)
            sub_map = {s: law.canonical_symbols.get(s, s) for s in sorted(syms_c)}
            scored_eqs.append((overlap, eq_cand, sub_map))
        scored_eqs.sort(key=lambda t: t[0], reverse=True)
        if scored_eqs:
            candidate_laws = [
                GoverningLaw(
                    law_id=law.law_id,
                    name=law.name,
                    domain=law.domain,
                    canonical_equation=eq_cand,
                    canonical_symbols=sub_map,
                    required_assumptions=law.required_assumptions,
                    positive_symbols=tuple(p for p in law.positive_symbols if p in sub_map),
                    source=law.source,
                    source_id=law.source_id,
                    source_url=law.source_url,
                    trust_tier=law.trust_tier,
                    symbol_dimensions={k: v for k, v in law.symbol_dimensions.items() if k in sub_map},
                    dimensional_self_check=law.dimensional_self_check,
                    raw_latex=law.raw_latex,
                    revision_id=law.revision_id,
                    alternate_equations=(),
                )
                for _, eq_cand, sub_map in scored_eqs
            ]

    best_fail: Optional[LawVerificationResult] = None
    for cand_law in candidate_laws:
        res = _verify_against_single_law_equation(
            equation, cand_law, sp, user_syms, symbol_map, orthogonal_store
        )
        if res.status == "passed":
            return res
        if best_fail is None:
            best_fail = res
    assert best_fail is not None
    return best_fail


__all__ = [
    "GOVERNING_LAWS",
    "GoverningLaw",
    "LawVerificationResult",
    "list_governing_laws",
    "register_governing_law",
    "verify_governing_law",
]
