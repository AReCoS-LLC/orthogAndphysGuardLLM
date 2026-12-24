# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Exact 7D orthogonal SI dimensional analysis and recursive-descent verifier.

Basis order: [M, L, T, Theta, I, N, J] = [kg, m, s, K, A, mol, cd].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple

SI_BASIS_NAMES: Tuple[str, ...] = ("M", "L", "T", "Theta", "I", "N", "J")


@dataclass(frozen=True)
class DimVec:
    """Exact integer exponent vector in the 7D orthogonal SI basis."""

    exp: Tuple[int, int, int, int, int, int, int] = (0, 0, 0, 0, 0, 0, 0)

    def __post_init__(self) -> None:
        if len(self.exp) != 7:
            raise ValueError(f"SI DimVec requires 7 integer exponents, got {len(self.exp)}")

    @classmethod
    def dimensionless(cls) -> "DimVec":
        return cls((0, 0, 0, 0, 0, 0, 0))

    def __add__(self, other: "DimVec") -> "DimVec":
        return DimVec(tuple(a + b for a, b in zip(self.exp, other.exp)))  # type: ignore[arg-type]

    def __sub__(self, other: "DimVec") -> "DimVec":
        return DimVec(tuple(a - b for a, b in zip(self.exp, other.exp)))  # type: ignore[arg-type]

    def pow(self, power: int) -> "DimVec":
        return DimVec(tuple(a * power for a in self.exp))  # type: ignore[arg-type]

    def is_dimensionless(self) -> bool:
        return all(v == 0 for v in self.exp)

    def __str__(self) -> str:
        parts = []
        for name, val in zip(SI_BASIS_NAMES, self.exp):
            if val == 0:
                continue
            parts.append(name if val == 1 else f"{name}^{val}")
        return "[" + (" ".join(parts) if parts else "1") + "]"


@dataclass(frozen=True)
class VerificationResult:
    valid: bool
    dims: DimVec
    is_zero_literal: bool = False
    error: str = ""


def _dv(*vals: int) -> DimVec:
    return DimVec(vals)  # type: ignore[arg-type]


DEFAULT_CATALOG: Dict[str, DimVec] = {
    # Dimensionless
    "pi": _dv(0, 0, 0, 0, 0, 0, 0),
    "Re": _dv(0, 0, 0, 0, 0, 0, 0),
    "Ma": _dv(0, 0, 0, 0, 0, 0, 0),
    "Pr": _dv(0, 0, 0, 0, 0, 0, 0),
    "Nu": _dv(0, 0, 0, 0, 0, 0, 0),
    "Gr": _dv(0, 0, 0, 0, 0, 0, 0),
    "Ra": _dv(0, 0, 0, 0, 0, 0, 0),
    "f_fric": _dv(0, 0, 0, 0, 0, 0, 0),
    "eta": _dv(0, 0, 0, 0, 0, 0, 0),
    "eps": _dv(0, 0, 0, 0, 0, 0, 0),
    "gamma": _dv(0, 0, 0, 0, 0, 0, 0),
    "Cd": _dv(0, 0, 0, 0, 0, 0, 0),
    "Cl": _dv(0, 0, 0, 0, 0, 0, 0),
    "COP": _dv(0, 0, 0, 0, 0, 0, 0),
    "eff": _dv(0, 0, 0, 0, 0, 0, 0),
    "strain": _dv(0, 0, 0, 0, 0, 0, 0),
    "rad": _dv(0, 0, 0, 0, 0, 0, 0),
    "sr": _dv(0, 0, 0, 0, 0, 0, 0),
    "angle": _dv(0, 0, 0, 0, 0, 0, 0),
    "ratio": _dv(0, 0, 0, 0, 0, 0, 0),
    "dimless": _dv(0, 0, 0, 0, 0, 0, 0),
    # Mechanics
    "m": _dv(1, 0, 0, 0, 0, 0, 0),
    "m0": _dv(1, 0, 0, 0, 0, 0, 0),
    "m1": _dv(1, 0, 0, 0, 0, 0, 0),
    "m2": _dv(1, 0, 0, 0, 0, 0, 0),
    "dm": _dv(1, 0, 0, 0, 0, 0, 0),
    "M": _dv(1, 0, 0, 0, 0, 0, 0),
    "mass": _dv(1, 0, 0, 0, 0, 0, 0),
    "kg": _dv(1, 0, 0, 0, 0, 0, 0),
    "L": _dv(0, 1, 0, 0, 0, 0, 0),
    "l": _dv(0, 1, 0, 0, 0, 0, 0),
    "x": _dv(0, 1, 0, 0, 0, 0, 0),
    "x0": _dv(0, 1, 0, 0, 0, 0, 0),
    "x1": _dv(0, 1, 0, 0, 0, 0, 0),
    "x2": _dv(0, 1, 0, 0, 0, 0, 0),
    "dx": _dv(0, 1, 0, 0, 0, 0, 0),
    "y": _dv(0, 1, 0, 0, 0, 0, 0),
    "z": _dv(0, 1, 0, 0, 0, 0, 0),
    "z1": _dv(0, 1, 0, 0, 0, 0, 0),
    "z2": _dv(0, 1, 0, 0, 0, 0, 0),
    "h": _dv(0, 1, 0, 0, 0, 0, 0),
    "h1": _dv(0, 1, 0, 0, 0, 0, 0),
    "h2": _dv(0, 1, 0, 0, 0, 0, 0),
    "r": _dv(0, 1, 0, 0, 0, 0, 0),
    "d": _dv(0, 1, 0, 0, 0, 0, 0),
    "D": _dv(0, 1, 0, 0, 0, 0, 0),
    "s": _dv(0, 1, 0, 0, 0, 0, 0),
    "length": _dv(0, 1, 0, 0, 0, 0, 0),
    "height": _dv(0, 1, 0, 0, 0, 0, 0),
    "depth": _dv(0, 1, 0, 0, 0, 0, 0),
    "width": _dv(0, 1, 0, 0, 0, 0, 0),
    "meter": _dv(0, 1, 0, 0, 0, 0, 0),
    "lambda": _dv(0, 1, 0, 0, 0, 0, 0),
    "wavelength": _dv(0, 1, 0, 0, 0, 0, 0),
    "A_area": _dv(0, 2, 0, 0, 0, 0, 0),
    "A1": _dv(0, 2, 0, 0, 0, 0, 0),
    "A2": _dv(0, 2, 0, 0, 0, 0, 0),
    "area": _dv(0, 2, 0, 0, 0, 0, 0),
    "V_vol": _dv(0, 3, 0, 0, 0, 0, 0),
    "vol": _dv(0, 3, 0, 0, 0, 0, 0),
    "volume": _dv(0, 3, 0, 0, 0, 0, 0),
    "t": _dv(0, 0, 1, 0, 0, 0, 0),
    "t0": _dv(0, 0, 1, 0, 0, 0, 0),
    "t1": _dv(0, 0, 1, 0, 0, 0, 0),
    "t2": _dv(0, 0, 1, 0, 0, 0, 0),
    "dt": _dv(0, 0, 1, 0, 0, 0, 0),
    "tau": _dv(0, 0, 1, 0, 0, 0, 0),
    "time": _dv(0, 0, 1, 0, 0, 0, 0),
    "period": _dv(0, 0, 1, 0, 0, 0, 0),
    "sec": _dv(0, 0, 1, 0, 0, 0, 0),
    "v": _dv(0, 1, -1, 0, 0, 0, 0),
    "v0": _dv(0, 1, -1, 0, 0, 0, 0),
    "v1": _dv(0, 1, -1, 0, 0, 0, 0),
    "v2": _dv(0, 1, -1, 0, 0, 0, 0),
    "u": _dv(0, 1, -1, 0, 0, 0, 0),
    "c": _dv(0, 1, -1, 0, 0, 0, 0),
    "velocity": _dv(0, 1, -1, 0, 0, 0, 0),
    "speed": _dv(0, 1, -1, 0, 0, 0, 0),
    "a": _dv(0, 1, -2, 0, 0, 0, 0),
    "g": _dv(0, 1, -2, 0, 0, 0, 0),
    "accel": _dv(0, 1, -2, 0, 0, 0, 0),
    "acceleration": _dv(0, 1, -2, 0, 0, 0, 0),
    "F": _dv(1, 1, -2, 0, 0, 0, 0),
    "F1": _dv(1, 1, -2, 0, 0, 0, 0),
    "F2": _dv(1, 1, -2, 0, 0, 0, 0),
    "F_net": _dv(1, 1, -2, 0, 0, 0, 0),
    "force": _dv(1, 1, -2, 0, 0, 0, 0),
    "N": _dv(1, 1, -2, 0, 0, 0, 0),
    "newton": _dv(1, 1, -2, 0, 0, 0, 0),
    "p_mom": _dv(1, 1, -1, 0, 0, 0, 0),
    "momentum": _dv(1, 1, -1, 0, 0, 0, 0),
    "impulse": _dv(1, 1, -1, 0, 0, 0, 0),
    "E": _dv(1, 2, -2, 0, 0, 0, 0),
    "KE": _dv(1, 2, -2, 0, 0, 0, 0),
    "PE": _dv(1, 2, -2, 0, 0, 0, 0),
    "U": _dv(1, 2, -2, 0, 0, 0, 0),
    "W_work": _dv(1, 2, -2, 0, 0, 0, 0),
    "work": _dv(1, 2, -2, 0, 0, 0, 0),
    "energy": _dv(1, 2, -2, 0, 0, 0, 0),
    "torque": _dv(1, 2, -2, 0, 0, 0, 0),
    "J": _dv(1, 2, -2, 0, 0, 0, 0),
    "joule": _dv(1, 2, -2, 0, 0, 0, 0),
    "power": _dv(1, 2, -3, 0, 0, 0, 0),
    "P_mech": _dv(1, 2, -3, 0, 0, 0, 0),
    "P_elec": _dv(1, 2, -3, 0, 0, 0, 0),
    "P_th": _dv(1, 2, -3, 0, 0, 0, 0),
    "W_comp": _dv(1, 2, -3, 0, 0, 0, 0),
    "W": _dv(1, 2, -3, 0, 0, 0, 0),
    "watt": _dv(1, 2, -3, 0, 0, 0, 0),
    "k_spring": _dv(1, 0, -2, 0, 0, 0, 0),
    "stiffness": _dv(1, 0, -2, 0, 0, 0, 0),
    "omega": _dv(0, 0, -1, 0, 0, 0, 0),
    "f_freq": _dv(0, 0, -1, 0, 0, 0, 0),
    "freq": _dv(0, 0, -1, 0, 0, 0, 0),
    "Hz": _dv(0, 0, -1, 0, 0, 0, 0),
    "alpha_ang": _dv(0, 0, -2, 0, 0, 0, 0),
    "I_inertia": _dv(1, 2, 0, 0, 0, 0, 0),
    "L_ang": _dv(1, 2, -1, 0, 0, 0, 0),
    "h_planck": _dv(1, 2, -1, 0, 0, 0, 0),
    "action": _dv(1, 2, -1, 0, 0, 0, 0),
    "G_grav": _dv(-1, 3, -2, 0, 0, 0, 0),
    "wavenumber": _dv(0, -1, 0, 0, 0, 0, 0),
    # Fluids
    "P": _dv(1, -1, -2, 0, 0, 0, 0),
    "p": _dv(1, -1, -2, 0, 0, 0, 0),
    "P1": _dv(1, -1, -2, 0, 0, 0, 0),
    "P2": _dv(1, -1, -2, 0, 0, 0, 0),
    "p1": _dv(1, -1, -2, 0, 0, 0, 0),
    "p2": _dv(1, -1, -2, 0, 0, 0, 0),
    "P_s": _dv(1, -1, -2, 0, 0, 0, 0),
    "P_t": _dv(1, -1, -2, 0, 0, 0, 0),
    "dP": _dv(1, -1, -2, 0, 0, 0, 0),
    "pressure": _dv(1, -1, -2, 0, 0, 0, 0),
    "Pa": _dv(1, -1, -2, 0, 0, 0, 0),
    "pascal": _dv(1, -1, -2, 0, 0, 0, 0),
    "stress": _dv(1, -1, -2, 0, 0, 0, 0),
    "tau_shear": _dv(1, -1, -2, 0, 0, 0, 0),
    "rho": _dv(1, -3, 0, 0, 0, 0, 0),
    "density": _dv(1, -3, 0, 0, 0, 0, 0),
    "v_spec": _dv(-1, 3, 0, 0, 0, 0, 0),
    "mu": _dv(1, -1, -1, 0, 0, 0, 0),
    "dyn_visc": _dv(1, -1, -1, 0, 0, 0, 0),
    "viscosity": _dv(1, -1, -1, 0, 0, 0, 0),
    "nu": _dv(0, 2, -1, 0, 0, 0, 0),
    "kin_visc": _dv(0, 2, -1, 0, 0, 0, 0),
    "mdot": _dv(1, 0, -1, 0, 0, 0, 0),
    "m_dot": _dv(1, 0, -1, 0, 0, 0, 0),
    "mass_flow": _dv(1, 0, -1, 0, 0, 0, 0),
    "Q_vol": _dv(0, 3, -1, 0, 0, 0, 0),
    "V_dot": _dv(0, 3, -1, 0, 0, 0, 0),
    "vol_flow": _dv(0, 3, -1, 0, 0, 0, 0),
    "sigma_surf": _dv(1, 0, -2, 0, 0, 0, 0),
    "specific_wt": _dv(1, -2, -2, 0, 0, 0, 0),
    # Thermodynamics
    "T": _dv(0, 0, 0, 1, 0, 0, 0),
    "T1": _dv(0, 0, 0, 1, 0, 0, 0),
    "T2": _dv(0, 0, 0, 1, 0, 0, 0),
    "T_h": _dv(0, 0, 0, 1, 0, 0, 0),
    "T_c": _dv(0, 0, 0, 1, 0, 0, 0),
    "T_s": _dv(0, 0, 0, 1, 0, 0, 0),
    "T_inf": _dv(0, 0, 0, 1, 0, 0, 0),
    "T_amb": _dv(0, 0, 0, 1, 0, 0, 0),
    "dT": _dv(0, 0, 0, 1, 0, 0, 0),
    "LMTD": _dv(0, 0, 0, 1, 0, 0, 0),
    "temp": _dv(0, 0, 0, 1, 0, 0, 0),
    "temperature": _dv(0, 0, 0, 1, 0, 0, 0),
    "K": _dv(0, 0, 0, 1, 0, 0, 0),
    "kelvin": _dv(0, 0, 0, 1, 0, 0, 0),
    "Q": _dv(1, 2, -2, 0, 0, 0, 0),
    "Q_in": _dv(1, 2, -2, 0, 0, 0, 0),
    "Q_out": _dv(1, 2, -2, 0, 0, 0, 0),
    "heat": _dv(1, 2, -2, 0, 0, 0, 0),
    "Q_dot": _dv(1, 2, -3, 0, 0, 0, 0),
    "Qdot": _dv(1, 2, -3, 0, 0, 0, 0),
    "Q_evap": _dv(1, 2, -3, 0, 0, 0, 0),
    "Q_cond": _dv(1, 2, -3, 0, 0, 0, 0),
    "heat_rate": _dv(1, 2, -3, 0, 0, 0, 0),
    "q_flux": _dv(1, 0, -3, 0, 0, 0, 0),
    "heat_flux": _dv(1, 0, -3, 0, 0, 0, 0),
    "H": _dv(1, 2, -2, 0, 0, 0, 0),
    "enthalpy": _dv(1, 2, -2, 0, 0, 0, 0),
    "h_spec": _dv(0, 2, -2, 0, 0, 0, 0),
    "S": _dv(1, 2, -2, -1, 0, 0, 0),
    "entropy": _dv(1, 2, -2, -1, 0, 0, 0),
    "s_spec": _dv(0, 2, -2, -1, 0, 0, 0),
    "cp": _dv(0, 2, -2, -1, 0, 0, 0),
    "cv": _dv(0, 2, -2, -1, 0, 0, 0),
    "c_p": _dv(0, 2, -2, -1, 0, 0, 0),
    "c_v": _dv(0, 2, -2, -1, 0, 0, 0),
    "C_th": _dv(1, 2, -2, -1, 0, 0, 0),
    "k_th": _dv(1, 1, -3, -1, 0, 0, 0),
    "k_cond": _dv(1, 1, -3, -1, 0, 0, 0),
    "thermal_cond": _dv(1, 1, -3, -1, 0, 0, 0),
    "h_conv": _dv(1, 0, -3, -1, 0, 0, 0),
    "htc": _dv(1, 0, -3, -1, 0, 0, 0),
    "UA": _dv(1, 2, -3, -1, 0, 0, 0),
    "R_th": _dv(-1, -2, 3, 1, 0, 0, 0),
    "R_gas": _dv(1, 2, -2, -1, 0, -1, 0),
    "R_spec": _dv(0, 2, -2, -1, 0, 0, 0),
    "k_B": _dv(1, 2, -2, -1, 0, 0, 0),
    "sigma_SB": _dv(1, 0, -3, -4, 0, 0, 0),
    "alpha_th": _dv(0, 2, -1, 0, 0, 0, 0),
    # Electromagnetism
    "I": _dv(0, 0, 0, 0, 1, 0, 0),
    "I1": _dv(0, 0, 0, 0, 1, 0, 0),
    "I2": _dv(0, 0, 0, 0, 1, 0, 0),
    "I3": _dv(0, 0, 0, 0, 1, 0, 0),
    "current": _dv(0, 0, 0, 0, 1, 0, 0),
    "A": _dv(0, 0, 0, 0, 1, 0, 0),
    "amp": _dv(0, 0, 0, 0, 1, 0, 0),
    "q": _dv(0, 0, 1, 0, 1, 0, 0),
    "q1": _dv(0, 0, 1, 0, 1, 0, 0),
    "q2": _dv(0, 0, 1, 0, 1, 0, 0),
    "charge": _dv(0, 0, 1, 0, 1, 0, 0),
    "coulomb": _dv(0, 0, 1, 0, 1, 0, 0),
    "V": _dv(1, 2, -3, 0, -1, 0, 0),
    "V1": _dv(1, 2, -3, 0, -1, 0, 0),
    "V2": _dv(1, 2, -3, 0, -1, 0, 0),
    "V_s": _dv(1, 2, -3, 0, -1, 0, 0),
    "voltage": _dv(1, 2, -3, 0, -1, 0, 0),
    "emf": _dv(1, 2, -3, 0, -1, 0, 0),
    "volt": _dv(1, 2, -3, 0, -1, 0, 0),
    "R_e": _dv(1, 2, -3, 0, -2, 0, 0),
    "R_ohm": _dv(1, 2, -3, 0, -2, 0, 0),
    "R1": _dv(1, 2, -3, 0, -2, 0, 0),
    "R2": _dv(1, 2, -3, 0, -2, 0, 0),
    "R_load": _dv(1, 2, -3, 0, -2, 0, 0),
    "resistance": _dv(1, 2, -3, 0, -2, 0, 0),
    "ohm": _dv(1, 2, -3, 0, -2, 0, 0),
    "G_cond": _dv(-1, -2, 3, 0, 2, 0, 0),
    "siemens": _dv(-1, -2, 3, 0, 2, 0, 0),
    "C_cap": _dv(-1, -2, 4, 0, 2, 0, 0),
    "capacitance": _dv(-1, -2, 4, 0, 2, 0, 0),
    "farad": _dv(-1, -2, 4, 0, 2, 0, 0),
    "L_ind": _dv(1, 2, -2, 0, -2, 0, 0),
    "inductance": _dv(1, 2, -2, 0, -2, 0, 0),
    "henry": _dv(1, 2, -2, 0, -2, 0, 0),
    "E_field": _dv(1, 1, -3, 0, -1, 0, 0),
    "B": _dv(1, 0, -2, 0, -1, 0, 0),
    "B_field": _dv(1, 0, -2, 0, -1, 0, 0),
    "tesla": _dv(1, 0, -2, 0, -1, 0, 0),
    "Phi_B": _dv(1, 2, -2, 0, -1, 0, 0),
    "weber": _dv(1, 2, -2, 0, -1, 0, 0),
    "H_field": _dv(0, -1, 0, 0, 1, 0, 0),
    "D_field": _dv(0, -2, 1, 0, 1, 0, 0),
    "J_curr": _dv(0, -2, 0, 0, 1, 0, 0),
    "eps_0": _dv(-1, -3, 4, 0, 2, 0, 0),
    "mu_0": _dv(1, 1, -2, 0, -2, 0, 0),
    "k_e": _dv(1, 3, -4, 0, -2, 0, 0),
    "rho_elec": _dv(1, 3, -3, 0, -2, 0, 0),
    # Chemistry & Radiation
    "n": _dv(0, 0, 0, 0, 0, 1, 0),
    "n_mol": _dv(0, 0, 0, 0, 0, 1, 0),
    "mol": _dv(0, 0, 0, 0, 0, 1, 0),
    "amount": _dv(0, 0, 0, 0, 0, 1, 0),
    "M_molar": _dv(1, 0, 0, 0, 0, -1, 0),
    "molar_mass": _dv(1, 0, 0, 0, 0, -1, 0),
    "conc": _dv(0, -3, 0, 0, 0, 1, 0),
    "molarity": _dv(0, -3, 0, 0, 0, 1, 0),
    "mu_chem": _dv(1, 2, -2, 0, 0, -1, 0),
    "molar_energy": _dv(1, 2, -2, 0, 0, -1, 0),
    "molar_entropy": _dv(1, 2, -2, -1, 0, -1, 0),
    "N_A": _dv(0, 0, 0, 0, 0, -1, 0),
    "I_v": _dv(0, 0, 0, 0, 0, 0, 1),
    "cd": _dv(0, 0, 0, 0, 0, 0, 1),
    "candela": _dv(0, 0, 0, 0, 0, 0, 1),
    "Phi_v": _dv(0, 0, 0, 0, 0, 0, 1),
    "lumen": _dv(0, 0, 0, 0, 0, 0, 1),
    "E_v": _dv(0, -2, 0, 0, 0, 0, 1),
    "lux": _dv(0, -2, 0, 0, 0, 0, 1),
    "irradiance": _dv(1, 0, -3, 0, 0, 0, 0),
    "I_rad": _dv(1, 0, -3, 0, 0, 0, 0),
    "gray": _dv(0, 2, -2, 0, 0, 0, 0),
    "sievert": _dv(0, 2, -2, 0, 0, 0, 0),
    "becquerel": _dv(0, 0, -1, 0, 0, 0, 0),
    "E_photon": _dv(1, 2, -2, 0, 0, 0, 0),
}


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    pos: int
    val: float = 0.0


@dataclass(frozen=True)
class _ExprVal:
    dims: DimVec
    is_zero_literal: bool = False
    is_numeric_const: bool = False
    numeric_val: float = 0.0


def _tokenize(expr: str) -> List[_Token]:
    tokens: List[_Token] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        start = i
        if ch in "+-*/^=()":
            tokens.append(_Token(ch, ch, start))
            i += 1
        elif ch.isdigit() or ch == ".":
            has_dot = False
            has_exp = False
            while i < n:
                c = expr[i]
                if c.isdigit():
                    i += 1
                elif c == "." and not has_dot and not has_exp:
                    has_dot = True
                    i += 1
                elif c in "eE" and not has_exp:
                    has_exp = True
                    i += 1
                    if i < n and expr[i] in "+-":
                        i += 1
                else:
                    break
            raw = expr[start:i]
            try:
                num = float(raw)
            except ValueError as exc:
                raise ValueError(f"Invalid numeric literal '{raw}' at pos {start}") from exc
            tokens.append(_Token("NUM", raw, start, num))
        elif ch.isalpha() or ch == "_":
            while i < n and (expr[i].isalnum() or expr[i] == "_"):
                i += 1
            tokens.append(_Token("IDENT", expr[start:i], start))
        else:
            raise ValueError(f"Unexpected character '{ch}' at pos {start}")
    tokens.append(_Token("END", "", n))
    return tokens


class _Parser:
    def __init__(
        self,
        tokens: List[_Token],
        catalog: Mapping[str, DimVec],
        overrides: Optional[Mapping[str, DimVec]],
    ) -> None:
        self._tokens = tokens
        self._pos = 0
        self._catalog = catalog
        self._overrides = overrides

    def _peek(self) -> _Token:
        return self._tokens[self._pos]

    def _consume(self) -> _Token:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def parse_equation(self) -> VerificationResult:
        if self._peek().kind == "END":
            return VerificationResult(False, DimVec.dimensionless(), False, "Empty expression")
        lhs = self._parse_add()
        resolved_nonzero = not lhs.is_zero_literal
        canonical = lhs.dims

        while self._peek().kind == "=":
            self._consume()
            rhs = self._parse_add()
            if not lhs.is_zero_literal and not rhs.is_zero_literal and lhs.dims != rhs.dims:
                return VerificationResult(
                    False,
                    lhs.dims,
                    False,
                    f"Equation dimensional mismatch: LHS {lhs.dims} != RHS {rhs.dims}",
                )
            if resolved_nonzero and not rhs.is_zero_literal and canonical != rhs.dims:
                return VerificationResult(
                    False,
                    canonical,
                    False,
                    f"Equation dimensional mismatch: LHS {canonical} != RHS {rhs.dims}",
                )
            if not resolved_nonzero and not rhs.is_zero_literal:
                canonical = rhs.dims
                resolved_nonzero = True
            lhs = rhs

        if self._peek().kind != "END":
            tok = self._peek()
            return VerificationResult(
                False,
                canonical,
                False,
                f"Unexpected trailing token '{tok.text}' at pos {tok.pos}",
            )
        return VerificationResult(True, canonical, not resolved_nonzero, "")

    def _parse_add(self) -> _ExprVal:
        acc = self._parse_mul()
        while self._peek().kind in ("+", "-"):
            op = self._consume().kind
            rhs = self._parse_mul()
            if acc.is_zero_literal and rhs.is_zero_literal:
                acc = _ExprVal(
                    DimVec.dimensionless(),
                    True,
                    acc.is_numeric_const and rhs.is_numeric_const,
                    0.0,
                )
            elif acc.is_zero_literal:
                both_const = acc.is_numeric_const and rhs.is_numeric_const
                val = rhs.numeric_val if op == "+" else -rhs.numeric_val
                acc = _ExprVal(rhs.dims, False, both_const, val if both_const else 0.0)
            elif rhs.is_zero_literal:
                acc = _ExprVal(
                    acc.dims,
                    False,
                    acc.is_numeric_const and rhs.is_numeric_const,
                    acc.numeric_val,
                )
            else:
                if acc.dims != rhs.dims:
                    raise ValueError(
                        f"Incompatible dimensions for '{op}': {acc.dims} vs {rhs.dims}"
                    )
                both_const = acc.is_numeric_const and rhs.is_numeric_const
                val = (acc.numeric_val + rhs.numeric_val) if op == "+" else (acc.numeric_val - rhs.numeric_val)
                acc = _ExprVal(acc.dims, False, both_const, val if both_const else 0.0)
        return acc

    def _parse_mul(self) -> _ExprVal:
        acc = self._parse_unary()
        while self._peek().kind in ("*", "/"):
            op = self._consume().kind
            rhs = self._parse_unary()
            if op == "*":
                is_zero = acc.is_zero_literal or rhs.is_zero_literal
                is_const = acc.is_numeric_const and rhs.is_numeric_const
                dims = DimVec.dimensionless() if is_zero else (acc.dims + rhs.dims)
                acc = _ExprVal(dims, is_zero, is_const, (acc.numeric_val * rhs.numeric_val) if is_const else 0.0)
            else:
                if rhs.is_zero_literal or (rhs.is_numeric_const and rhs.numeric_val == 0.0):
                    raise ValueError("Division by literal zero")
                is_zero = acc.is_zero_literal
                is_const = acc.is_numeric_const and rhs.is_numeric_const
                dims = DimVec.dimensionless() if is_zero else (acc.dims - rhs.dims)
                acc = _ExprVal(dims, is_zero, is_const, (acc.numeric_val / rhs.numeric_val) if is_const else 0.0)
        return acc

    def _parse_unary(self) -> _ExprVal:
        if self._peek().kind == "+":
            self._consume()
            return self._parse_unary()
        if self._peek().kind == "-":
            self._consume()
            val = self._parse_unary()
            return _ExprVal(
                val.dims,
                val.is_zero_literal,
                val.is_numeric_const,
                -val.numeric_val if val.is_numeric_const else 0.0,
            )
        return self._parse_power()

    def _parse_power(self) -> _ExprVal:
        base = self._parse_primary()
        if self._peek().kind == "^":
            self._consume()
            exp_val = self._parse_unary()
            if not exp_val.is_numeric_const or not exp_val.dims.is_dimensionless():
                raise ValueError("Exponent must be a dimensionless integer constant")
            rounded = round(exp_val.numeric_val)
            if abs(exp_val.numeric_val - rounded) > 1e-12 or rounded < -1000 or rounded > 1000:
                raise ValueError(
                    f"Exponent must be an exact integer in [-1000, 1000], got {exp_val.numeric_val}"
                )
            p = int(rounded)
            if base.is_zero_literal:
                if p < 0:
                    raise ValueError("Zero raised to a negative integer power")
                if p == 0:
                    return _ExprVal(DimVec.dimensionless(), False, True, 1.0)
                return _ExprVal(DimVec.dimensionless(), True, True, 0.0)
            num = (base.numeric_val ** p) if base.is_numeric_const else 0.0
            return _ExprVal(base.dims.pow(p), False, base.is_numeric_const, num)
        return base

    def _parse_primary(self) -> _ExprVal:
        tok = self._peek()
        if tok.kind == "NUM":
            self._consume()
            return _ExprVal(DimVec.dimensionless(), tok.val == 0.0, True, tok.val)
        if tok.kind == "IDENT":
            self._consume()
            if self._overrides is not None and tok.text in self._overrides:
                return _ExprVal(self._overrides[tok.text])
            if tok.text not in self._catalog:
                raise ValueError(f"Unknown physical symbol '{tok.text}'")
            return _ExprVal(self._catalog[tok.text])
        if tok.kind == "(":
            self._consume()
            inner = self._parse_add()
            if self._peek().kind != ")":
                raise ValueError(f"Missing closing ')' at pos {self._peek().pos}")
            self._consume()
            return inner
        raise ValueError(f"Unexpected token '{tok.text}' at pos {tok.pos}")


def verify_equation(
    expr: str,
    overrides: Optional[Mapping[str, DimVec]] = None,
    *,
    use_native: bool = True,
) -> VerificationResult:
    """Verify a multi-step parenthesized physics equation in the 7D SI basis.

    Uses the compiled C++17 native library automatically when available and
    ``overrides`` is ``None``; otherwise runs the exact pure-Python verifier.
    """
    if use_native and overrides is None:
        from .native_bridge import get_native_library

        native = get_native_library()
        if native is not None:
            valid, dims, error = native.si_verify(expr)
            return VerificationResult(valid=valid, dims=DimVec(dims), is_zero_literal=False, error=error)
    try:
        tokens = _tokenize(expr)
        return _Parser(tokens, DEFAULT_CATALOG, overrides).parse_equation()
    except ValueError as exc:
        return VerificationResult(False, DimVec.dimensionless(), False, str(exc))
