# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Structured Variable, Equipment Context, and Engineering Assumption Registry.

Explicitly tracks variable meanings, units, reference conventions (absolute vs
gauge pressure, absolute vs interval temperature), equipment context,
steady-state vs transient regime, control-volume boundaries, and refrigerant
state points — surfacing missing information instead of silently guessing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

from .expr_engine import VariableSpec


@dataclass(frozen=True)
class StatePointSpec:
    """Thermodynamic fluid state point for optional CoolProp verification."""

    name: str
    refrigerant: str
    P: Optional[float] = None
    P_unit: str = "Pa"
    T: Optional[float] = None
    T_unit: str = "K"
    Q: Optional[float] = None  # vapor quality in [0, 1]
    # Reported values to verify against CoolProp (optional)
    reported_h: Optional[float] = None
    h_unit: str = "J/kg"
    reported_s: Optional[float] = None
    s_unit: str = "J/(kg*K)"
    reported_rho: Optional[float] = None
    rho_unit: str = "kg/m^3"
    reported_cp: Optional[float] = None
    cp_unit: str = "J/(kg*K)"
    reported_T_sat: Optional[float] = None
    T_sat_unit: str = "K"
    reported_T_dew: Optional[float] = None
    T_dew_unit: str = "K"
    reported_T_bubble: Optional[float] = None
    T_bubble_unit: str = "K"


@dataclass
class EquipmentContext:
    """Physical equipment & control-volume context for an engineering check."""

    equipment_type: str = "general"  # heat_exchanger | compressor | evaporator | condenser | cycle | pipe | general
    regime: str = "steady_state"     # steady_state | transient
    control_volume: str = ""
    boundary_conditions: Dict[str, Any] = field(default_factory=dict)
    refrigerant: Optional[str] = None
    p_atm_pa: float = 101325.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "equipment_type": self.equipment_type,
            "regime": self.regime,
            "control_volume": self.control_volume,
            "boundary_conditions": dict(self.boundary_conditions),
            "refrigerant": self.refrigerant,
            "p_atm_pa": self.p_atm_pa,
        }


@dataclass
class EngineeringContext:
    """Unified variable, assumption, and equipment registry for verification."""

    variables: Dict[str, VariableSpec] = field(default_factory=dict)
    assumptions: Dict[str, Any] = field(default_factory=dict)
    equipment: EquipmentContext = field(default_factory=EquipmentContext)
    state_points: Dict[str, StatePointSpec] = field(default_factory=dict)
    rel_tol: float = 1e-3
    abs_tol: float = 1e-9

    def register_variable(
        self,
        symbol: str,
        unit: str,
        *,
        value: Optional[float] = None,
        description: str = "",
        reference_convention: str = "absolute",
        min_si: Optional[float] = None,
        max_si: Optional[float] = None,
        role: str = "",
    ) -> None:
        self.variables[symbol] = VariableSpec(
            unit=unit,
            value=value,
            description=description,
            min_si=min_si,
            max_si=max_si,
            role=role,
            reference_convention=reference_convention,
            p_atm_pa=self.equipment.p_atm_pa,
        )

    def register_state_point(self, sp: StatePointSpec) -> None:
        self.state_points[sp.name] = sp

    def audit_missing_context(self) -> List[str]:
        """Identify explicit missing context items for the current regime/equipment."""
        missing: List[str] = []
        if self.equipment.regime == "transient" and not self.equipment.control_volume:
            missing.append(
                "regime='transient' specified without an explicit control_volume description "
                "(define control_volume and boundary_conditions for transient storage checks)."
            )
        if self.equipment.equipment_type == "compressor" and self.equipment.refrigerant is None:
            missing.append(
                "equipment_type='compressor' has no refrigerant specified (CoolProp isentropic verification skipped)."
            )
        return missing

    def to_dict(self) -> Dict[str, Any]:
        return {
            "variables": {
                k: {
                    "unit": v.unit,
                    "value": v.value,
                    "description": v.description,
                    "reference_convention": v.reference_convention,
                }
                for k, v in self.variables.items()
            },
            "assumptions": dict(self.assumptions),
            "equipment": self.equipment.to_dict(),
            "state_points": list(self.state_points.keys()),
            "tolerances": {"rel_tol": self.rel_tol, "abs_tol": self.abs_tol},
        }
