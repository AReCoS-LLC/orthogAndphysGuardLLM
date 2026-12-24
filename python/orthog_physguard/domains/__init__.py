# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Configurable engineering domain packages for Orthog-PhysGuard."""

from __future__ import annotations

from typing import Dict

from .electrical_circuits import ElectricalCircuitsDomain
from .fluid_systems import FluidSystemsDomain
from .mechanics_structures import MechanicsStructuresDomain
from .thermo_hvac import DomainCheckResult, DomainPackage, ThermoHVACDomain

DOMAIN_REGISTRY: Dict[str, DomainPackage] = {
    "thermo_hvac": ThermoHVACDomain(),
    "mechanics_structures": MechanicsStructuresDomain(),
    "electrical_circuits": ElectricalCircuitsDomain(),
    "fluid_systems": FluidSystemsDomain(),
}


def get_domain_package(name: str) -> DomainPackage:
    key = name.strip().lower()
    if key not in DOMAIN_REGISTRY:
        available = ", ".join(sorted(DOMAIN_REGISTRY.keys()))
        raise ValueError(f"Unknown domain package '{name}'. Available packages: {available}")
    return DOMAIN_REGISTRY[key]


def register_domain_package(package: DomainPackage) -> None:
    DOMAIN_REGISTRY[package.name.strip().lower()] = package


__all__ = [
    "DOMAIN_REGISTRY",
    "DomainCheckResult",
    "DomainPackage",
    "ElectricalCircuitsDomain",
    "FluidSystemsDomain",
    "MechanicsStructuresDomain",
    "ThermoHVACDomain",
    "get_domain_package",
    "register_domain_package",
]
