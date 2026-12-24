# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Configurable engineering domain packages for Orthog-PhysGuard."""

from __future__ import annotations

from typing import Dict

from .thermo_hvac import DomainCheckResult, DomainPackage, ThermoHVACDomain

DOMAIN_REGISTRY: Dict[str, DomainPackage] = {
    "thermo_hvac": ThermoHVACDomain(),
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
    "ThermoHVACDomain",
    "get_domain_package",
    "register_domain_package",
]
