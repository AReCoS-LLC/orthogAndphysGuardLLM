# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Configurable engineering domain packages for Orthog-PhysGuard."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict

from .electrical_circuits import ElectricalCircuitsDomain
from .fluid_systems import FluidSystemsDomain
from .mechanics_structures import MechanicsStructuresDomain
from .thermo_hvac import DomainCheckResult, DomainPackage, ThermoHVACDomain

RULESET_VERSION = "2026.12.v1"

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


_MANIFEST_CACHE_KEY: Any = None
_MANIFEST_CACHE_VAL: Dict[str, Any] = {}


def get_ruleset_manifest() -> Dict[str, Any]:
    """Return a deterministic, versioned manifest of installed domain rules & governing laws.

    Cached by registered domain & law fingerprint so hot-path verification incurs
    zero JSON/SHA-256 overhead while invalidating automatically on dynamic registration.
    """
    global _MANIFEST_CACHE_KEY, _MANIFEST_CACHE_VAL
    from ..law_verifier import GOVERNING_LAWS

    cache_key = (
        RULESET_VERSION,
        tuple((k, tuple(DOMAIN_REGISTRY[k].available_rules)) for k in sorted(DOMAIN_REGISTRY.keys())),
        tuple(sorted(GOVERNING_LAWS.keys())),
    )
    if cache_key == _MANIFEST_CACHE_KEY and _MANIFEST_CACHE_VAL:
        return _MANIFEST_CACHE_VAL

    domains_spec: Dict[str, Any] = {}
    for dname in sorted(DOMAIN_REGISTRY.keys()):
        pkg = DOMAIN_REGISTRY[dname]
        domains_spec[dname] = {
            "description": pkg.description,
            "available_rules": list(pkg.available_rules),
            "default_assumptions": dict(pkg.default_assumptions),
        }
    law_ids = sorted(GOVERNING_LAWS.keys())
    canonical = json.dumps(
        {
            "ruleset_version": RULESET_VERSION,
            "domains": {k: v["available_rules"] for k, v in domains_spec.items()},
            "governing_laws": law_ids,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    _MANIFEST_CACHE_KEY = cache_key
    _MANIFEST_CACHE_VAL = {
        "ruleset_version": RULESET_VERSION,
        "ruleset_sha256": digest,
        "domains_count": len(domains_spec),
        "governing_laws_count": len(law_ids),
        "domains": domains_spec,
        "governing_laws": law_ids,
    }
    return _MANIFEST_CACHE_VAL


__all__ = [
    "DOMAIN_REGISTRY",
    "DomainCheckResult",
    "DomainPackage",
    "ElectricalCircuitsDomain",
    "FluidSystemsDomain",
    "MechanicsStructuresDomain",
    "RULESET_VERSION",
    "ThermoHVACDomain",
    "get_domain_package",
    "get_ruleset_manifest",
    "register_domain_package",
]
