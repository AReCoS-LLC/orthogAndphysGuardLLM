# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Orthog-PhysGuard: First-principles engineering verification & orthogonal subspace guardrails."""

from .bpe_trie import (
    BPEPrefixTrie,
    HARD_MASK_VALUE,
    InvalidPrefixError,
    TrieMaskStepResult,
)
from .clifford import (
    Multivector,
    back_product,
    blade_grade,
    blade_product,
    collapse_recursive,
    collapse_sequence,
    collapse_two_level,
    recover_between,
    recover_grade1,
    recover_two_stage,
    reversion_sign,
)
from .domains import (
    DOMAIN_REGISTRY,
    DomainCheckResult,
    DomainPackage,
    ElectricalCircuitsDomain,
    FluidSystemsDomain,
    MechanicsStructuresDomain,
    ThermoHVACDomain,
    get_domain_package,
    register_domain_package,
)
from .role_binding import (
    BoundRoleEntry,
    OrthogonalStructureStore,
    RoleRecoveryResult,
)
from .expr_engine import (
    ExpressionAnalysis,
    SUPPORTED_FUNCTIONS,
    VariableSpec,
    analyze_expression,
    are_algebraically_equivalent,
)
from .loop import (
    AttemptRecord,
    EngineeringVerificationLoop,
    LoopResult,
    extract_equation,
    make_openai_compatible_adapter,
)
from .native_bridge import NativeLibrary, get_native_library, is_native_available
from .properties import (
    CoolPropCheckResult,
    HAS_COOLPROP,
    verify_compressor_coolprop,
    verify_state_points_coolprop,
)
from .registry import (
    EngineeringContext,
    EquipmentContext,
    StatePointSpec,
)
from .si_verifier import (
    DEFAULT_CATALOG,
    DimVec,
    SI_BASIS_NAMES,
    VerificationResult,
    verify_equation,
)
from .units import (
    ATOMIC_UNITS,
    RationalDimVec,
    UnitSpec,
    convert_value,
    format_dim_human,
    parse_unit,
)
from .verifier import (
    StageCheckResult,
    VerificationReport,
    verify_engineering_answer,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "ATOMIC_UNITS",
    "AttemptRecord",
    "BPEPrefixTrie",
    "BoundRoleEntry",
    "CoolPropCheckResult",
    "DEFAULT_CATALOG",
    "DOMAIN_REGISTRY",
    "DimVec",
    "DomainCheckResult",
    "DomainPackage",
    "ElectricalCircuitsDomain",
    "EngineeringContext",
    "EngineeringVerificationLoop",
    "EquipmentContext",
    "ExpressionAnalysis",
    "FluidSystemsDomain",
    "HARD_MASK_VALUE",
    "HAS_COOLPROP",
    "InvalidPrefixError",
    "LoopResult",
    "MechanicsStructuresDomain",
    "Multivector",
    "NativeLibrary",
    "OrthogonalStructureStore",
    "RationalDimVec",
    "RoleRecoveryResult",
    "SI_BASIS_NAMES",
    "SUPPORTED_FUNCTIONS",
    "StageCheckResult",
    "StatePointSpec",
    "ThermoHVACDomain",
    "TrieMaskStepResult",
    "UnitSpec",
    "VariableSpec",
    "VerificationReport",
    "VerificationResult",
    "analyze_expression",
    "are_algebraically_equivalent",
    "back_product",
    "blade_grade",
    "blade_product",
    "collapse_recursive",
    "collapse_sequence",
    "collapse_two_level",
    "convert_value",
    "extract_equation",
    "format_dim_human",
    "get_domain_package",
    "get_native_library",
    "is_native_available",
    "make_openai_compatible_adapter",
    "parse_unit",
    "recover_between",
    "recover_grade1",
    "recover_two_stage",
    "register_domain_package",
    "reversion_sign",
    "verify_compressor_coolprop",
    "verify_engineering_answer",
    "verify_equation",
    "verify_state_points_coolprop",
]

try:
    from .torch_module import (
        CayleyCliffordRotor,
        RecursiveOrthogonalSubspaceModule,
    )

    __all__.extend([
        "CayleyCliffordRotor",
        "RecursiveOrthogonalSubspaceModule",
    ])
except ImportError:
    pass
