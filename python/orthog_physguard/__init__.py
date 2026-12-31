# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Orthog-PhysGuard: First-principles engineering verification & orthogonal subspace guardrails."""

__version__ = "0.2.6"

from .calcStepCheck import CalcSession, CalcStepRecord, PhysGuardRejection
from .batch import (
    BatchItemResult,
    BatchVerificationReport,
    CustomRule,
    MAX_BATCH_ITEMS,
    evaluate_custom_rules,
    load_custom_rules,
    verify_batch,
)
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
    RULESET_VERSION,
    ThermoHVACDomain,
    get_domain_package,
    get_ruleset_manifest,
    register_domain_package,
)
from .role_binding import (
    BoundRoleEntry,
    OrthogonalStructureStore,
    RoleRecoveryResult,
    RoleSlotConstraint,
)
from .server import (
    MAX_REQUEST_BYTES,
    build_openapi_spec,
    create_server,
    dispatch_api_request,
    serve_forever,
)
from .mcp_server import (
    MCP_TOOLS,
    handle_mcp_message,
    run_mcp_stdio,
)
from .expr_engine import (
    ExpressionAnalysis,
    MAX_AST_DEPTH,
    MAX_EQUATION_CHARS,
    MAX_TOKENS,
    SUPPORTED_FUNCTIONS,
    VariableSpec,
    analyze_expression,
    are_algebraically_equivalent,
)
from .law_verifier import (
    GOVERNING_LAWS,
    GoverningLaw,
    LawVerificationResult,
    list_governing_laws,
    register_governing_law,
    verify_governing_law,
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
    DYNAMIC_UNITS,
    PREFIXABLE_SI_ROOTS,
    RationalDimVec,
    SI_PREFIXES,
    UnitResolution,
    UnitSpec,
    convert_value,
    format_dim_human,
    parse_unit,
    register_unit,
    register_unit_resolver,
    resolve_unit,
)
from .sources import (
    CodataRegistry,
    ExternalLawCandidate,
    KnowledgeHub,
    PhysicalConstant,
    QudtRegistry,
    SourceCache,
    TheoriaEquationSource,
    UcumRegistry,
    WikidataEquationSource,
    get_default_hub,
    latex_equation_to_algebraic,
    load_knowledge_pack,
    parse_isq_dimension,
    parse_qudt_dimension_vector,
)
from .contracts import (
    CertificateVerificationResult,
    PhysicsVerificationError,
    physguard_verified,
    verify_certificate_file,
    verify_certificate_html,
)
from .gate import (
    AnnotatedEquationSpec,
    ChainStepResult,
    ChainVerificationReport,
    GateFinding,
    GateReport,
    extract_annotated_equations,
    latex_to_algebraic,
    run_physics_gate,
    verify_document_text,
    verify_equation_chain,
)
from .testing import (
    OrthogPhysGuardTestCase,
    assert_physics_verified,
    make_repo_physics_test_case,
)
from .verifier import (
    StageCheckResult,
    VerificationReport,
    verify_engineering_answer,
)

__all__ = [
    "CalcSession",
    "CalcStepRecord",
    "PhysGuardRejection",
    "__version__",
    "ATOMIC_UNITS",
    "DYNAMIC_UNITS",
    "PREFIXABLE_SI_ROOTS",
    "SI_PREFIXES",
    "UnitResolution",
    "register_unit",
    "register_unit_resolver",
    "resolve_unit",
    "CodataRegistry",
    "ExternalLawCandidate",
    "KnowledgeHub",
    "PhysicalConstant",
    "QudtRegistry",
    "SourceCache",
    "TheoriaEquationSource",
    "UcumRegistry",
    "WikidataEquationSource",
    "get_default_hub",
    "latex_equation_to_algebraic",
    "load_knowledge_pack",
    "parse_isq_dimension",
    "parse_qudt_dimension_vector",
    "AttemptRecord",
    "BPEPrefixTrie",
    "BatchItemResult",
    "BatchVerificationReport",
    "BoundRoleEntry",
    "CoolPropCheckResult",
    "CustomRule",
    "DEFAULT_CATALOG",
    "DOMAIN_REGISTRY",
    "DimVec",
    "DomainCheckResult",
    "DomainPackage",
    "ElectricalCircuitsDomain",
    "EngineeringContext",
    "MCP_TOOLS",
    "handle_mcp_message",
    "run_mcp_stdio",
    "EngineeringVerificationLoop",
    "EquipmentContext",
    "ExpressionAnalysis",
    "FluidSystemsDomain",
    "GOVERNING_LAWS",
    "GoverningLaw",
    "HARD_MASK_VALUE",
    "HAS_COOLPROP",
    "InvalidPrefixError",
    "LawVerificationResult",
    "LoopResult",
    "MechanicsStructuresDomain",
    "Multivector",
    "NativeLibrary",
    "OrthogonalStructureStore",
    "RationalDimVec",
    "RoleRecoveryResult",
    "RoleSlotConstraint",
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
    "build_openapi_spec",
    "collapse_recursive",
    "collapse_sequence",
    "collapse_two_level",
    "convert_value",
    "create_server",
    "dispatch_api_request",
    "evaluate_custom_rules",
    "extract_equation",
    "format_dim_human",
    "get_domain_package",
    "get_native_library",
    "is_native_available",
    "list_governing_laws",
    "load_custom_rules",
    "make_openai_compatible_adapter",
    "parse_unit",
    "recover_between",
    "recover_grade1",
    "recover_two_stage",
    "register_domain_package",
    "register_governing_law",
    "reversion_sign",
    "serve_forever",
    "verify_batch",
    "verify_compressor_coolprop",
    "verify_engineering_answer",
    "verify_equation",
    "verify_governing_law",
    "verify_state_points_coolprop",
    "AnnotatedEquationSpec",
    "CertificateVerificationResult",
    "ChainStepResult",
    "ChainVerificationReport",
    "GateFinding",
    "GateReport",
    "PhysicsVerificationError",
    "extract_annotated_equations",
    "latex_to_algebraic",
    "physguard_verified",
    "run_physics_gate",
    "verify_certificate_file",
    "verify_certificate_html",
    "MAX_AST_DEPTH",
    "MAX_BATCH_ITEMS",
    "MAX_EQUATION_CHARS",
    "MAX_REQUEST_BYTES",
    "MAX_TOKENS",
    "OrthogPhysGuardTestCase",
    "RULESET_VERSION",
    "assert_physics_verified",
    "get_ruleset_manifest",
    "make_repo_physics_test_case",
    "verify_document_text",
    "verify_equation_chain",
]

import importlib.util as _importlib_util

_LAZY_TORCH_EXPORTS = (
    "CayleyCliffordRotor",
    "RecursiveOrthogonalSubspaceModule",
)

_LAZY_NUMPY_EXPORTS = (
    "GainScheduledKalmanMemoryGovernor",
    "GovernorConfig",
    "GovernorStepInfo",
)

if _importlib_util.find_spec("torch") is not None:
    __all__.extend(_LAZY_TORCH_EXPORTS)

if _importlib_util.find_spec("numpy") is not None:
    __all__.extend(_LAZY_NUMPY_EXPORTS)


def __getattr__(name: str):
    """PEP 562 lazy loading for heavy optional PyTorch / NumPy modules.

    Keeps ``import orthog_physguard`` and CLI/MCP cold startup sub-second
    without loading PyTorch or NumPy DLLs unless those modules are explicitly accessed.
    """
    if name in _LAZY_TORCH_EXPORTS:
        from . import torch_module

        value = getattr(torch_module, name)
        globals()[name] = value
        return value
    if name in _LAZY_NUMPY_EXPORTS:
        from . import memory_governor

        value = getattr(memory_governor, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals().keys()) | set(__all__))
