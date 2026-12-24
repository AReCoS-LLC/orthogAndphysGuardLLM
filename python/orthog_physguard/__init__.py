# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Orthog-PhysGuard: First-principles orthogonal subspace and SI physics guardrails."""

from .bpe_trie import BPEPrefixTrie, HARD_MASK_VALUE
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
from .native_bridge import NativeLibrary, get_native_library, is_native_available
from .si_verifier import (
    DEFAULT_CATALOG,
    DimVec,
    SI_BASIS_NAMES,
    VerificationResult,
    verify_equation,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BPEPrefixTrie",
    "HARD_MASK_VALUE",
    "DEFAULT_CATALOG",
    "DimVec",
    "Multivector",
    "NativeLibrary",
    "SI_BASIS_NAMES",
    "VerificationResult",
    "back_product",
    "blade_grade",
    "blade_product",
    "collapse_recursive",
    "collapse_sequence",
    "collapse_two_level",
    "get_native_library",
    "is_native_available",
    "recover_between",
    "recover_grade1",
    "recover_two_stage",
    "reversion_sign",
    "verify_equation",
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
    # PyTorch is an optional dependency; core Clifford/SI/BPE modules remain available.
    pass
