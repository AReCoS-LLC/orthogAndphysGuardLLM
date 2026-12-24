# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Optional thermophysical property bridges (e.g., CoolProp)."""

from .coolprop_bridge import (
    CoolPropCheckResult,
    HAS_COOLPROP,
    verify_compressor_coolprop,
    verify_state_points_coolprop,
)

__all__ = [
    "CoolPropCheckResult",
    "HAS_COOLPROP",
    "verify_compressor_coolprop",
    "verify_state_points_coolprop",
]
