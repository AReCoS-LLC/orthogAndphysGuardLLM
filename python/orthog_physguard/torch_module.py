# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""PyTorch modules for exact SO(K) Cayley rotors and recursive orthogonal subspaces."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

from .bpe_trie import HARD_MASK_VALUE


def _orthonormal_columns(rows: int, cols: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if cols > rows:
        raise ValueError(f"Cannot build {cols} orthonormal columns in R^{rows}")
    gen = torch.randn(rows, cols, dtype=dtype, device=device)
    q, r = torch.linalg.qr(gen, mode="reduced")
    # Fix sign ambiguity deterministically so diag(R) >= 0.
    signs = torch.sign(torch.diagonal(r))
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    return q * signs.unsqueeze(0)


class CayleyCliffordRotor(nn.Module):
    """Exact SO(K) orthogonal rotor via the Cayley transform of a skew matrix.

    For any real skew-symmetric matrix ``A = -A^T``, ``I + A`` has eigenvalues
    ``1 + i*omega`` (never zero), so ``R = (I - A)(I + A)^{-1}`` is guaranteed
    unconditionally to lie in ``SO(K)``: ``R^T R = I`` and ``det(R) = +1``.
    """

    def __init__(self, dim: int, *, init_scale: float = 0.0) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = int(dim)
        self.skew_params = nn.Parameter(torch.empty(self.dim, self.dim))
        if init_scale == 0.0:
            nn.init.zeros_(self.skew_params)
        else:
            nn.init.normal_(self.skew_params, mean=0.0, std=init_scale)

    def skew_matrix(self) -> torch.Tensor:
        return 0.5 * (self.skew_params - self.skew_params.transpose(-1, -2))

    def matrix(self) -> torch.Tensor:
        """Return exact orthogonal rotor matrix ``R in SO(dim)``."""
        a = self.skew_matrix()
        eye = torch.eye(self.dim, dtype=a.dtype, device=a.device)
        return torch.linalg.solve(eye + a, eye - a)

    def orthogonality_error(self) -> torch.Tensor:
        """Return Frobenius norm ``||R^T R - I||_F``."""
        r = self.matrix()
        eye = torch.eye(self.dim, dtype=r.dtype, device=r.device)
        return torch.linalg.matrix_norm(r.transpose(-1, -2) @ r - eye, ord="fro")

    def forward(self, x: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
        """Rotate row vectors ``x`` of shape ``(..., dim)`` by ``R`` (or ``R^T``)."""
        if x.shape[-1] != self.dim:
            raise ValueError(f"Expected last dimension {self.dim}, got {x.shape[-1]}")
        r = self.matrix().to(dtype=x.dtype, device=x.device)
        return (x @ r) if inverse else (x @ r.transpose(-1, -2))


class RecursiveOrthogonalSubspaceModule(nn.Module):
    """Drop-in PyTorch orthogonal subspace layer with Cayley SO(K) rotors.

    Projects representations into ``num_roles`` orthogonal subspaces of size
    ``subspace_dim`` (total rank ``K = num_roles * subspace_dim <= d_model``),
    supports dictionary-anchored (frozen) or learned multi-role bases with a
    column-orthogonality regularizer, and applies exact Soft (finite lambda)
    or Hard (lambda=+inf) subspace coupling.
    """

    def __init__(
        self,
        d_model: int,
        num_roles: int,
        subspace_dim: int,
        *,
        dictionary_basis: Optional[torch.Tensor] = None,
        learnable_basis: bool = False,
        coupling_lambda: float = 0.0,
        hard_coupling: bool = False,
        residual_orth: bool = True,
    ) -> None:
        super().__init__()
        if d_model <= 0 or num_roles <= 0 or subspace_dim <= 0:
            raise ValueError("d_model, num_roles, and subspace_dim must be positive")
        total_rank = num_roles * subspace_dim
        if total_rank > d_model:
            raise ValueError(
                f"num_roles * subspace_dim ({total_rank}) must be <= d_model ({d_model})"
            )
        if math.isnan(coupling_lambda) or coupling_lambda < 0.0:
            raise ValueError("coupling_lambda must be non-negative (or +inf)")

        self.d_model = int(d_model)
        self.num_roles = int(num_roles)
        self.subspace_dim = int(subspace_dim)
        self.total_rank = int(total_rank)
        self.coupling_lambda = float(coupling_lambda)
        self.hard_coupling = bool(hard_coupling)
        self.residual_orth = bool(residual_orth)

        if dictionary_basis is not None:
            if dictionary_basis.shape != (self.d_model, self.total_rank):
                raise ValueError(
                    f"dictionary_basis must have shape ({self.d_model}, {self.total_rank}), "
                    f"got {tuple(dictionary_basis.shape)}"
                )
            basis_init = dictionary_basis.detach().clone()
            self._anchored = not learnable_basis
        else:
            basis_init = _orthonormal_columns(self.d_model, self.total_rank, torch.float32, torch.device("cpu"))
            self._anchored = False

        if self._anchored:
            self.register_buffer("basis", basis_init)
        else:
            self.basis = nn.Parameter(basis_init)

        self.rotor = CayleyCliffordRotor(self.total_rank, init_scale=0.0)

    def effective_basis(self) -> torch.Tensor:
        """Return rotor-transported basis ``B_eff = B @ R`` of shape ``(d_model, K)``."""
        r = self.rotor.matrix().to(dtype=self.basis.dtype, device=self.basis.device)
        return self.basis @ r

    def orthogonality_loss(self) -> torch.Tensor:
        """Column-orthogonality regularizer ``||B_eff^T B_eff - I_K||_F^2``."""
        b = self.effective_basis()
        gram = b.transpose(-1, -2) @ b
        eye = torch.eye(self.total_rank, dtype=b.dtype, device=b.device)
        diff = gram - eye
        return torch.sum(diff * diff)

    def orthogonality_error(self) -> torch.Tensor:
        """Return Frobenius orthogonality residual ``||B_eff^T B_eff - I_K||_F``."""
        return torch.sqrt(self.orthogonality_loss().clamp_min(0.0))

    def _compute_role_gates(
        self,
        active_role_mask: Optional[torch.Tensor],
        ref: torch.Tensor,
        *,
        lam: float,
        hard: bool,
        allow_empty_hard: bool = False,
    ) -> Optional[torch.Tensor]:
        """Validate and convert ``active_role_mask`` into per-role subspace gains.

        Requirements on ``active_role_mask``:
          - Must have last dimension equal to ``self.num_roles``.
          - Leading dimensions must be broadcast-compatible with ``x.shape[:-1]``
            (e.g., ``(num_roles,)``, ``(B, num_roles)``, or ``(B, T, num_roles)``).
          - Entries must be finite values in ``[0, 1]`` (or boolean).
          - Under hard coupling (``hard=True`` or ``lam=+inf``), every position must
            activate at least one role (sum > 0) unless ``allow_empty_hard=True``;
            otherwise a ``ValueError`` is raised instead of silently zeroing the subspace.
        """
        if active_role_mask is None:
            return None
        if active_role_mask.ndim == 0 or active_role_mask.shape[-1] != self.num_roles:
            raise ValueError(
                f"active_role_mask must have last dimension num_roles={self.num_roles}, "
                f"got shape {tuple(active_role_mask.shape)}"
            )
        # Verify broadcast compatibility with x.shape[:-1]
        expected_prefix = ref.shape[:-1]
        try:
            torch.broadcast_shapes(expected_prefix, active_role_mask.shape[:-1])
        except RuntimeError as exc:
            raise ValueError(
                f"active_role_mask leading shape {tuple(active_role_mask.shape[:-1])} is not "
                f"broadcast-compatible with input leading shape {tuple(expected_prefix)}"
            ) from exc

        mask = active_role_mask.to(dtype=ref.dtype, device=ref.device)
        if not torch.isfinite(mask).all():
            raise ValueError("active_role_mask must contain only finite values")
        if (mask < 0.0).any() or (mask > 1.0).any():
            raise ValueError("active_role_mask entries must lie in [0, 1] (or be boolean)")

        is_hard = hard or (math.isinf(lam) and lam > 0.0)
        if is_hard and not allow_empty_hard:
            if (mask.sum(dim=-1) <= 0.0).any():
                raise ValueError(
                    "active_role_mask has an all-zero row under hard coupling (no active role). "
                    "Provide at least one active role per token or pass allow_empty_hard=True."
                )
        if is_hard:
            return mask
        # Soft coupling: active roles retain gain 1.0, inactive roles attenuate by exp(-lam).
        atten = math.exp(-lam)
        return mask + (1.0 - mask) * atten

    def forward(
        self,
        x: torch.Tensor,
        *,
        active_role_mask: Optional[torch.Tensor] = None,
        coupling_lambda: Optional[float] = None,
        hard: Optional[bool] = None,
        allow_empty_hard: bool = False,
        return_diagnostics: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """Project ``x`` through the orthogonal multi-role subspace and SO(K) rotor."""
        if x.shape[-1] != self.d_model:
            raise ValueError(f"Expected last dimension {self.d_model}, got {x.shape[-1]}")

        lam = self.coupling_lambda if coupling_lambda is None else float(coupling_lambda)
        if math.isnan(lam) or lam < 0.0:
            raise ValueError("coupling_lambda must be non-negative (or +inf)")
        use_hard = self.hard_coupling if hard is None else bool(hard)

        b_eff = self.effective_basis().to(dtype=x.dtype, device=x.device)
        coeffs = x @ b_eff  # (..., K)
        full_proj = coeffs @ b_eff.transpose(-1, -2)

        gates = self._compute_role_gates(
            active_role_mask, coeffs, lam=lam, hard=use_hard, allow_empty_hard=allow_empty_hard
        )
        if gates is not None:
            role_view = coeffs.reshape(*coeffs.shape[:-1], self.num_roles, self.subspace_dim)
            gated_view = role_view * gates.unsqueeze(-1)
            gated_coeffs = gated_view.reshape_as(coeffs)
        else:
            gated_coeffs = coeffs

        subspace_out = gated_coeffs @ b_eff.transpose(-1, -2)
        out = (x - full_proj + subspace_out) if self.residual_orth else subspace_out

        if not return_diagnostics:
            return out

        diagnostics = {
            "coeffs": coeffs,
            "gated_coeffs": gated_coeffs,
            "orth_loss": self.orthogonality_loss(),
            "rotor_orth_error": self.rotor.orthogonality_error(),
        }
        return out, diagnostics

    @staticmethod
    def project_logits(
        logits: torch.Tensor,
        allowed_mask: torch.Tensor,
        *,
        lam: float = math.inf,
        hard: bool = False,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Apply exact Soft (``+lam`` on allowed) or Hard (``-1e9`` on disallowed) logit projection.

        Requirements on ``allowed_mask``:
          - Must match ``logits.shape`` (last dimension ``V``) and be boolean or 0/1.
          - Under hard masking, if any row has zero allowed tokens:
            * When ``eos_token_id`` is provided, routes that row strictly to ``eos_token_id``
              so generation halts safely rather than picking arbitrary token 0.
            * When ``eos_token_id`` is ``None``, raises ``ValueError`` explicitly.
        """
        lam_f = float(lam)
        if math.isnan(lam_f) or lam_f < 0.0:
            raise ValueError("lam must be non-negative (or +inf for hard masking)")
        if allowed_mask.shape != logits.shape:
            raise ValueError(
                f"allowed_mask shape {tuple(allowed_mask.shape)} must match logits shape {tuple(logits.shape)}"
            )
        allowed = allowed_mask.to(dtype=torch.bool, device=logits.device)
        is_hard = hard or (math.isinf(lam_f) and lam_f > 0.0)
        if is_hard:
            empty_rows = ~allowed.any(dim=-1)
            if empty_rows.any():
                if eos_token_id is None or eos_token_id < 0 or eos_token_id >= logits.shape[-1]:
                    raise ValueError(
                        "allowed_mask has an all-False row under hard projection and no valid "
                        "eos_token_id was provided to stop generation safely."
                    )
                allowed = allowed.clone()
                allowed[empty_rows, eos_token_id] = True
            return torch.where(allowed, logits, torch.full_like(logits, float(HARD_MASK_VALUE)))
        return logits + allowed.to(dtype=logits.dtype) * lam_f
