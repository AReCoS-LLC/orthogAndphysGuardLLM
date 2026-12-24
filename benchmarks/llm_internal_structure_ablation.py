#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Central Evidence Benchmark #2: Verifier-Disabled Internal LLM Structure Ablation
(Strict Orthogonality Isolation Across K=3 and K=6 Clauses).

Addresses experimental confound rigor:
  - EVERY architecture variant receives the EXACT SAME explicit `role_masks`
    input so orthogonality is isolated cleanly from having role annotations!
  - Specifically, `non_orth_projection` uses the EXACT SAME role-gated subspace
    architecture and coupling_lambda as `orthog_subspace`, differing ONLY in the
    absence of orthogonality (no orthonormal B^T B = I basis, no Cayley SO(K) rotor,
    and no orthogonality regularizer).
  - Evaluates BOTH small clause count (K=3) AND higher clause count (K=6, with
    8 possible component roles, reordered clauses, and strictly held-out
    UNFAMILIAR variable symbol IDs never seen during training).
  - Logs convergence checkpoints across training steps across 3 seeds with the
    external verifier COMPLETELY DISABLED.
  - Includes a built-in role-mask sensitivity assertion verifying every single
    variant actually consumes `role_masks` in its forward pass.

Usage:
    python benchmarks/llm_internal_structure_ablation.py --seeds 3 --steps 450
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

import orthog_physguard as opg
from orthog_physguard import RecursiveOrthogonalSubspaceModule

torch.set_num_threads(1)

# Multi-domain engineering vocabulary supporting up to 8 distinct component roles:
# 0..7   : 8 component roles (evap, cond, comp, hx, beam, flange, branch1, pump)
# 8..15  : 8 physical SI unit/value classes -> prediction targets
# 16..39 : 24 training variable symbols (strictly disjoint from test!)
# 40..63 : 24 UNFAMILIAR held-out variable symbols (ONLY seen in test set!)
# 64..66 : special tokens (SEP, EQ, QUERY)
NUM_ROLES = 8
NUM_UNITS = 8
TRAIN_VAR_START, TRAIN_VAR_END = 16, 40
TEST_VAR_START, TEST_VAR_END = 40, 64
TOK_SEP, TOK_EQ, TOK_QUERY = 64, 65, 66
VOCAB_SIZE = 67


def generate_batch(
    batch_size: int,
    gen: torch.Generator,
    *,
    num_clauses: int = 3,
    unfamiliar_vars: bool = False,
    reordered: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized multi-clause engineering prompt generator (4*num_clauses + 2 tokens)."""
    var_lo = TEST_VAR_START if unfamiliar_vars else TRAIN_VAR_START
    var_hi = TEST_VAR_END if unfamiliar_vars else TRAIN_VAR_END
    seq_len = 4 * num_clauses + 2

    # Distinct roles per sample via random key argsort
    role_scores = torch.rand((batch_size, NUM_ROLES), generator=gen)
    roles = role_scores.argsort(dim=-1)[:, :num_clauses]  # (B, C)
    units = torch.randint(0, NUM_UNITS, (batch_size, num_clauses), generator=gen)  # (B, C)
    v_ids = torch.randint(var_lo, var_hi, (batch_size, num_clauses), generator=gen)  # (B, C)
    pick = torch.randint(0, num_clauses, (batch_size,), generator=gen)  # (B,)
    b_idx = torch.arange(batch_size)
    target_role = roles[b_idx, pick]  # (B,)
    target_unit = units[b_idx, pick]  # (B,)

    xs = torch.empty((batch_size, seq_len), dtype=torch.long)
    role_masks = torch.zeros((batch_size, seq_len, NUM_ROLES), dtype=torch.float32)

    eq_col = torch.full((batch_size, num_clauses), TOK_EQ, dtype=torch.long)
    u_toks = NUM_ROLES + units
    if reordered:
        clauses = torch.stack([u_toks, eq_col, v_ids, roles], dim=-1)  # (B, C, 4)
    else:
        clauses = torch.stack([roles, v_ids, eq_col, u_toks], dim=-1)  # (B, C, 4)
    xs[:, : 4 * num_clauses] = clauses.reshape(batch_size, 4 * num_clauses)
    xs[:, 4 * num_clauses] = TOK_QUERY
    xs[:, 4 * num_clauses + 1] = target_role

    # One-hot role masks per clause token
    oh_clauses = F.one_hot(roles, num_classes=NUM_ROLES).float()  # (B, C, R)
    role_masks[:, : 4 * num_clauses, :] = oh_clauses.repeat_interleave(4, dim=1)
    role_masks[:, 4 * num_clauses, :] = 1.0
    role_masks[:, 4 * num_clauses + 1, :] = F.one_hot(target_role, num_classes=NUM_ROLES).float()

    return xs, role_masks, target_unit


class NonOrthogonalRoleSubspaceModule(nn.Module):
    """Exact architectural twin of RecursiveOrthogonalSubspaceModule WITHOUT orthogonality.

    Receives the exact same `active_role_mask` and applies the exact same soft coupling
    weight `coupling_lambda`, using an unconstrained learned basis matrix instead of
    orthonormal B^T B = I_K + Cayley SO(K) rotor. This cleanly isolates orthogonality.
    """

    def __init__(self, d_model: int, num_roles: int, subspace_dim: int, coupling_lambda: float = 3.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_roles = num_roles
        self.subspace_dim = subspace_dim
        self.k_total = num_roles * subspace_dim
        self.coupling_lambda = coupling_lambda
        # Unconstrained non-orthogonal linear projection & reconstruction (matched rank K)
        self.proj_down = nn.Parameter(torch.randn(d_model, self.k_total) / math.sqrt(d_model))
        self.mix = nn.Parameter(torch.eye(self.k_total) + 0.1 * torch.randn(self.k_total, self.k_total))
        self.proj_up = nn.Parameter(torch.randn(self.k_total, d_model) / math.sqrt(self.k_total))

    def forward(self, x: torch.Tensor, active_role_mask: torch.Tensor) -> torch.Tensor:
        # Identical role-gating mechanics as RecursiveOrthogonalSubspaceModule
        coeffs = x @ self.proj_down  # (B, T, K)
        coeffs = coeffs @ self.mix
        role_gate = active_role_mask.repeat_interleave(self.subspace_dim, dim=-1)  # (B, T, K)
        scale = 1.0 + self.coupling_lambda * role_gate
        gated = coeffs * scale
        return x + (gated @ self.proj_up)


class EngineeringStructureTransformer(nn.Module):
    """2-layer Transformer where ALL 4 variants receive identical explicit `role_masks`."""

    def __init__(self, variant: str, d_model: int = 48, nhead: int = 4, max_seq: int = 36) -> None:
        super().__init__()
        self.variant = variant
        self.d_model = d_model
        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos_emb = nn.Embedding(max_seq, d_model)
        # Shared explicit role-mask projection used by ALL variants so every variant gets equivalent role info!
        self.role_input_proj = nn.Linear(NUM_ROLES, d_model, bias=False)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=96,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.enc1 = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)

        if variant == "orthog_subspace":
            # Exact SO(K) Cayley Rotor + Orthonormal Role Basis (K = 8 roles * 4 = 32 <= d_model=48)
            self.mid_orth = RecursiveOrthogonalSubspaceModule(
                d_model=d_model,
                num_roles=NUM_ROLES,
                subspace_dim=4,
                learnable_basis=False,
                coupling_lambda=3.0,
                hard_coupling=False,
                residual_orth=True,
            )
        elif variant == "non_orth_projection":
            # Exact same role-gated subspace architecture & K=32 rank, WITHOUT orthogonality!
            self.mid_non_orth = NonOrthogonalRoleSubspaceModule(
                d_model=d_model, num_roles=NUM_ROLES, subspace_dim=4, coupling_lambda=3.0,
            )
        elif variant == "hrr_hadamard_vsa":
            # Multiplicative role-key Hadamard VSA binding using exact same role_masks
            self.role_keys = nn.Parameter(torch.randn(NUM_ROLES, d_model) * 0.5)
            self.vsa_proj = nn.Linear(d_model, d_model, bias=False)
        elif variant == "baseline":
            # Role-conditioned dense FFN residual (uses role_masks explicitly!)
            self.base_role_gate = nn.Linear(NUM_ROLES, 32, bias=False)
            self.base_fc1 = nn.Linear(d_model, 32, bias=False)
            self.base_fc2 = nn.Linear(32, d_model, bias=False)
        else:
            raise ValueError(f"Unknown variant: {variant}")

        layer2 = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=96,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.enc2 = nn.TransformerEncoder(layer2, num_layers=1, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, NUM_UNITS)

    def forward(self, x: torch.Tensor, role_masks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        # EVERY variant gets equivalent explicit role information at the input layer too!
        h = self.tok_emb(x) + self.pos_emb(pos) + self.role_input_proj(role_masks)
        h = self.enc1(h)

        reg_loss = torch.zeros((), device=x.device)
        if self.variant == "orthog_subspace":
            h = self.mid_orth(h, active_role_mask=role_masks, coupling_lambda=3.0, hard=False)
            reg_loss = 0.01 * self.mid_orth.orthogonality_loss()
        elif self.variant == "non_orth_projection":
            h = self.mid_non_orth(h, active_role_mask=role_masks)
        elif self.variant == "hrr_hadamard_vsa":
            rk = role_masks @ self.role_keys
            h = h + self.vsa_proj(h * rk)
        elif self.variant == "baseline":
            h = h + self.base_fc2(F.gelu(self.base_fc1(h) + self.base_role_gate(role_masks)))

        h = self.enc2(h)
        logits = self.head(h[:, -1, :])
        return logits, reg_loss


def verify_all_variants_use_role_masks(variants: Sequence[str]) -> Dict[str, float]:
    """Anti-confound proof: perturbing role_masks MUST change logits for EVERY variant."""
    gen = torch.Generator().manual_seed(999)
    x, rm1, _ = generate_batch(4, gen, num_clauses=3)
    rm2 = torch.roll(rm1, shifts=1, dims=-1)
    deltas: Dict[str, float] = {}
    for v in variants:
        torch.manual_seed(0)
        m = EngineeringStructureTransformer(variant=v)
        m.eval()
        with torch.no_grad():
            l1, _ = m(x, rm1)
            l2, _ = m(x, rm2)
            delta = float((l1 - l2).abs().max().item())
        if delta <= 1e-6:
            raise RuntimeError(f"Confound detected: variant '{v}' ignored role_masks (max delta={delta})!")
        deltas[v] = round(delta, 6)
    return deltas


def train_and_evaluate(
    variant: str,
    seed: int,
    *,
    num_clauses: int,
    steps: int = 260,
    batch_size: int = 32,
    checkpoints: Sequence[int] = (60, 130, 200, 260),
) -> Dict[str, Any]:
    torch.manual_seed(seed)
    gen_train = torch.Generator().manual_seed(seed * 1000 + num_clauses * 10 + 1)
    gen_id = torch.Generator().manual_seed(seed * 1000 + num_clauses * 10 + 2)
    gen_ood = torch.Generator().manual_seed(seed * 1000 + num_clauses * 10 + 3)
    gen_reord = torch.Generator().manual_seed(seed * 1000 + num_clauses * 10 + 4)

    model = EngineeringStructureTransformer(variant=variant)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-2)

    x_id, rm_id, y_id = generate_batch(256, gen_id, num_clauses=num_clauses, unfamiliar_vars=False)
    x_ood, rm_ood, y_ood = generate_batch(256, gen_ood, num_clauses=num_clauses, unfamiliar_vars=True)
    x_re, rm_re, y_re = generate_batch(256, gen_reord, num_clauses=num_clauses, unfamiliar_vars=True, reordered=True)

    ckpt_set = sorted(set(c for c in checkpoints if c <= steps) | {steps})
    curve: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        xb, rmb, yb = generate_batch(batch_size, gen_train, num_clauses=num_clauses, unfamiliar_vars=False)
        opt.zero_grad()
        logits, reg = model(xb, rmb)
        loss = F.cross_entropy(logits, yb) + reg
        loss.backward()
        opt.step()

        if step in ckpt_set:
            model.eval()
            with torch.no_grad():
                l_id, _ = model(x_id, rm_id)
                l_ood, _ = model(x_ood, rm_ood)
                l_re, _ = model(x_re, rm_re)
                curve.append({
                    "step": step,
                    "id_acc_pct": round(float((l_id.argmax(-1) == y_id).float().mean().item()) * 100.0, 2),
                    "unfamiliar_acc_pct": round(float((l_ood.argmax(-1) == y_ood).float().mean().item()) * 100.0, 2),
                    "reordered_unfamiliar_acc_pct": round(float((l_re.argmax(-1) == y_re).float().mean().item()) * 100.0, 2),
                    "unfamiliar_ce_loss": round(float(F.cross_entropy(l_ood, y_ood).item()), 4),
                })
    train_s = time.perf_counter() - t0
    final = curve[-1]

    return {
        "variant": variant,
        "num_clauses": num_clauses,
        "seed": seed,
        "trainable_params": n_params,
        "train_time_s": round(train_s, 3),
        "held_out_id_acc_pct": final["id_acc_pct"],
        "held_out_unfamiliar_vars_acc_pct": final["unfamiliar_acc_pct"],
        "held_out_reordered_unfamiliar_acc_pct": final["reordered_unfamiliar_acc_pct"],
        "held_out_unfamiliar_ce_loss": final["unfamiliar_ce_loss"],
        "convergence_curve": curve,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Strict Orthogonality-Isolated Internal LLM Structure Ablation")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=260)
    parser.add_argument("--clauses", type=int, nargs="+", default=[3, 6])
    parser.add_argument(
        "--save",
        type=str,
        default=str(ROOT / "benchmarks" / "results" / "llm_internal_structure_ablation.json"),
    )
    args = parser.parse_args()

    variants = ["baseline", "non_orth_projection", "hrr_hadamard_vsa", "orthog_subspace"]
    role_deltas = verify_all_variants_use_role_masks(variants)

    by_clause: Dict[str, Any] = {}
    raw_runs: List[Dict[str, Any]] = []

    for k_cl in args.clauses:
        summary: Dict[str, Any] = {}
        for v in variants:
            v_runs = []
            for s in range(args.seeds):
                r = train_and_evaluate(
                    v, seed=10 + s, num_clauses=k_cl, steps=args.steps,
                    checkpoints=(args.steps // 4, args.steps // 2, (3 * args.steps) // 4, args.steps),
                )
                v_runs.append(r)
                print(
                    f"[K={k_cl} | {v:<19} | seed={10+s}] "
                    f"id={r['held_out_id_acc_pct']:5.1f}% unfam={r['held_out_unfamiliar_vars_acc_pct']:5.1f}% "
                    f"reord={r['held_out_reordered_unfamiliar_acc_pct']:5.1f}% ({r['train_time_s']:.1f}s)",
                    flush=True,
                )
            raw_runs.extend(v_runs)
            id_accs = [r["held_out_id_acc_pct"] for r in v_runs]
            ood_accs = [r["held_out_unfamiliar_vars_acc_pct"] for r in v_runs]
            re_accs = [r["held_out_reordered_unfamiliar_acc_pct"] for r in v_runs]
            ood_losses = [r["held_out_unfamiliar_ce_loss"] for r in v_runs]
            summary[v] = {
                "trainable_params": v_runs[0]["trainable_params"],
                "mean_id_acc_pct": round(statistics.mean(id_accs), 2),
                "std_id_acc_pct": round(statistics.stdev(id_accs) if len(id_accs) > 1 else 0.0, 2),
                "mean_unfamiliar_acc_pct": round(statistics.mean(ood_accs), 2),
                "std_unfamiliar_acc_pct": round(statistics.stdev(ood_accs) if len(ood_accs) > 1 else 0.0, 2),
                "mean_reordered_unfamiliar_acc_pct": round(statistics.mean(re_accs), 2),
                "std_reordered_unfamiliar_acc_pct": round(statistics.stdev(re_accs) if len(re_accs) > 1 else 0.0, 2),
                "mean_unfamiliar_ce_loss": round(statistics.mean(ood_losses), 4),
                "mean_train_s": round(statistics.mean(r["train_time_s"] for r in v_runs), 2),
            }
        by_clause[f"K_{k_cl}_clauses"] = summary

    payload = {
        "description": (
            "Strict orthogonality-isolated internal LLM structure ablation with EXTERNAL VERIFIER DISABLED. "
            "Every variant receives identical explicit role_masks; non_orth_projection is the exact "
            "role-gated subspace twin of orthog_subspace without orthogonality or Cayley SO(K) rotors."
        ),
        "external_verifier_enabled": False,
        "equivalent_role_masks_for_all_variants": True,
        "role_mask_sensitivity_max_logit_delta": role_deltas,
        "software_manifest": {
            "orthog_physguard": opg.__version__,
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "config": {
            "seeds": args.seeds,
            "steps": args.steps,
            "clauses_tested": list(args.clauses),
            "num_roles": NUM_ROLES,
            "batch_size": 32,
            "eval_samples": 256,
        },
        "by_clause_count": by_clause,
        "raw_runs": raw_runs,
    }
    out = Path(args.save)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=" * 108)
    print("Central Evidence #2: Verifier-DISABLED Internal Ablation (ALL Variants Receive Identical role_masks)")
    print(f"Role-mask sensitivity verified (max |delta logit| > 0 for all): {role_deltas}")
    print("=" * 108)
    for key, summary in by_clause.items():
        print(f"\n--- {key} ({args.seeds} seeds, {args.steps} steps, Verifier OFF) ---")
        print(f"{'Variant':<22} | {'Params':>7} | {'ID Acc':>15} | {'Unfamiliar Vars':>17} | {'Reordered Unfam':>17} | {'CE Loss':>8}")
        print("-" * 102)
        for v in variants:
            s = summary[v]
            print(
                f"{v:<22} | {s['trainable_params']:>7,} | "
                f"{s['mean_id_acc_pct']:>6.2f}% +/-{s['std_id_acc_pct']:>4.1f}% | "
                f"{s['mean_unfamiliar_acc_pct']:>6.2f}% +/-{s['std_unfamiliar_acc_pct']:>5.2f}% | "
                f"{s['mean_reordered_unfamiliar_acc_pct']:>6.2f}% +/-{s['std_reordered_unfamiliar_acc_pct']:>5.2f}% | "
                f"{s['mean_unfamiliar_ce_loss']:>8.4f}"
            )
    print(f"\nSaved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
