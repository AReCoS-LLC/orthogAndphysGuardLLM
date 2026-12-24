# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Unit tests for the Orthog-PhysGuard Python and PyTorch SDK."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard import (
    BPEPrefixTrie,
    DimVec,
    HARD_MASK_VALUE,
    Multivector,
    back_product,
    blade_product,
    collapse_recursive,
    collapse_two_level,
    recover_between,
    recover_grade1,
    recover_two_stage,
    verify_equation,
)

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import torch
    from orthog_physguard import CayleyCliffordRotor, RecursiveOrthogonalSubspaceModule

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestCliffordAlgebra(unittest.TestCase):
    def test_basis_anticommutation_and_signature(self) -> None:
        for i in range(6):
            ei = Multivector.basis(i)
            sq = ei * ei
            self.assertAlmostEqual(sq.scalar_part(), 1.0, places=14)
            self.assertAlmostEqual(sq.norm(), 1.0, places=14)
            for j in range(i + 1, 6):
                ej = Multivector.basis(j)
                self.assertAlmostEqual((ei * ej + ej * ei).norm(), 0.0, places=14)
                self.assertAlmostEqual(ei.wedge(ej).distance_to(ei * ej), 0.0, places=14)

    def test_high_axis_blade_product(self) -> None:
        sign_same, mask_same = blade_product(1 << 80, 1 << 80)
        self.assertEqual((sign_same, mask_same), (1.0, 0))
        sign_swap, mask_swap = blade_product(1 << 80, 1 << 2)
        self.assertEqual((sign_swap, mask_swap), (-1.0, (1 << 80) | (1 << 2)))

    def test_unit_norm_and_reversion_identity(self) -> None:
        u0 = (Multivector.basis(0, 3.0) + Multivector.basis(1, 4.0)).normalized()
        u1 = (Multivector.basis(1, -1.0) + Multivector.basis(2, 2.0)).normalized()
        u2 = (Multivector.basis(3, 1.0) + Multivector.basis(4, 1.0)).normalized()
        versor = u0 * u1 * u2
        self.assertAlmostEqual(versor.norm(), 1.0, places=13)
        self.assertAlmostEqual(
            (versor.reverse() * versor).distance_to(Multivector.scalar(1.0)),
            0.0,
            places=13,
        )

    def test_single_level_back_product_zero_crosstalk(self) -> None:
        roles = [Multivector.basis(i) for i in range(4)]
        vals = [
            (Multivector.basis(4, 0.6) + Multivector.basis(5, 0.8)).normalized(),
            (Multivector.basis(4, -0.8) + Multivector.basis(5, 0.6)).normalized(),
            (Multivector.basis(5, 1.0) + Multivector.basis(6, 2.0)).normalized(),
            (Multivector.basis(4, 0.5) - Multivector.basis(6, 0.5)).normalized(),
        ]
        sup = Multivector()
        for r, v in zip(roles, vals):
            sup = sup + r * v
        for r, v in zip(roles, vals):
            recovered = recover_grade1(r, sup)
            self.assertAlmostEqual(recovered.distance_to(v), 0.0, places=13)

    def test_two_stage_and_recursive_collapse(self) -> None:
        outer_roles = [Multivector.basis(0), Multivector.basis(1)]
        inner_roles = [Multivector.basis(2), Multivector.basis(3)]
        vals = [
            [
                (Multivector.basis(4, 0.6) + Multivector.basis(5, 0.8)).normalized(),
                (Multivector.basis(4, -0.8) + Multivector.basis(5, 0.6)).normalized(),
            ],
            [
                (Multivector.basis(5, 1.0) + Multivector.basis(6, 2.0)).normalized(),
                (Multivector.basis(4, 0.5) - Multivector.basis(6, 0.5)).normalized(),
            ],
        ]
        nested = Multivector()
        for c, o_key in enumerate(outer_roles):
            inner = Multivector()
            for a, i_key in enumerate(inner_roles):
                inner = inner + i_key * vals[c][a]
            nested = nested + o_key * inner

        for c, o_key in enumerate(outer_roles):
            for a, i_key in enumerate(inner_roles):
                rec_two = recover_two_stage(o_key, i_key, nested, inner_grade=2)
                rec_one = recover_grade1(o_key * i_key, nested)
                self.assertAlmostEqual(rec_two.distance_to(vals[c][a]), 0.0, places=13)
                self.assertAlmostEqual(rec_one.distance_to(vals[c][a]), 0.0, places=13)
                # Ensure intermediate stage preserves pure grade-2 inner clause
                clause = back_product(o_key, nested, target_grade=2)
                self.assertAlmostEqual(recover_grade1(i_key, clause).distance_to(vals[c][a]), 0.0, places=13)

        tree = [[Multivector.basis(0), Multivector.basis(1)], vals[0][0], [Multivector.basis(2), Multivector.basis(3)]]
        collapsed = collapse_recursive(tree)
        two_lvl = collapse_two_level(
            [[Multivector.basis(0), Multivector.basis(1)], [vals[0][0]], [Multivector.basis(2), Multivector.basis(3)]],
            normalize_clauses=True,
        )
        self.assertAlmostEqual(collapsed.distance_to(two_lvl), 0.0, places=13)
        self.assertAlmostEqual(collapsed.norm(), 1.0, places=13)

        mid = recover_between(
            Multivector.basis(0) * Multivector.basis(1),
            collapsed,
            Multivector.basis(2) * Multivector.basis(3),
        )
        self.assertAlmostEqual(mid.distance_to(vals[0][0]), 0.0, places=13)


class TestSIVerifier(unittest.TestCase):
    def test_twenty_multistep_equations(self) -> None:
        cases = [
            # 10 Valid multi-step physics equations
            ("P1 + 0.5*rho*v1^2 + rho*g*z1 = P2 + 0.5*rho*v2^2 + rho*g*z2", True, "Full Bernoulli"),
            ("V_s - I*R1 - I*R2 - L_ind*I/t = 0", True, "Kirchhoff KVL"),
            ("m1*v1 + m2*v2 = (m1 + m2)*v", True, "Momentum conservation"),
            ("0.5*m*v^2 + m*g*h + 0.5*k_spring*x^2 = E", True, "Mechanical energy conservation"),
            ("P*V_vol = n*R_gas*T", True, "Ideal gas law"),
            ("Q_dot = h_conv*A_area*(T1 - T2) + k_th*A_area*(T1 - T2)/L + sigma_SB*A_area*(T1^4 - T2^4)", True, "Combined heat transfer"),
            ("1/(mu_0*eps_0) = c^2", True, "EM wave speed identity"),
            ("P + rho*v^2 + mu*v/y = P_t", True, "Fluid momentum flux balance"),
            ("(k_e*q1*q2/r^2)/(G_grav*m1*m2/r^2) = 1", True, "Coulomb/gravity ratio"),
            ("I = I1 + I2 + C_cap*V/t", True, "Kirchhoff KCL with capacitor"),
            # 10 Subtle dimensional hallucinations
            ("P1 + 0.5*rho*v1 + rho*g*z1 = P2 + 0.5*rho*v2^2 + rho*g*z2", False, "Bernoulli missing v^2"),
            ("P1 + 0.5*rho*v1^2 + g*z1 = P2 + 0.5*rho*v2^2 + rho*g*z2", False, "Bernoulli missing rho"),
            ("V_s - I*R1 - R2 = 0", False, "KVL missing I on R2"),
            ("m1*v1 + 0.5*m2*v2^2 = (m1 + m2)*v", False, "Momentum mixed with KE"),
            ("0.5*m*v^2 + m*g*h + 0.5*k_spring*x = E", False, "Spring energy missing x^2"),
            ("P*V_vol = n*R_gas*T^2", False, "Ideal gas T^2 hallucination"),
            ("Q_dot = sigma_SB*A_area*(T1^3 - T2^3)", False, "Stefan-Boltzmann T^3 hallucination"),
            ("mu_0*eps_0 = c^2", False, "EM speed missing reciprocal"),
            ("rho*v*D/nu = Re", False, "Reynolds wrong viscosity"),
            ("Q_dot = k_th*(T1 - T2)/L", False, "Fourier conduction missing area"),
        ]
        for expr, expected, label in cases:
            with self.subTest(case=label):
                res = verify_equation(expr)
                self.assertEqual(res.valid, expected, f"{label}: {res.error}")

    def test_edge_cases_and_overrides(self) -> None:
        self.assertTrue(verify_equation("F = m*a = m*v/t").valid)
        self.assertFalse(verify_equation("F = m*a = m*v").valid)
        self.assertFalse(verify_equation("x^1.5 = y").valid)
        self.assertFalse(verify_equation("x/0 = y").valid)
        self.assertFalse(verify_equation("unknown_sym = 1").valid)
        self.assertFalse(verify_equation("(m*a = F").valid)
        self.assertFalse(verify_equation("V_s - I*R1 = 1").valid)
        self.assertTrue(verify_equation("1 + 2 = 3").valid)
        res = verify_equation("my_flux*A_area = Q_dot", overrides={"my_flux": DimVec((1, 0, -3, 0, 0, 0, 0))})
        self.assertTrue(res.valid, res.error)
        self.assertEqual(res.dims, DimVec((1, 2, -3, 0, 0, 0, 0)))


class TestBPETrie(unittest.TestCase):
    def test_cursor_and_soft_hard_masking(self) -> None:
        trie = BPEPrefixTrie(vocab_size=16, eos_token_id=15)
        trie.insert([1, 2])
        trie.insert([1, 2, 5])
        trie.insert([1, 4, 7])
        trie.insert([3, 8])

        self.assertTrue(trie.contains([1, 2]))
        self.assertFalse(trie.contains([1]))
        self.assertTrue(trie.is_valid_prefix([1, 4]))
        self.assertEqual(trie.allowed_next_tokens(), [1, 3])

        base_logits = [0.5] * 16
        base_logits[1] = 1.0
        base_logits[3] = 2.0

        soft = trie.apply_logit_mask(base_logits, lam=4.5)
        self.assertAlmostEqual(soft[1], 5.5, places=12)
        self.assertAlmostEqual(soft[3], 6.5, places=12)
        self.assertAlmostEqual(soft[0], 0.5, places=12)
        self.assertAlmostEqual(soft[3] - soft[1], 1.0, places=12)

        hard = trie.apply_logit_mask(base_logits, lam=math.inf)
        self.assertAlmostEqual(hard[1], 1.0, places=12)
        self.assertAlmostEqual(hard[3], 2.0, places=12)
        self.assertAlmostEqual(hard[2], HARD_MASK_VALUE, places=3)
        self.assertAlmostEqual(hard[15], HARD_MASK_VALUE, places=3)

        self.assertTrue(trie.advance(1))
        self.assertTrue(trie.advance(2))
        self.assertTrue(trie.is_terminal())
        self.assertEqual(trie.allowed_next_tokens(), [5, 15])
        self.assertEqual(trie.allowed_after_prefix([1, 2]), [5, 15])

        self.assertTrue(trie.advance(15))
        self.assertTrue(trie.is_dead)
        self.assertEqual(trie.allowed_next_tokens(), [])

        trie.reset()
        self.assertFalse(trie.advance(9))
        self.assertTrue(trie.is_dead)

        trie.reset()
        with self.assertRaises(ValueError):
            trie.apply_logit_mask(base_logits, lam=-0.5)

    def test_from_phrases_and_logits_processor(self) -> None:
        vocab = {"kg": 1, "m": 2, "s": 3, "K": 4, "A": 5}

        class DummyTokenizer:
            vocab_size = 10
            eos_token_id = 9

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [vocab[tok] for tok in text.split()]

        tok = DummyTokenizer()
        trie = BPEPrefixTrie.from_phrases(["kg m", "kg s"], tok)
        proc = trie.make_logits_processor(prompt_length=2, lam=math.inf)
        scores = [[0.0] * 10]
        masked = proc([[7, 8, 1]], scores)
        self.assertEqual(masked[0][2], 0.0)
        self.assertEqual(masked[0][3], 0.0)
        self.assertEqual(masked[0][4], HARD_MASK_VALUE)

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_numpy_masking(self) -> None:
        trie = BPEPrefixTrie(vocab_size=8, eos_token_id=7)
        trie.insert([2, 4])
        logits = np.linspace(0.0, 7.0, 8, dtype=np.float64)
        out = trie.apply_logit_mask(logits, lam=math.inf)
        self.assertEqual(out[2], logits[2])
        self.assertEqual(out[0], HARD_MASK_VALUE)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestPyTorchModules(unittest.TestCase):
    def test_cayley_rotor_exact_so_k_and_autograd(self) -> None:
        torch.manual_seed(42)
        rotor = CayleyCliffordRotor(dim=6, init_scale=0.35).double()
        r = rotor.matrix()
        eye = torch.eye(6, dtype=torch.float64)
        orth_err = torch.linalg.matrix_norm(r.T @ r - eye, ord="fro").item()
        det_val = torch.linalg.det(r).item()
        self.assertLess(orth_err, 1e-12)
        self.assertAlmostEqual(det_val, 1.0, places=12)

        x = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
        y = rotor(x)
        x_back = rotor(y, inverse=True)
        self.assertLess(torch.max(torch.abs(x_back - x)).item(), 1e-12)
        self.assertLess(
            torch.max(torch.abs(torch.linalg.vector_norm(y, dim=-1) - torch.linalg.vector_norm(x, dim=-1))).item(),
            1e-12,
        )

        # Autograd finite-difference verification of rotor skew parameters
        target = torch.randn(4, 6, dtype=torch.float64)
        loss = torch.sum((rotor(x) - target) ** 2)
        loss.backward()
        grad_ana = rotor.skew_params.grad.clone()

        eps = 1e-6
        i, j = 1, 4
        with torch.no_grad():
            rotor.skew_params[i, j] += eps
            lp = torch.sum((rotor(x.detach()) - target) ** 2).item()
            rotor.skew_params[i, j] -= 2.0 * eps
            lm = torch.sum((rotor(x.detach()) - target) ** 2).item()
            rotor.skew_params[i, j] += eps
        grad_fd = (lp - lm) / (2.0 * eps)
        self.assertAlmostEqual(grad_ana[i, j].item(), grad_fd, places=6)

    def test_recursive_orthogonal_subspace_module_f32_and_coupling(self) -> None:
        torch.manual_seed(7)
        d_model, num_roles, subspace_dim = 16, 3, 2
        total_rank = num_roles * subspace_dim
        q, _ = torch.linalg.qr(torch.randn(d_model, total_rank), mode="reduced")

        mod = RecursiveOrthogonalSubspaceModule(
            d_model=d_model,
            num_roles=num_roles,
            subspace_dim=subspace_dim,
            dictionary_basis=q,
            learnable_basis=False,
            coupling_lambda=2.0,
        )
        with torch.no_grad():
            mod.rotor.skew_params.normal_(0.0, 0.25)

        orth_err = mod.orthogonality_error().item()
        self.assertLess(orth_err, 1e-6)

        x = torch.randn(5, d_model)
        role_mask = torch.tensor([1.0, 0.0, 1.0]).expand(5, -1)

        # Hard coupling zeros inactive role coefficients while preserving orthogonal residual
        out_hard, diag_hard = mod(x, active_role_mask=role_mask, hard=True, return_diagnostics=True)
        gated_roles = diag_hard["gated_coeffs"].reshape(5, num_roles, subspace_dim)
        self.assertLess(torch.max(torch.abs(gated_roles[:, 1, :])).item(), 1e-6)
        self.assertAlmostEqual(
            torch.max(torch.abs(gated_roles[:, 0, :] - diag_hard["coeffs"].reshape(5, num_roles, subspace_dim)[:, 0, :])).item(),
            0.0,
            places=6,
        )

        # Soft coupling attenuates inactive role by exactly exp(-lambda)
        out_soft, diag_soft = mod(x, active_role_mask=role_mask, coupling_lambda=2.0, hard=False, return_diagnostics=True)
        self.assertEqual(out_soft.shape, x.shape)
        self.assertEqual(out_hard.shape, x.shape)
        soft_roles = diag_soft["gated_coeffs"].reshape(5, num_roles, subspace_dim)
        raw_roles = diag_soft["coeffs"].reshape(5, num_roles, subspace_dim)
        self.assertLess(torch.max(torch.abs(soft_roles[:, 1, :] - math.exp(-2.0) * raw_roles[:, 1, :])).item(), 1e-6)

        # Backward pass through rotor and learned basis
        learned_mod = RecursiveOrthogonalSubspaceModule(
            d_model=d_model,
            num_roles=num_roles,
            subspace_dim=subspace_dim,
            learnable_basis=True,
        )
        y = learned_mod(x, active_role_mask=role_mask, coupling_lambda=1.5)
        loss = y.pow(2).mean() + 0.1 * learned_mod.orthogonality_loss()
        loss.backward()
        self.assertIsNotNone(learned_mod.basis.grad)
        self.assertIsNotNone(learned_mod.rotor.skew_params.grad)

        # Static logit projection helper
        logits = torch.tensor([1.0, 2.0, 3.0, 4.0])
        allowed = torch.tensor([True, False, True, False])
        hard_logits = RecursiveOrthogonalSubspaceModule.project_logits(logits, allowed, lam=math.inf)
        self.assertEqual(hard_logits[0].item(), 1.0)
        self.assertEqual(hard_logits[1].item(), HARD_MASK_VALUE)
        soft_logits = RecursiveOrthogonalSubspaceModule.project_logits(logits, allowed, lam=3.0)
        self.assertAlmostEqual(soft_logits[0].item(), 4.0, places=6)
        self.assertAlmostEqual(soft_logits[1].item(), 2.0, places=6)

    def test_trie_torch_tensor_masking(self) -> None:
        trie = BPEPrefixTrie(vocab_size=8, eos_token_id=7)
        trie.insert([1, 3])
        logits = torch.arange(8, dtype=torch.float32, requires_grad=True)
        soft = trie.apply_logit_mask(logits, lam=2.5)
        self.assertAlmostEqual(soft[1].item(), 3.5, places=6)
        self.assertAlmostEqual(soft[0].item(), 0.0, places=6)
        soft.sum().backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.allclose(logits.grad, torch.ones_like(logits)))


if __name__ == "__main__":
    unittest.main()
