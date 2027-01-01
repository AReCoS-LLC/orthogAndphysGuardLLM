# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""First-principles unit tests for Module C2 Gain-Scheduled Kalman Memory Governor."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from orthog_physguard import (
    GainScheduledKalmanMemoryGovernor,
    GovernorConfig,
    GovernorStepInfo,
)
from orthog_physguard.memory_governor import _chi2_threshold_wilson_hilferty


def test_c2_chi2_quantiles_exact_d1_d2_and_accurate_d4():
    """Verify chi^2_{1, 0.995} == z_{alpha/2}^2 = 7.8794, chi^2_{2, 0.995} == -2 ln(0.005), and d=4."""
    q1 = _chi2_threshold_wilson_hilferty(1, 0.005)
    q2 = _chi2_threshold_wilson_hilferty(2, 0.005)
    q4 = _chi2_threshold_wilson_hilferty(4, 0.005)
    assert abs(q1 - 7.8794385766) < 1e-4, f"d=1 chi2 quantile wrong: {q1}"
    assert abs(q2 - (-2.0 * math.log(0.005))) < 1e-10, f"d=2 chi2 quantile wrong: {q2}"
    assert abs(q4 - 14.860259) < 0.10, f"d=4 chi2 quantile drifted: {q4}"
    with pytest.raises(ValueError):
        _chi2_threshold_wilson_hilferty(4, 0.6)


def test_c2_exact_zero_drift_and_exact_prior_diffusion_on_gated_steps():
    """Isolated spikes must produce 0.0 state drift AND exact P_t = P_{t-1} + Q_nom diffusion."""
    cfg = GovernorConfig(dim=4, sigma_verified=0.05, sigma_unverified=0.35, q_nominal=1e-4, k_confirm=3)
    gov = GainScheduledKalmanMemoryGovernor(cfg)
    true_x = np.array([12.0, 4.5, 2.2, 3.8], dtype=np.float64)
    for _ in range(10):
        gov.step(true_x, verified=True)
    x_before = gov.x.copy()
    P_before = gov.P.copy()

    n_rej = 25
    rng = np.random.default_rng(42)
    for _ in range(n_rej):
        # Divergent 10-sigma spikes so candidate count stays at 1
        direction = rng.normal(0.0, 1.0, size=4)
        direction /= np.linalg.norm(direction)
        spike = true_x + 12.0 * direction
        after, info = gov.step(spike, verified=False)
        assert isinstance(info, GovernorStepInfo)
        assert info.action == "gated_outlier"
        assert np.allclose(after, x_before, atol=1e-12)

    expected_P = P_before + n_rej * gov.Q_nom
    assert np.allclose(gov.P, expected_P, atol=1e-12), "Gated steps must propagate P_t = P_{t-1} + Q_nom"


def test_c2_verified_shift_tracks_in_one_step():
    """A C1-verified regime shift must lock onto the new state immediately in 1 step."""
    cfg = GovernorConfig(dim=4, sigma_verified=0.05, sigma_unverified=0.35)
    gov = GainScheduledKalmanMemoryGovernor(cfg)
    x_old = np.array([10.0, 3.0, 1.5, 4.0])
    for _ in range(15):
        gov.step(x_old, verified=True)
    x_new = np.array([16.0, 5.0, 2.8, 3.1])
    est, info = gov.step(x_new, verified=True)
    assert info.action == "verified_shift"
    assert np.linalg.norm(est - x_new) < 0.05


def test_c2_unverified_persistent_shift_confirms_and_k_confirm_law():
    """Verify exact k_confirm >= m + 1 law on 2-shot identical hallucination burst."""
    x_old = np.array([10.0, 3.0, 1.5, 4.0])
    x_bad = np.array([15.0, 6.0, 3.5, 2.5])

    # k_confirm = 2 confirms a 2-shot identical burst
    gov2 = GainScheduledKalmanMemoryGovernor(GovernorConfig(dim=4, k_confirm=2))
    for _ in range(15):
        gov2.step(x_old, verified=True)
    _, info2_1 = gov2.step(x_bad, verified=False)
    _, info2_2 = gov2.step(x_bad, verified=False)
    assert info2_1.action == "gated_outlier"
    assert info2_2.action == "confirmed_shift"

    # k_confirm = 3 rejects the 2-shot burst 100% with 0.0 drift
    gov3 = GainScheduledKalmanMemoryGovernor(GovernorConfig(dim=4, k_confirm=3))
    for _ in range(15):
        gov3.step(x_old, verified=True)
    before3 = gov3.x.copy()
    _, info3_1 = gov3.step(x_bad, verified=False)
    est3_2, info3_2 = gov3.step(x_bad, verified=False)
    assert info3_1.action == "gated_outlier"
    assert info3_2.action == "gated_outlier"
    assert np.allclose(est3_2, before3, atol=1e-12)


def test_c2_candidate_ttl_expiry():
    """An unconfirmed out-of-gate candidate must clear after cand_ttl in-gate turns."""
    cfg = GovernorConfig(dim=4, k_confirm=3, cand_ttl=3)
    gov = GainScheduledKalmanMemoryGovernor(cfg)
    x0 = np.array([1.0, 2.0, 3.0, 4.0])
    for _ in range(10):
        gov.step(x0, verified=True)
    _, info_spk = gov.step(x0 + 8.0, verified=False)
    assert info_spk.cand_count == 1
    for step_i in range(1, cfg.cand_ttl + 1):
        _, info_in = gov.step(x0, verified=False)
        if step_i < cfg.cand_ttl:
            assert info_in.cand_count == 1
        else:
            assert info_in.cand_count == 0


def test_c2_cusum_fires_on_sustained_shift_and_high_arl0_under_h0():
    """Calibrated Crosier MCUSUM must fire on a sustained 2-sigma shift and have rare false alarms under H0."""
    cfg = GovernorConfig(dim=4, sigma_verified=0.05, sigma_unverified=0.35)
    gov = GainScheduledKalmanMemoryGovernor(cfg)
    rng = np.random.default_rng(2026)
    x0 = np.zeros(4)
    for _ in range(20):
        gov.step(x0, verified=True)

    # Under stationary H0 over 2000 unverified turns: expect <= 3 false alarms (empirical ARL_0 >> 500)
    false_alarms = 0
    for _ in range(2000):
        _, info = gov.step(x0 + rng.normal(0.0, cfg.sigma_unverified, size=4), verified=False)
        if info.action == "cusum_shift":
            false_alarms += 1
    assert false_alarms <= 3, f"CUSUM false-alarm rate too high under H0: {false_alarms}/2000"

    # Under a sustained in-gate 2.2-sigma shift along e_0: must trigger cusum_shift within 15 turns
    gov_shift = GainScheduledKalmanMemoryGovernor(cfg)
    for _ in range(20):
        gov_shift.step(x0, verified=True)
    shift_target = np.array([2.2 * cfg.sigma_unverified, 0.0, 0.0, 0.0])
    fired = False
    for _ in range(15):
        _, info = gov_shift.step(shift_target, verified=False)
        if info.action == "cusum_shift":
            fired = True
            break
    assert fired, "CUSUM failed to trigger on sustained 2.2-sigma in-gate shift"


def test_c2_joseph_matches_information_form_exact():
    """Joseph-form covariance update must match exact information form (P^-1 + R^-1)^-1 to 1e-10."""
    cfg = GovernorConfig(dim=4, sigma_verified=0.05, sigma_unverified=0.35)
    gov = GainScheduledKalmanMemoryGovernor(cfg)
    gov.step(np.zeros(4), verified=False)
    P_pred = gov.P + gov.Q_nom
    _, P_joseph = gov._joseph_update(P_pred, gov.R_ver, np.ones(4))
    P_info = np.linalg.inv(np.linalg.inv(P_pred) + np.linalg.inv(gov.R_ver))
    assert np.allclose(P_joseph, P_info, atol=1e-10), "Joseph form diverged from exact information form"
    assert np.allclose(P_joseph, P_joseph.T, atol=1e-12)
    assert float(np.min(np.linalg.eigvalsh(P_joseph))) > 0.0
