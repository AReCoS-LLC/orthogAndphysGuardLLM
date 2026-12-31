# Pre-Registration: Module C2 (`Run C2-1`) — Gain-Scheduled Luenberger / Subspace Kalman Slow Memory Governor

- **Status:** LOCKED BEFORE RUNNING BENCHMARK (`2026-12-30`, STRICT LOCAL IP HOLD — ZERO `git push`)
- **Module:** `python/orthog_physguard/memory_governor.py` (`GainScheduledKalmanMemoryGovernor`)
- **Evaluation Budget:** `n = 20` independent seeds (`s201..s220`), `T = 180` turns per trajectory, `d = 4` physical/engineering state dimensions (scaled HVAC/thermal plant & spec state: supply temp, suction pressure, valve Cv, COP).

---

## 1. First-Principles Control Formulation (Zero Patches)

1. **Exact Joseph-Form Kalman State Estimator:** Maintains posterior $(\hat{x}_t, P_t)$ with $P_t = P_t^\top \succ 0$ guaranteed by Joseph-form covariance update $P_t = (I - K_t) P_{t|t-1} (I - K_t)^\top + K_t R_t K_t^\top$.
2. **`C1`-Aware Measurement Covariance:**
   - Verified observation (`verified=True`, certified by `Module C1` `Orthog-PhysGuard`): $R_t = \sigma_{\text{ver}}^2 I$ ($\sigma_{\text{ver}} \ll \sigma_{\text{unv}}$). If $d_t^2 > \tau_{\text{ver}}$, immediately inflates $P_{t|t-1} \leftarrow P_{t|t-1} + \frac{1}{d}\|\nu_t\|^2 I$ to track verified regime shifts in 1 step.
   - Unverified LLM text observation (`verified=False`): $R_t = \sigma_{\text{unv}}^2 I$.
3. **Exact $\chi^2_d$ Mahalanobis Innovation Gate:** Computes $d_t^2 = \nu_t^\top S_t^{-1} \nu_t$ where $S_t = P_{t|t-1} + R_t$. Any unverified observation with $d_t^2 > \tau_{\chi^2}$ ($\chi^2_{d, 1-\alpha}$) is gated out of the state estimate (zero 1-shot spike corruption).
4. **Two-Channel Persistent Regime-Shift Adaptation (Zero Lag Lock-In):**
   - *Large Jump Shifts (Out-of-Gate Coherent Cluster Test):* Buffers out-of-gate candidate cluster $(\bar{y}_{\text{cand}}, c_{\text{cand}})$. Divergent random hallucinations fail mutual consistency $\|y_t - \bar{y}_{\text{cand}}\|^2 / \sigma_{\text{unv}}^2 \le \tau_{\text{cluster}}$ and decay away; $k_{\text{confirm}} = 2$ mutually consistent out-of-gate observations trigger covariance inflation $P_{t|t-1} \leftarrow P_{t|t-1} + \frac{1}{d}\|\bar{y}_{\text{cand}} - \hat{x}_{t-1}\|^2 I$ and assimilate $\bar{y}_{\text{cand}}$ with effective variance $\sigma_{\text{unv}}^2 / c_{\text{cand}}$.
   - *Moderate Sustained Drifts (In-Gate Vector CUSUM):* Accumulates directional whitened innovations $z_t = S_t^{-1/2} \nu_t$ with drift allowance $k_{\text{drift}}$; crossing $h_{\text{cusum}}$ inflates $P_{t|t-1}$ cleanly to track gradual/moderate shifts.

---

## 2. Seven Non-Strawman Baselines

1. `one_shot_overwrite` — Naive memory overwrite on every turn.
2. `fixed_ema` — Fixed exponential moving average ($\alpha = 0.25$).
3. `rolling_huber_median` — Strong robust statistics baseline: sliding window $W = 5$ coordinate-wise IRLS Huber M-estimator initialized at the median.
4. `mad_trimmed_median` — Strong robust statistics baseline: sliding window $W = 7$ MAD-gated trimmed median.
5. `recency_rag_majority` — Production memory baseline: recency-weighted consensus cluster / majority vote over sliding window $W = 7$.
6. `c1_aware_huber_median` — **Adversarial fair upgrade:** identical $W = 5$ Huber M-estimator that ALSO receives `C1` verified flags (resets stale window on verified shift + weights verified samples $25\times$).
7. `c1_aware_recency_rag` — **Adversarial fair upgrade:** identical $W = 7$ recency RAG that ALSO receives `C1` verified flags ($25\times$ authority + verified shift reset).

---

## 3. Six Test Regimes (3 Core + 3 Adversarial Stress / Breakdown Tests) & Hard Kill Criterion

1. **Regime A (`spike_rejection` — Core):** Steady state + $15\%$ 1-shot adversarial/hallucination spikes ($5\sigma$–$15\sigma$) + unverified noise.
2. **Regime B (`unverified_regime_shifts` — Core):** $4$ genuine persistent unverified setpoint shifts ($4.5\sigma$–$9.5\sigma$) + $10\%$ 1-shot adversarial spikes (pure unverified test — tests Kalman+CUSUM/cluster math with ZERO `C1` flag advantage!).
3. **Regime C (`mixed_c1_verified` — Core):** $20\%$ `C1`-verified + $80\%$ unverified turns, $12\%$ 1-shot spikes, $4$ persistent regime shifts (half verified, half unverified).
4. **Regime D (`adversarial_misspecified` — Adversarial Stress):** $1.7\times$ misspecified unverified noise variance + moderate $2.2\sigma$ in-gate shifts (directly stress-testing CUSUM adaptation) + $12\%$ 1-shot spikes + $10\%$ `C1`-verified turns.
5. **Regime E (`correlated_2shot_hallucination` — Breakdown Boundary Test):** LLM repeats the exact same wrong hallucinated value $2$ turns in a row (`6%` burst rate, $5\sigma$–$12\sigma$); explicitly compares `k_confirm = 2` vs. `k_confirm = 3` vs. `c1_aware_rag` / `c1_aware_huber` to expose the exact $k_{\text{confirm}}$-vs.-lag tradeoff honestly.
6. **Regime F (`severe_3x_misspecified_and_ramp_drift` — Breakdown Boundary Test):** $3.0\times$ unknown unverified noise misspecification (`obs_sigma_unv = 3.0 * SIGMA_UNV`) + continuous linear ramp drift ($0.045$/turn) + $10\%$ spikes + $10\%$ `C1`-verified turns, testing robustness when the filter's noise model is severely wrong.

### Locked Kill Criterion (`n = 20` Seeds, Two-Sided Paired `t` & Exact Permutation)
- **Primary Metric:** `pareto_loss = trajectory_rmse + 0.5 * mean_spike_drift` (lower is strictly better; jointly penalizes steady/shift tracking error AND 1-shot spike contamination).
- **PASS Bar:** `c2_kalman_governor` MUST beat BOTH `rolling_huber_median` AND `recency_rag_majority` on `pareto_loss` across **all 3 regimes** at **`p < 0.01`** (and must ALSO beat `c1_aware_huber_median` and `c1_aware_recency_rag` in Regime C, or we explicitly flag any advantage as coming only from the `C1` flag!).
- **KILL:** If `c2_kalman_governor` fails to beat either `rolling_huber_median` or `recency_rag_majority` at `p < 0.01` on any regime, report `FALSIFIED` honestly and park Module C2!
