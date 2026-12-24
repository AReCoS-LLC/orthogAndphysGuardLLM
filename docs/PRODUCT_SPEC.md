# Orthog-PhysGuard LLM — Product Specification, Guarantees & Limitations

**Version:** `0.2.0`  
**Owner:** AReCoS LLC (`info@arecos.net` · [https://arecos.net](https://arecos.net))

---

## 1. Product Definition

**Orthog-PhysGuard** is a **general-purpose, domain-agnostic orthogonal-subspace and physical-invariant guardrail engine that helps existing Large Language Models (LLMs) produce dependable scientific and engineering calculations** across any discipline governed by SI dimensions and physical laws (Mechanics, Fluids, Electromagnetism, Control, Chemical Process, Structural, Energy, Thermal). Heat Transfer / HVAC-R (`thermo_hvac`) is shipped as the first complete worked reference domain package; custom domain packages can be registered via the `DomainPackage` plugin API. It does not replace the base LLM; it sits around or inside an LLM workflow across two supported deployment paths:

1. **Post-Generation Verification & Correction Loop (Hosted or Local LLMs):** Accepts an LLM's proposed equation, explicit variable/assumption registry, equipment context, and tolerances, runs four separated verification stages (`syntax`, `dimensions`, `numerical`, `physical_constraints`), returns structured actionable feedback to the LLM, rechecks revisions up to `max_retries`, and preserves explicit `UNRESOLVED` findings when correction fails.
2. **Generation-Time Orthogonal Constraints (Local / Open-Weight Models with Logit or Layer Access):** Provides a C++17 / Python multi-token `BPEPrefixTrie` (with safe invalid-prefix EOS termination) and drop-in PyTorch `RecursiveOrthogonalSubspaceModule` (`SO(K)` Cayley rotor + multi-role orthogonal basis) to preserve role–filler assignments and restrict token logits to dimensionally valid subspaces.

---

## 2. Documented API Contract

### Inputs (`verify_engineering_answer(...)`)
- `equation: str` — Algebraic equation (arithmetic, rational/fractional powers, scientific notation, `sqrt`, `cbrt`, `abs`, `ln`, `log`, `log10`, `exp`, `sin`, `cos`, `tan`, `min`, `max`, nested parentheses, chained `=`).
- `variables` or `context: EngineeringContext` — Explicit variable definitions (`unit`, optional `value`, `description`, `reference_convention` = `absolute | gauge | difference`, `min_si`, `max_si`, local `p_atm_pa`). **Undefined symbols are never silently guessed.**
- `assumptions: Mapping[str, Any]` — Explicit physical modeling assumptions (`regime="steady_state"|"transient"`, `adiabatic_shell`, `flow_arrangement`, `single_phase`, `constant_cp`, `refrigerant`).
- `equipment: EquipmentContext` & `state_points: Mapping[str, StatePointSpec]` — Equipment type, control volume, boundary conditions, and optional refrigerant state points for CoolProp verification.
- `rel_tol: float = 1e-3`, `abs_tol: float = 1e-9` — Exposed numerical comparison tolerances.
- `timeout_ms: Optional[float]` — Cooperative parsing/verification timeout budget.

### Outputs (`VerificationReport` — JSON & Markdown)
- **Overall `status`:** `VERIFIED` | `DIMENSIONALLY_CONSISTENT_UNVERIFIED` | `ERROR_DETECTED` | `MISSING_DEFINITIONS` | `UNSUPPORTED_EXPRESSION` | `TIMEOUT`.
- **Separated 4-Stage Results (`report.checks`):**
  - `syntax`: `passed | failed | unverified`
  - `dimensions`: `passed | failed | unverified` (exact rational 7D SI + unit scales + affine temperature + gauge pressure)
  - `numerical`: `passed | failed | unverified` (independent SI recomputation + exposed tolerances)
  - `physical_constraints`: `passed | failed | unverified` (`thermo_hvac` laws + optional CoolProp refrigerant properties)
- **Diagnostic Lists:** `satisfied_constraints`, `detected_errors`, `unverified_aspects`, `missing_variables`, `missing_context`, `active_assumptions`, `rules_applied`, `coolprop_properties`, `explanation`, `llm_feedback`, and `latency_ms`.

---

## 3. Exact Mathematical & Physical Guarantees

1. **Exact Sparse `Cl(N,0)` Role–Filler Recovery:** For $K$ mutually orthogonal grade-1 role axes $\{e_0,\dots,e_{K-1}\}$ and filler vectors in an orthogonal $D$-dimensional subspace ($N_{\min} = K + D$ axes), sparse grade-1 back-product $\langle e_r^\dagger S \rangle_1$ recovers filler $v_r$ with **zero algebraic crosstalk** (`0.00e+00` L2 error across $K = 2\dots 64$) in $O(K \cdot D)$ active blades (vs. $O(K^L D)$ dense storage for depth-$L$ Tensor Product Representations).
2. **Exact Cayley `SO(K)` Rotation:** `CayleyCliffordRotor` constructs $R(A) = (I - A)(I + A)^{-1}$ for skew-symmetric $A = -A^\top$, guaranteeing $R^\top R = I$ ($\|R^\top R - I\|_F < 2 \times 10^{-14}$ in `float64`, $< 4 \times 10^{-6}$ in `float32`) and $\det R = +1$ unconditionally without singular matrix exponential overflow.
3. **Exact Rational 7D SI Arithmetic:** Uses exact `fractions.Fraction` exponents over `[M, L, T, Theta, I, N, J]` so fractional powers (`Re^0.8 * Pr^0.4`, `sqrt`, `cbrt`) incur zero floating-point rounding drift.
4. **Safe Invalid-Prefix Termination:** Under hard BPE prefix-trie masking, dead/invalid prefixes route strictly to `eos_token_id` (or raise `InvalidPrefixError` if configured / if no EOS token exists) rather than emitting arbitrary `argmax(-1e9) == token 0` garbage.

---

## 4. Honest Limitations & Explicit Boundaries

1. **Natural-Language-to-Structure Mapping Is Not Free:** Orthogonality preserves and recovers a *correctly encoded* structure; mapping an unstructured engineering prompt into variable definitions, units, and assumptions still requires careful extraction or user confirmation. That is why Orthog-PhysGuard **refuses to guess undefined variables** (`MISSING_DEFINITIONS`) and **explicitly surfaces `missing_context` and `unverified_aspects`**.
2. **Dimensional Consistency $\neq$ Full Physical Truth:** An equation like `Q_dot = 1.7 * h_conv * A_area * (T1 - T2)` is dimensionally consistent (`W == W`), so dimensional analysis alone cannot verify arbitrary dimensionless coefficients or unstated modeling assumptions (`uniform h_conv`, `steady_state`, `single_phase`). Orthog-PhysGuard explicitly labels such outputs `DIMENSIONALLY_CONSISTENT_UNVERIFIED` instead of `VERIFIED`.
3. **Orthogonality Sensitivity:** If learned role embeddings deviate from mutual orthogonality by $\epsilon$, recovery error scales linearly as $O(\epsilon)$ (verified empirically in `benchmarks/algebraic_capacity_and_binding_benchmark.py`).
4. **Supported Math Scope:** Covers algebraic equations, rational powers, and elementary functions; differential equations, integrals, PDEs, and symbolic matrix calculus return explicit `UNSUPPORTED_EXPRESSION` rather than silent pass-through.
5. **Property & Domain Scope:** The first maintained domain package covers Thermodynamics, Heat Transfer, and HVAC-R (`thermo_hvac`), with optional CoolProp refrigerant checks (`pip install CoolProp`). Other engineering domains require authoring or licensing domain packages.

---

## 5. Positioning Against Related Work

- **Structured Decoding Engines (e.g., XGrammar):** Constrained-decoding engines such as XGrammar intervene during generation to enforce context-free grammars (JSON/regex/syntax). Orthog-PhysGuard complements output-grammar decoding by adding **(a)** internal orthogonal role–filler representation (`Cl(N,0)` / `SO(K)` Cayley rotors) that improves generalization even with external decoding/verification disabled, and **(b)** exact rational 7D SI + unit-scale + thermodynamic/CoolProp physical verification. As measured in `benchmarks/hvac_comprehensive_benchmark.py`, grammar-only constraints on held-out HVAC-R units achieved 50.0% (DistilGPT-2) and 33.3% (GPT-2) exact unit accuracy, whereas dimensionally-filtered Orthog-PhysGuard lifted both to 100.0%.
- **Orthogonal Role–Filler Binding & VSA Literature (HRR, MAP, TPR, and ICML 2026 *Recursive Binding on a Budget*):** Classical Vector Symbolic Architectures (HRR circular convolution, MAP Hadamard binding) suffer $O(\sqrt{K/d})$ crosstalk noise at matched float budgets; dense Tensor Product Representations (TPR) suffer exponential $O(K^L D)$ memory blow-up across nesting depth $L$. Recent ICML 2026 work (*Recursive Binding on a Budget*) also studies orthogonal/Clifford role–filler binding. Orthog-PhysGuard's specific engineering focus is integrating sparse Euclidean `Cl(N,0)` grade-1/2-stage recovery and `SO(K)` Cayley subspace layers into an end-to-end engineering LLM verification workflow with exact rational SI dimensions, HVAC-R physical laws, and CoolProp validation. Direct head-to-head benchmarking against ICML 2026's published reference implementation is tracked on our research roadmap.

---

## 6. Roadmap

- **v0.2 (Current):** 4-stage unified verification API, `EngineeringContext` variable/assumption registry, gauge/absolute pressure & affine temperature conventions, `thermo_hvac` package (steady/transient, compressor, HX, Carnot), optional CoolProp bridge, bounded retry loop, 4-way & component ablation benchmarks, evaluation kit.
- **v0.3 (Next):** Additional maintained domain packages (Fluid Systems / Pumps & Piping, Structural Mechanics, Power Electronics), interactive browser WASM/API bridge, and direct head-to-head benchmark against published ICML 2026 recursive binding baselines.
- **v0.4:** Native vLLM / llama.cpp / TensorRT-LLM logit-processor bindings and multi-equation system-level cycle solvers.
