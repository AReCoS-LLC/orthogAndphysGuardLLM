# Orthog-PhysGuard LLM (`orthogAndphysGuardLLM`)

**General-purpose orthogonal-subspace and exact 7D SI physical-invariant guardrail engine for Large Language Models — across any science or engineering discipline (Mechanics, Fluids, Electromagnetism, Control, Chemical Process, Structural, Energy, Thermal).**

*Heat Transfer / HVAC-R (`thermo_hvac`) is shipped as the first complete reference domain package and worked example; the core engine and `DomainPackage` plugin API are completely domain-agnostic.*

Developed by **Ahmed Hussein — [AReCoS LLC](https://arecos.net)** (`info@arecos.net`).

[![CI](https://github.com/AReCoS-LLC/orthogAndphysGuardLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/AReCoS-LLC/orthogAndphysGuardLLM/actions/workflows/ci.yml)
[![Dual License: AGPL-3.0 OR Commercial](https://img.shields.io/badge/license-AGPL--3.0%20OR%20Commercial-1F4E9E.svg)](COMMERCIAL_LICENSE.md)
[![Interactive Demo & Docs](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-0F766E.svg)](https://arecos-llc.github.io/orthogAndphysGuardLLM/)
[![Product Spec](https://img.shields.io/badge/Docs-Product%20Spec-14212A.svg)](docs/PRODUCT_SPEC.md)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](CMakeLists.txt)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](pyproject.toml)

---

## Concrete Example (Worked Domain: Heat Transfer): LLM Proposes → PhysGuard Checks → LLM Revises → PhysGuard Rechecks

**Variable definitions:** `Q_dot [W]` (heat transfer rate), `h_conv [W/(m²·K)]` (convective heat transfer coefficient), `A_area [m²]` (surface area), `T1, T2 [K]` (surface & fluid temperatures).

| Step | Actor | Content / Result |
| :---: | :--- | :--- |
| **1** | **LLM proposes** | `Q_dot = h_conv*(T1 − T2)` |
| **2** | **PhysGuard checks** | **Dimensional mismatch: expected W, received W/m²** *(missing factor `m² [L²]`)* |
| **3** | **LLM revises** | `Q_dot = h_conv*A_area*(T1 − T2)` *(adds missing surface area)* |
| **4** | **PhysGuard rechecks** | **Dimensionally consistent.** *(Passes all 4 stages when operating values are provided)* |

> **Honest boundary:** Dimensional consistency does **not** verify every physical assumption (such as uniform `h_conv`, steady state, negligible radiation, or operating-point limits). When numeric values or physical proofs are absent—or when an arbitrary dimensionless factor like `1.7 * h_conv * A_area * (T1 - T2)` appears—Orthog-PhysGuard explicitly returns `DIMENSIONALLY_CONSISTENT_UNVERIFIED` and lists every unverified aspect rather than falsely claiming full verification.

---

## What's New: One Orthogonal Backbone Across Both Layers (Domain-Agnostic)

Orthog-PhysGuard applies **one shared mathematical principle — exact orthogonality — across both the internal representation of an LLM and the external physical verification of its output**, for **any** field governed by SI dimensions and conservation laws:

1. **Inside the Model (Algebraic Layer):** Euclidean Clifford `Cl(N,0)` sparse blades and Cayley `SO(K)` orthogonal subspaces keep multi-clause role–variable–unit bindings strictly crosstalk-free (`0.00e+00` L2 error across `K=2..64` vs. `7.95` HRR / `8.08` MAP VSA) and lift generalization to **unfamiliar variable names from `68.6%` to `100.0%`** even when the external verifier is **disabled**.
2. **Around the Model (Physical Layer):** The 7 SI base dimensions `[M, L, T, Θ, I, N, J]` act as an exact rational orthogonal basis covering **all physical sciences and engineering**, paired with a pluggable `DomainPackage` interface (with `thermo_hvac` provided as the first worked example) and either a bounded retry loop (hosted LLMs) or a dimensionally-filtered BPE prefix trie (local models).

| Approach | Internal Orthogonal Representation | Generation-Time Decoding | 7D Rational SI + Scales / Conventions | Pluggable Domain Laws & Retry Loop |
| :--- | :---: | :---: | :---: | :---: |
| **Grammar Decoders** *(e.g. XGrammar)* | No | Syntax / CFG only | No | No |
| **Unit Libraries** *(e.g. Pint / SymPy)* | No | No | Partial (post-hoc) | No LLM loop |
| **Abstract Binding Papers** *(VSA / ICML'26)* | Research algebra | No | No | No |
| **Orthog-PhysGuard (AReCoS LLC)** | **Yes (`Cl(N,0)` + `SO(K)`)** | **Yes (BPE Prefix Trie)** | **Yes (exact 7D SI + gauge/affine)** | **Yes (any custom `DomainPackage`)** |

---

## What It Does (Two Deployment Paths)

1. **Post-Generation Verification & Correction Loop (Hosted or Local LLMs):**
   - One stable API (`verify_engineering_answer(...)` + `EngineeringContext`) separating four explicit check stages: **`syntax`**, **`dimensions`**, **`numerical`** (with exposed `rel_tol` / `abs_tol`), and **`physical_constraints`** (each reported as `passed`, `failed`, or `unverified`).
   - Exact rational 7D SI dimensions (`Re^0.8 * Pr^0.4`, `sqrt`, `cbrt`, `ln`, `exp`, scientific notation), unit conversions, **unit-scale mismatch detection** (`kW` vs `W`), **affine temperature checks** (`degC^4` caught; `degC - degC` allowed), and **gauge vs. absolute pressure conventions** (`psig/psig` caught; `psig - psig` allowed).
   - **Pluggable domain packages (`DomainPackage` API — first reference example: `thermo_hvac`):** works out of the box on *any* SI physics/engineering equation (Mechanics, Fluids, EM, Control, Structural, Chemical, Thermal) with arbitrary user-defined symbols; ships `thermo_hvac` (mass/energy balances, steady vs. transient storage, compressor efficiency, Carnot ceilings, HX LMTD/pinch/crossflow `F`, optional `CoolProp`) as the first worked reference package.
   - **Bounded closed-loop correction (`EngineeringVerificationLoop`):** feeds specific errors back to OpenAI/Gemini/Claude/local LLMs, caps retries (`max_retries`) and wall-clock time (`timeout_s`), and preserves explicit `UNRESOLVED` findings when correction fails.
   - **Zero silent guessing:** undefined symbols return `MISSING_DEFINITIONS`; calculus/unsupported syntax returns `UNSUPPORTED_EXPRESSION`.
2. **Generation-Time Constraints & Orthogonal Subspace Layers (Local / Open-Weight Models):**
   - C++17 & Python `BPEPrefixTrie` with **safe invalid-prefix EOS termination** (never emits arbitrary `argmax(-1e9) == token 0`).
   - Euclidean Clifford `Cl(N,0)` sparse role–filler recovery and drop-in PyTorch `RecursiveOrthogonalSubspaceModule` (`SO(K)` Cayley rotor + validated multi-role masks).

---

## Reproducible Benchmarks & Ablations

All results below are generated directly from runnable scripts in [`benchmarks/`](benchmarks/) with pre-specified ground-truth answers, saved raw JSON reports in `benchmarks/results/`, and software/model manifests.

### 1. 24-Case HVAC-R & Heat-Transfer 4-Way Comparison (incl. CoolProp & Unfamiliar Symbols)
Run: `python benchmarks/hvac_comprehensive_benchmark.py`

| Method | Missed Errors | False Rejections | Corrected | Unresolved | Latency / Case |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. LLM Alone (unverified)** | 15 / 15 | 0 | 0 | 0 | 0.00 ms |
| **2. Basic Dimensional Checker (integer SI)** | 9 / 15 | 2 | 0 | 0 | 0.42 ms |
| **3. Grammar Constraints Only (syntax/tokens)** | 13 / 15 | 0 | 0 | 0 | 0.33 ms |
| **4. Complete Orthog-PhysGuard (`v0.2` + CoolProp)** | **0 / 15** | **0** | **8 / 15** | **7 / 15** | **2.19 ms** *(390 KB peak)* |

**Component Ablation (24 cases):**
- Full Orthog-PhysGuard: `0` missed, `0` false rejections (`2.19 ms`)
- Minus CoolProp property bridge: `1` missed (R410A impossible `h_dis < h_dis_s` compressor)
- Minus `thermo_hvac` domain rules: `4` missed (Carnot, HX pinch, crossflow `F`, transient storage, 2-phase)
- Minus unit-scale / gauge / affine conventions & domain: `7` missed (`kW` vs `W`, `degC^4`, `psig/psig`)
- Basic integer-only SI checker: `9` missed, **`2` false rejections** (rejects valid `Re^0.8 * Pr^0.4` and `ln(dT1/dT2)`)

**Held-Out Realistic Local ONNX Models (Full 50,257-Token BPE Tokenizer, 6 HVAC-R Units × 3 Runs):**
- `Xenova/distilgpt2` (INT8 ONNX): LLM alone **`0/6` (0%)** → Grammar-only BPE trie **`3/6` (50.0%)** → Orthog-PhysGuard dimensionally-filtered trie **`6/6` (100.0%)** (`0.69 ms`)
- `Xenova/gpt2` (Quantized ONNX): LLM alone **`0/6` (0%)** → Grammar-only BPE trie **`2/6` (33.3%)** → Orthog-PhysGuard dimensionally-filtered trie **`6/6` (100.0%)** (`1.38 ms`)

### 2. Algebraic Capacity & Matched-Resource Binding (`Cl(N,0)` vs HRR / MAP VSA / TPR)
Run: `python benchmarks/algebraic_capacity_and_binding_benchmark.py`

| Superposed Bindings `K` | Matched Floats | Clifford `Cl(N,0)` L2 Err | HRR L2 Err (Cos) | MAP VSA L2 Err | Non-Orth L2 Err | Dense TPR Depth-3 Floats |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2 | 32 | **0.00e+00** | 1.367 (0.622) | 1.000 | 0.155 | 128 |
| 8 | 128 | **0.00e+00** | 2.938 (0.205) | 2.653 | 0.867 | 8,192 |
| 32 | 512 | **0.00e+00** | 5.489 (0.112) | 5.749 | 0.980 | 524,288 |
| 64 | 1,024 | **0.00e+00** | 7.950 (0.052) | 8.076 | 0.997 | **4,194,304** *(vs 1,024 sparse blades)* |

### 3. Verifier-DISABLED Internal LLM Structure Ablation (3 Seeds, Unfamiliar Symbols)
Run: `python benchmarks/llm_internal_structure_ablation.py`

| Architecture (**External Verifier OFF**) | Trainable Params | Held-Out ID Acc | Unfamiliar Variable Symbols Acc | Unfamiliar CE Loss |
| :--- | :---: | :---: | :---: | :---: |
| Standard Transformer Baseline | 44,840 | 68.42% ± 20.72% | 68.62% ± 21.79% | 0.7234 |
| Non-Orthogonal Subspace Projection | 44,840 | 68.42% ± 20.72% | 68.62% ± 21.79% | 0.7234 |
| Hadamard / MAP VSA Binding *(at small K=3)* | 44,264 | 100.00% ± 0.00% | 100.00% ± 0.00% | 0.0001 |
| **Orthog-PhysGuard `SO(K)` Subspace Module** | **44,328** | **100.00% ± 0.00%** | **100.00% ± 0.00%** | **0.0001** |

*(Honest note: at small `K=3` clauses, Hadamard VSA also separates 3 roles cleanly; the advantage of exact orthogonal `Cl(N,0)` / `SO(K)` structure over VSA appears at higher capacity `K=16..64` in Benchmark #2 and in exact Cayley orthogonality preservation $\|R^\top R - I\|_F \le 1.6 \times 10^{-14}$ in float64.)*

---

## How It Works

![Orthog-PhysGuard LLM Architecture Overview](docs/banner.png)

For exact mathematical guarantees, honest limitations (including the natural-language-to-structure mapping boundary), and literature positioning (`XGrammar`, ICML 2026 *Recursive Binding on a Budget*, HRR/MAP/TPR), see **[`docs/PRODUCT_SPEC.md`](docs/PRODUCT_SPEC.md)** and the **[8-Page Technical Paper (PDF)](paper/OrthogPhysGuard_Preprint_2026.pdf)**.

---

## 5-Minute Installation & Evaluation Kit

```bash
git clone https://github.com/AReCoS-LLC/orthogAndphysGuardLLM.git
cd orthogAndphysGuardLLM

# Install Python SDK (+ optional CoolProp refrigerant verifier & SymPy algebraic equivalence)
pip install -e ".[numpy,coolprop,sympy]"

# Run the buyer evaluation kit & flagship HVAC-R workflow
python evaluation_kit/run_eval_kit.py
python examples/flagship_hvac_workflow.py

# Run CLI verifier on any equation
python -m orthog_physguard verify \
  --equation "Q_dot = h_conv*A_area*(T1 - T2)" \
  --vars '{"Q_dot":{"unit":"W","value":5000},"h_conv":{"unit":"W/(m^2*K)","value":50},"A_area":{"unit":"m^2","value":2},"T1":{"unit":"K","value":350},"T2":{"unit":"K","value":300}}'

# Build & test native C++17 core + CLI
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure -C Release
```

See **[`docs/TUTORIAL_AND_RULE_AUTHORING.md`](docs/TUTORIAL_AND_RULE_AUTHORING.md)** for hosted LLM wiring (`make_openai_compatible_adapter`), CoolProp usage, and custom `DomainPackage` authoring, and **[`evaluation_kit/`](evaluation_kit/)** for sample workloads and the pilot feedback form.

---

## Commercial Licensing, Domain Packages & Integration Support

`orthogAndphysGuardLLM` is **dual-licensed** by **[AReCoS LLC](https://arecos.net)**. Full terms, SLA response times, and fulfillment steps are in **[`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md)**.

| Tier | Scope | Includes | Price / Checkout |
| :--- | :--- | :--- | :---: |
| **Open-Source / Academic** | GNU AGPL-3.0 (`LICENSE`) | Full source, base `thermo_hvac`, benchmarks & eval kit | **Free** |
| **Commercial Developer Pro** | **1 developer** (< 10 employees) | Closed-source/SaaS/on-prem rights, 12 mo. `thermo_hvac` updates, email support (3-day SLA) | **[$299 / yr (Stripe)](https://buy.stripe.com/4gMcN53q506jbY62U000000)** |
| **Commercial Team / Growth** | **≤ 10 developers** (≤ 50 employees) | Pro + **2 hrs guided LLM integration support**, maintained domain & CoolProp updates, 1-day SLA | **[$2,500 / yr (Stripe)](https://buy.stripe.com/7sYdR9bWB4mz2nw52800001)** |
| **Enterprise & Custom Rules** | **> 50 employees or > 10 devs** | Unlimited teams, **custom domain rule authoring**, air-gapped on-prem/vLLM integration, PO/W-9 & SLA | **[Contact `info@arecos.net`](mailto:info@arecos.net)** |

---

*Copyright (c) 2026 Ahmed Hussein (AReCoS LLC).*
