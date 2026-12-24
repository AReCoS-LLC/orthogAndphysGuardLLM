# Orthog-PhysGuard LLM (`orthogAndphysGuardLLM`)

**First-principles Clifford `Cl(N,0)` orthogonal subspace decoding and exact 7D SI dimensional verification engine for Large Language Models.**

Developed by **Ahmed Hussein — [AReCoS LLC](https://arecos.net)** (`info@arecos.net`).

[![CI](https://github.com/AReCoS-LLC/orthogAndphysGuardLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/AReCoS-LLC/orthogAndphysGuardLLM/actions/workflows/ci.yml)
[![Dual License: AGPL-3.0 OR Commercial](https://img.shields.io/badge/license-AGPL--3.0%20OR%20Commercial-1F4E9E.svg)](COMMERCIAL_LICENSE.md)
[![Technical Paper (PDF)](https://img.shields.io/badge/Paper-PDF%20(8%20pages)-0F766E.svg)](paper/OrthogPhysGuard_Preprint_2026.pdf)
[![Landing Page](https://img.shields.io/badge/Website-Live%20Docs-14212A.svg)](https://arecos-llc.github.io/orthogAndphysGuardLLM/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](CMakeLists.txt)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](pyproject.toml)

![Orthog-PhysGuard LLM Architecture and Verified Benchmarks](docs/banner.png)

---

## Why Orthog-PhysGuard?

Standard LLMs emit physically plausible-looking text that silently drops exponents (`v` vs `v²`, `T³` vs `T⁴`), mixes incompatible quantities (momentum + energy), or leaks interference across bound symbolic slots. Prompting and soft reward models reduce mistakes statistically; **they do not enforce exact conservation or dimensional laws**.

Orthog-PhysGuard provides **zero-patch, exact mathematical and physical guardrails** across both representation space and token decoding space:

1. **Clifford Algebra `Cl(N,0)` Subspace Engine (`clifford.hpp` / `clifford.py`)**
   - Exact Euclidean geometric product ($e_i^2 = +1$, $e_i e_j = -e_j e_i$ for $i \neq j$), wedge product, inner product, reversion $M^\dagger$, and grade-$k$ projection $\langle M \rangle_k$.
   - 2-level and arbitrary-depth recursive constituent blade collapse.
   - Closed-form grade-1 back-product recovery $\langle K^\dagger S \rangle_1$ and 2-stage inner-clause recovery with **zero orthogonal crosstalk** (unmatched terms reside strictly at higher grades).
2. **Exact 7D SI Dimensional Verifier (`si_dimensions.hpp` / `si_verifier.py`)**
   - Orthogonal integer exponent vector basis `[M, L, T, Theta, I, N, J]` = `[kg, m, s, K, A, mol, cd]`.
   - Comprehensive physical catalog covering Mechanics, Fluids, Thermodynamics (including heat-exchanger/HVAC terms), Electromagnetism, and Chemistry/Radiation.
   - Recursive-descent expression parser & verifier for arbitrarily nested parenthesized equations supporting `+`, `-`, `*`, `/`, `=`, chained equalities, additive-identity `0`, and integer exponents `^k`.
3. **High-Speed Multi-Token BPE Prefix Trie (`bpe_trie.hpp` / `bpe_trie.py`)**
   - Cache-friendly flat-arena C++17 prefix trie with sorted edge arrays and optional EOS completion.
   - Supports both **Hard orthogonal projection** ($\lambda = +\infty \Rightarrow -10^9$ on disallowed tokens) and **Soft orthogonal coupling** (finite $\lambda \ge 0 \Rightarrow +\lambda$ logit boost on allowed tokens, preserving exact relative log-odds).
   - Drop-in `ctypes` acceleration for Python/NumPy/PyTorch and HuggingFace `LogitsProcessor`.
4. **Drop-In PyTorch Modules (`torch_module.py`)**
   - `CayleyCliffordRotor`: exact $SO(K)$ rotation via $R(A) = (I - A)(I + A)^{-1}$ for skew-symmetric $A = -A^\top$ (unconditionally invertible, $\|R^\top R - I\|_F < 10^{-6}$ in float32 / $< 10^{-12}$ in float64, $\det R = +1$).
   - `RecursiveOrthogonalSubspaceModule`: dictionary-anchored or learned multi-role orthogonal basis with column-orthogonality regularizer $\|B^\top B - I_K\|_F^2$ and Soft/Hard $\lambda$ role coupling.

---

## Verified Benchmark Results

| Evaluation Track | Result | Notes |
| :--- | :--- | :--- |
| **Track A — SI Physics Units (DistilGPT-2 & GPT-2)** | **24 / 24** | Exact unit consistency under orthogonal subspace constraints |
| **Track A — Multi-Step Equations (DistilGPT-2 & GPT-2)** | **20 / 20** | Full Bernoulli, Kirchhoff, Momentum, Energy, Ideal Gas/Thermal vs. subtle hallucinations |
| **Track A — Nested Clauses (DistilGPT-2 & GPT-2)** | **16 / 16** | Multi-level recursive constituent collapse & recovery |
| **Structured 5-Seed Evaluation** | **97.8% exact, 0% hallucinations** | Across 5 independent random seeds |
| **Track C — 2-Layer PyTorch `WikiText-2` (2-Seed Mean)** | **PPL `21.13` (10k) / `17.93` (28k)** | Drop-in `RecursiveOrthogonalSubspaceModule` beats both Baseline (`21.77` / `18.22`) and Non-Orth Ablation (`21.65` / `18.07`) across both regimes with 2$\times$ lower seed variance |
| **Open-Domain TinyStories (Low-Data Regime)** | **PPL `33.38 -> 30.00` (-10.1%)** | -55% POS violations (`0.60% -> 0.27%`) using 5.2% fewer parameters |

---

## Repository Layout

```text
orthogAndphysGuardLLM/
├── CMakeLists.txt
├── pyproject.toml
├── LICENSE                          # Full GNU AGPL-3.0 license text
├── COMMERCIAL_LICENSE.md            # AReCoS LLC commercial tiers & Stripe checkout
├── paper/
│   └── OrthogPhysGuard_Preprint_2026.pdf  # Full 8-page technical paper (VCPM figures + all benchmarks)
├── .github/
│   ├── FUNDING.yml                  # GitHub Sponsors & Stripe checkout config
│   └── workflows/ci.yml             # Ubuntu / Windows / macOS C++17 + Python/PyTorch CI
├── cpp/
│   ├── include/orthog_physguard/
│   │   ├── clifford.hpp             # Exact Cl(N,0) engine & recursive collapse
│   │   ├── si_dimensions.hpp        # 7D SI basis, catalog & recursive-descent parser
│   │   └── bpe_trie.hpp             # High-speed multi-token BPE prefix trie
│   ├── src/
│   │   ├── c_api.cpp                # extern "C" shared-library ABI for ctypes
│   │   └── cli_main.cpp             # Standalone physguard_cli executable
│   └── tests/test_core.cpp          # Zero-dependency C++17 unit test suite
├── python/orthog_physguard/
│   ├── __init__.py
│   ├── clifford.py
│   ├── si_verifier.py
│   ├── bpe_trie.py
│   ├── torch_module.py              # CayleyCliffordRotor & RecursiveOrthogonalSubspaceModule
│   └── native_bridge.py             # Automatic ctypes loader with pure-Python fallback
└── tests/test_python_sdk.py         # Full Python + NumPy + PyTorch test suite
```

---

## Quickstart

### Build & Test Native C++17 Core

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure -C Release

# Run standalone CLI demo or verify any physics equation
./build/physguard_cli --demo
./build/physguard_cli --verify "P1 + 0.5*rho*v1^2 + rho*g*z1 = P2 + 0.5*rho*v2^2 + rho*g*z2"
```

*(On Windows MSVC multi-config generators, executables live under `build/Release/physguard_cli.exe`.)*

### Python & PyTorch SDK

```bash
pip install -e ".[torch,numpy]"
python -m unittest discover -s tests -v
```

```python
import math
import torch
from orthog_physguard import (
    BPEPrefixTrie,
    Multivector,
    RecursiveOrthogonalSubspaceModule,
    recover_two_stage,
    verify_equation,
)

# 1. Exact 7D SI equation verification (uses native C++17 DLL/.so/.dylib if built)
res = verify_equation("Q_dot = h_conv*A_area*(T1 - T2) + sigma_SB*A_area*(T1^4 - T2^4)")
assert res.valid, res.error

# 2. Exact Cl(N,0) two-stage orthogonal subspace recovery
O0, r0 = Multivector.basis(0), Multivector.basis(2)
v = Multivector.basis(4, 0.6) + Multivector.basis(5, 0.8)
recovered = recover_two_stage(O0, r0, O0 * (r0 * v))
assert recovered.distance_to(v) < 1e-13

# 3. Multi-token BPE prefix-trie logit masking
trie = BPEPrefixTrie(vocab_size=50257, eos_token_id=50256)
trie.insert([123, 456])
logits = torch.zeros(50257)
masked = trie.apply_logit_mask(logits, lam=math.inf)  # hard mask -> -1e9 outside allowed

# 4. Drop-in PyTorch orthogonal subspace layer with exact SO(K) Cayley rotor
layer = RecursiveOrthogonalSubspaceModule(d_model=64, num_roles=4, subspace_dim=4)
y = layer(torch.randn(2, 10, 64))
```

---

## Dual Licensing & Commercial Support

`orthogAndphysGuardLLM` is **dual-licensed** by **[AReCoS LLC](https://arecos.net)**:

| Tier | License & Scope | Price | Direct Checkout |
| :--- | :--- | :---: | :--- |
| **Open-Source / Academic** | **[GNU AGPL-3.0](LICENSE)** — open-source & non-commercial research | **Free** | Full source (copyleft disclosure applies to network/SaaS derivatives) |
| **Commercial Developer Pro** | **[AReCoS Commercial License](COMMERCIAL_LICENSE.md)** — **1 developer** (< 10 employees) | **$299 / year** | **[Buy Pro License (Stripe)](https://buy.stripe.com/4gMcN53q506jbY62U000000)** |
| **Commercial Team / Growth** | **[AReCoS Team License](COMMERCIAL_LICENSE.md)** — **up to 10 developers** (≤ 50 employees) | **$2,500 / year** | **[Buy Team License (Stripe)](https://buy.stripe.com/7sYdR9bWB4mz2nw52800001)** |
| **Enterprise Unlimited** | **[AReCoS Enterprise License + SLA](COMMERCIAL_LICENSE.md)** — **> 50 employees or > 10 developers**, custom physics/thermal/control verification | **Custom Pricing** | **[Contact `info@arecos.net`](mailto:info@arecos.net)** |

For purchase orders, W-9 forms, or custom physics/thermal/control verification integrations, contact **[`info@arecos.net`](mailto:info@arecos.net)**.

---

*Copyright (c) 2026 Ahmed Hussein (AReCoS LLC).*
