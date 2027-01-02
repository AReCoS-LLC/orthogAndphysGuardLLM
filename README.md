# Orthog-PhysGuard (`orthogAndphysGuardLLM` v0.2.6 · Ruleset `2026.12.v3`)

**The 4 ms, `$0.00`-runtime deterministic physics compiler & CI audit layer for human- and AI-drafted engineering calculations.**

Verify algebraic engineering equations across **4 disciplines** (HVAC-R, fluids, structures, electrical), **72 curated governing laws**, **176 built-in atomic units**, **355 bundled NIST CODATA 2022 constants**, explicit ISO 80000-1 unit conventions (`numeric_value` / `quantity` / `auto`), gauge-pressure & affine-temperature algebra, BIPM `C` (coulomb) / `F` (farad) symbols, offline-first authoritative lookups (BIPM SI, UCUM v2.3, QUDT, Wikidata), and tamper-evident SHA-256 Verification Certificates — with **routine checks (Stages 1–4) at `p50 = 1.07–1.81 ms`** (`1.55–4.56 ms` in live multi-step chats), **opt-in Stage 5 symbolic law checks at `p50 = 444.6 ms`** (`240.5 ms` warm load telemetry), and **zero required Python dependencies**.

> **Why deterministic physics verification still matters as LLMs improve:**
> 1. **Engineering sign-off requires deterministic proof, not "99% probabilistic":** one unflagged unit-conversion or decimal slip can silently cascade across dozens of dependent design calculations.
> 2. **Proven cascade prevention on real unplanted live-LLM runs:** in our pre-registered 64-step continuous-chat HVAC plant pilot (`384` steps, zero planted errors), Orthog-PhysGuard lifted `claude-sonnet-4-6` from **`43.8%` (`28/64`, `36` errors)** to **`100.0%` (`64/64`, `12/12` fixed, `25 → 0` cascades)** at `3.77 ms` p50 and `$0.00` verifier compute.
> 3. **10× LLM cost arbitrage & safe on-prem deployment:** pair a fast, low-cost model (`claude-haiku-5-5` verified at **`$0.17`** per 64-step plant chat vs. `claude-sonnet-5-6` at **`$1.74`**) or an air-gapped local model with a deterministic CI & runtime physics gate.

*Separates **(1) External Verifier Product Value** — deterministic verification, actionable diagnostics, 10-tool MCP plugin (Claude/Gemini/Codex/Cursor/VS Code), GitHub Action SARIF 2.1.0, `pre-commit`, `@physguard_verified`, REST/Docker, and SHA-256 audit certificates — from **(2) Differentiable Orthogonal Representation** (`Cl(N,0)` + Cayley `SO(K)` for open-weight neural models, evaluated separately).*

Developed by **Ahmed Hussein — [AReCoS LLC](https://arecos.net)** (`info@arecos.net`).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25724221.svg)](https://doi.org/10.5281/zenodo.25724221)
[![CI](https://github.com/AReCoS-LLC/orthogAndphysGuardLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/AReCoS-LLC/orthogAndphysGuardLLM/actions/workflows/ci.yml)
[![Dual License: AGPL-3.0 OR Commercial](https://img.shields.io/badge/license-AGPL--3.0%20OR%20Commercial-1F4E9E.svg)](COMMERCIAL_LICENSE.md)
[![Interactive Demo & Docs](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-0F766E.svg)](https://arecos-llc.github.io/orthogAndphysGuardLLM/)
[![Product Spec](https://img.shields.io/badge/Docs-Product%20Spec-14212A.svg)](docs/PRODUCT_SPEC.md)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)](CMakeLists.txt)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](pyproject.toml)

---

## 30-Second Install, Instant Terminal Demo & Minimal Python / REST Integration

```bash
git clone https://github.com/AReCoS-LLC/orthogAndphysGuardLLM.git
cd orthogAndphysGuardLLM
pip install -e .                        # Truly zero dependencies (core verifier, Cl(N,0), MCP, REST, CLI)
# Optional extras: pip install -e ".[coolprop,sympy,numpy]"

# Instant 4-case walkthrough catching real LLM physics bugs + SHA-256 certificate export
orthog-physguard demo --cert-out verification_certificate.html
```

```python
from orthog_physguard import (
    OrthogonalStructureStore, RoleSlotConstraint, VariableSpec, verify_engineering_answer
)

# 1. Bind component roles in Clifford Cl(N,0) — catches same-unit & AST pairing swaps
store = OrthogonalStructureStore()
store.bind("beam_tip", "force", "F_tip", "N", 4000.0)
store.bind("flange_bolt", "force", "F_bolt", "N", 12000.0)  # same unit [N]!
store.bind("beam", "length", "L_beam", "m", 2.0)
store.bind("beam_root", "moment", "M_wall", "N*m", 8000.0)
store.build_superposition()

# Catches F_bolt swapped into F_tip's product slot EVEN IF both F_bolt and F_tip appear!
rep = verify_engineering_answer(
    "M_wall = F_bolt * L_beam",
    {"M_wall": VariableSpec("N*m", 8000.0), "F_bolt": VariableSpec("N", 12000.0), "L_beam": VariableSpec("m", 2.0)},
    domain="mechanics_structures",
    assumptions={"orthogonal_store": store},
    role_slot_constraints=[RoleSlotConstraint("beam_tip", "force", position="paired_with", partner_role=("beam", "length"))],
)
print(rep.status)            # "ERROR_DETECTED"
print(rep.to_markdown())     # Downloadable reviewable audit report
```

```bash
# Or start the zero-dependency REST API (OpenAI / Claude / Gemini / MATLAB / TypeScript clients)
python -m orthog_physguard serve --host 127.0.0.1 --port 8080
# Or deploy air-gapped via Docker: docker build -t orthog-physguard:0.2.6 . && docker run -p 8080:8080 orthog-physguard:0.2.6
```

*Provider adapters for OpenAI, Anthropic Claude, and Google Gemini live in [`examples/llm_providers.py`](examples/llm_providers.py). Batch auditing & declarative JSON custom rules live in [`python/orthog_physguard/batch.py`](python/orthog_physguard/batch.py).*

---

## Free Plugin for Claude, Gemini, Codex, Cursor & VS Code (10-Tool MCP Server)

Use Orthog-PhysGuard directly inside **Claude Code**, **Claude Desktop**, **Google Antigravity**, **Gemini CLI**, **OpenAI Codex CLI**, **Cursor IDE**, and **VS Code Copilot** via our zero-dependency `stdio` MCP plugin (`orthog-physguard mcp`).

- **Download ready-to-drop plugin bundle:** [`orthog-physguard-plugin.zip`](docs/downloads/orthog-physguard-plugin.zip) · **5-Minute Onboarding & Client Compatibility:** [`ONBOARDING_5MIN.md`](plugins/orthog-physguard/ONBOARDING_5MIN.md) · Full setup: [`plugins/orthog-physguard/README.md`](plugins/orthog-physguard/README.md)
- **10 Tools exposed:** `verify_engineering_equation` (5-stage verifier), `verify_governing_law` (Stage 5 exact symbolic term/constant/sign check across **72 curated canonical laws** + opt-in live Wikidata/TheorIA lookup), `verify_role_bindings` (Clifford `Cl(N,0)` AST same-unit swap check), `verify_equation_chain` (coupled multi-step SI handoff propagation & upstream-failure blocking), `verify_code_or_document` (Python/MATLAB/C++/LaTeX/Markdown inline `physguard:` gate), `verify_engineering_batch`, `list_domains_and_units`, **`lookup_governing_law`**, **`lookup_unit_or_constant`**, and **`sync_knowledge_sources`**.

```bash
# 1. Install the pinned v0.2.6 zero-dependency Python engine (once)
pip install "git+https://github.com/AReCoS-LLC/orthogAndphysGuardLLM.git@v0.2.6"
orthog-physguard demo --cert-out cert.html   # 4-case terminal walkthrough + SHA-256 certificate
orthog-physguard verify-cert cert.html       # Cryptographic tamper check

# 2. Connect to your AI client:
claude mcp add orthog-physguard -- orthog-physguard mcp            # Claude Code
python plugins/orthog-physguard/install.py --client antigravity    # Google Antigravity native plugin
python plugins/orthog-physguard/install.py --client gemini-cli     # Gemini CLI (~/.gemini/settings.json)
python plugins/orthog-physguard/install.py --client codex          # OpenAI Codex CLI (~/.codex/config.toml)
python plugins/orthog-physguard/install.py --client cursor         # Cursor IDE (~/.cursor/mcp.json)
python plugins/orthog-physguard/install.py --client vscode         # VS Code Copilot (.vscode/mcp.json)
python plugins/orthog-physguard/install.py --client claude-desktop # Claude Desktop
```

---

## Authoritative External Knowledge Sources (Units, Physical Constants & Un-Hardcoded Laws)

Instead of manually hardcoding every physical unit, fundamental constant, or textbook equation, Orthog-PhysGuard connects cleanly to open, machine-readable global standards through a zero-dependency, SHA-256-cached `KnowledgeHub` ([`docs/EXTERNAL_KNOWLEDGE_SOURCES.md`](docs/EXTERNAL_KNOWLEDGE_SOURCES.md) · [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)):

- **Units & Physical Constants:**
  - **BIPM 2022 SI Prefix Algebra (offline, built-in):** All 24 official SI decimal prefixes (`Q` through `q`) across 40 SI/metric root units, preserving exact `ATOMIC_UNITS` precedence for affine temperatures (`degC`/`degF`), temperature intervals (`dC`/`dF`/`dK`), and non-SI US Customary units.
  - **NIST CODATA 2022 (bundled offline snapshot + live sync):** All **355 fundamental physical constants** (`c`, `h`, `hbar`, `k_B`, `N_A`, `R_u`, `sigma_SB`, `G`, `eps_0`, `mu_0`, `g_0`, `e_charge`, etc.) with exact SI values, uncertainties, and 7D SI dimensions (355/355 verified with zero fallbacks).
  - **UCUM v2.3 & QUDT (opt-in live sync to local SHA-256 cache):** Pure-stdlib XML compiler for Regenstrief `ucum-essence.xml` (`320` units + compositional algebra; refuses non-linear & `isArbitrary` units like `dB`/`[pH]`/`[IU]` honestly) and streaming Turtle parser for NASA/QUDT `VOCAB_QUDT-UNITS-ALL.ttl` (`2,606` linear/affine physical units with exact 7D SI dimension vectors and exact QUDT pre-offset affine temperatures).
- **Un-Hardcoded Governing Equations (Opt-In Live Lookup + 7D SI Self-Verification):**
  - **Wikidata Knowledge Graph (CC0 1.0):** Resolves `P2534` defining formulas + `P7235`/`P9758` symbols + `P4020` ISQ dimensions on demand (e.g., *Coulomb's law*, *Snell's law*, *Stokes' law*, *Kepler's third law*, *Tsiolkovsky rocket equation*, *Arrhenius equation*, *Planck–Einstein relation*). Every fetched equation is normalized strictly to algebraic form (refusing ODEs/PDEs/integrals/vectors honestly) and **automatically self-checked by Orthog-PhysGuard's 7D rational SI engine** before Stage 5 SymPy verification — refusing dimensionally broken or non-SI/CGS entries automatically.
  - **TheorIA Dataset & Custom JSON Packs:** Optional live connector for TheorIA entries plus declarative JSON knowledge packs for organization/handbook units and laws.
  - **Air-Gap Safe:** Network lookup is strictly opt-in (`allow_external_lookup=True` / `--online`) and hard-blocked when `ORTHOG_PHYSGUARD_OFFLINE=1`.

```bash
# Pre-cache authoritative standards locally for fast offline use
orthog-physguard sync-sources --sources codata,ucum,qudt

# Look up units, CODATA constants, or un-hardcoded physics laws
orthog-physguard lookup-unit "sigma_SB"
orthog-physguard lookup-unit "[Btu_IT]/h" --online
orthog-physguard lookup-law "Coulomb's law" --online
```

---

## Mandatory Repository, CI, Pre-Commit & Runtime Physics Gate

Beyond interactive chat, Orthog-PhysGuard enforces the exact same deterministic checks at **commit time**, **Pull Request CI**, and **Python function runtime**:

1. **Inline Code, MATLAB, LaTeX & Markdown Gate (`orthog-physguard gate` + SARIF 2.1.0):**
   ```python
   # physguard: domain=thermo_hvac law=newton_cooling vars={Q_dot:W=5000, h_conv:W/(m^2*K)=50, A_area:m^2=2, T1:K=350, T2:K=300}
   Q_dot = h_conv * A_area * (T1 - T2)
   ```
   ```bash
   orthog-physguard gate src/ docs/ paper/ --format sarif --out orthog-physguard.sarif
   ```
   Supports Python (`.py`), MATLAB (`.m`), C/C++/JS/TS, LaTeX (`.tex` with `\frac`, `\sqrt`, Greek symbols; refuses `\int`/`\partial` honestly), Markdown (`.md`), and `.physguard.json` manifests.
2. **Drop-In GitHub Action ([`action.yml`](action.yml)) & `pre-commit` Hook ([`.pre-commit-hooks.yaml`](.pre-commit-hooks.yaml)):**
   ```yaml
   # .github/workflows/physics-gate.yml
   - uses: AReCoS-LLC/orthogAndphysGuardLLM@v0.2.6
     with:
       paths: "src/ docs/ paper/"
       sarif-file: "orthog-physguard.sarif"
   ```
3. **Runtime Python Physics Contracts (`@physguard_verified`):**
   ```python
   from orthog_physguard import physguard_verified

   @physguard_verified(
       equation="COP_c = Q_evap / W_comp",
       units={"COP_c": "1", "Q_evap": "W", "W_comp": "W", "T_evap": "K", "T_cond": "K"},
       domain="thermo_hvac",
   )
   def cooling_cop(Q_evap: float, W_comp: float, T_evap: float, T_cond: float) -> float:
       return Q_evap / W_comp  # Raises PhysicsVerificationError if COP exceeds Carnot!
   ```
4. **Tamper-Evident SHA-256 Verification Certificates (`orthog-physguard verify-cert`):** Every exported HTML certificate embeds a canonical JSON payload and 64-hex SHA-256 digest checked against both the payload and visible badge/equation fields.

*Free for personal, academic, and AGPL-3.0 open-source use. Closed-source/SaaS embedding, private Docker deployments, and custom domain rules require a [Commercial License](COMMERCIAL_LICENSE.md).*

---

## Concrete Example (Worked Domain: Heat Transfer): LLM Proposes → PhysGuard Checks → LLM Revises → PhysGuard Rechecks

**Variable definitions:** `Q_dot [W]` (heat transfer rate), `h_conv [W/(m²·K)]` (convective heat transfer coefficient), `A_area [m²]` (surface area), `T1, T2 [K]` (surface & fluid temperatures).

| Step | Actor | Content / Result |
| :---: | :--- | :--- |
| **1** | **LLM proposes** | `Q_dot = h_conv*(T1 − T2)` |
| **2** | **PhysGuard checks** | **Dimensional mismatch: expected W, received W/m²** *(missing factor `m² [L²]`; `numerical` marked `unverified` rather than comparing incompatible units)* |
| **3** | **LLM revises** | `Q_dot = h_conv*A_area*(T1 − T2)` *(adds missing surface area)* |
| **4** | **PhysGuard rechecks** | **Dimensionally consistent.** *(Passes all 4 stages when operating values are provided)* |

> **Honest boundary:** Dimensional consistency does **not** verify every physical assumption (such as uniform `h_conv`, steady state, negligible radiation, or operating-point limits). When numeric values or physical proofs are absent—or when an arbitrary dimensionless factor like `1.7 * h_conv * A_area * (T1 - T2)` appears—Orthog-PhysGuard explicitly returns `DIMENSIONALLY_CONSISTENT_UNVERIFIED` and lists every unverified aspect rather than claiming full verification.

---

## Live-LLM Verification Results (`v0.2.6` · Zero Planted Errors)

### Comparison Table #1 — Pre-Registered 64-Step Continuous-Chat HVAC Plant Stress Pilot (`384` Steps)

Full audit report: [`benchmarks/results/longChatStressResults_20261228.md`](benchmarks/results/longChatStressResults_20261228.md) · Pre-registration: [`benchmarks/longChatStressPreRegistration.md`](benchmarks/longChatStressPreRegistration.md) · Frozen problem-set SHA-256: `89c2952c…` (`max_tokens = 2000`, 2 mid-chat design revisions, up to 49-step recall, **zero planted errors in any prompt**; Orthog-PhysGuard `v0.2.6`, ruleset `2026.12.v3`, `$0.00` verifier runtime).

| Model | Arm | Final Correct | Real Errors (Root / Cascaded) | Fixed After Feedback | Broken After FP\* | Guard p50 | Actual LLM Cost | Takeaway |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `claude-haiku-5-5` | `verifierOff` | 64/64 (100.0%) | 0 (0 / 0) | — | 0 | 3.76 ms | `$0.16` | Baseline fast model |
| **`claude-haiku-5-5`** | **`verifierOn`** | **63/64 (98.4%)†** | **1 (1 / 0)** | **1/1** *(Step 62 add slip)* | **1\*** | **3.76 ms** | **`$0.17`** | **10× cheaper than Sonnet 5.6** |
| `claude-sonnet-5-6` | `verifierOff` | 64/64 (100.0%) | 0 (0 / 0) | — | 0 | 4.56 ms | `$1.74` | 0/128 errors across both arms |
| `claude-sonnet-5-6` | `verifierOn` | 64/64 (100.0%) | 0 (0 / 0) | 0 | 0 | 4.51 ms | `$1.88` | Zero broken answers (`+$0.14`) |
| `claude-sonnet-4-6` | `verifierOff` | **28/64 (43.8%)** | **36 (11 / 25)** *(4 eq bugs: LCS-19/35/53/61)* | 0 | 0 | 1.55 ms | `$1.31` | 1 unit bug cascaded into 25 errors |
| **`claude-sonnet-4-6`** | **`verifierOn`** | **64/64 (100.0%)** | **12 (12 / 0)** | **12/12 (100%)** | **0** | **3.77 ms** | **`$2.58`** | **`25 → 0` cascades** (`+$1.27` retry, `$0.00` guard) |
| **Total (`384` steps)** | **6 chats** | **347/384** *(Off: 156/192 · On: 191/192)* | **49/384** *(49/49 caught, 0 missed)* | **13/13 (100%)** | **1\*** | **1.55–4.56 ms** | **`$7.83`** | **100% real-error recall at ~4 ms** |

*\*Pre-registered `v0.2.6` Known Limit 1 footnote: every single false flag across all 6 arms (`6/6`, 1 per arm) came from the one pre-registered Known Limit 1 on `LCS-31` (`COP_carnot = (T_evap_C + 273.15) / (T_cond_C - T_evap_C)` in Pass 2 with `outValue=None`). Zero false flags occurred across all 378 non-`LCS-31` steps (`0/378 = 0.0%`).*  
*†On `haiku-5-5 verifierOn`, that single `LCS-31` false flag led Haiku to hardcode numeric literals on retry (`correctBrokenAfterFalseFlag = 1`); neither `sonnet-5-6` nor `sonnet-4-6` broke any answer (`0`).*  
*Canary transparency (`max_tokens = 400`): an earlier `claude-haiku-5-5` canary ([`longChatStress_anthropic_claude-haiku-5-5_max400.json`](benchmarks/results/longChatStress_anthropic_claude-haiku-5-5_max400.json)) truncated hidden reasoning tokens at Step 13/16 (`42/64` & `40/64` errors), motivating `--max-tokens 2000` with zero changes to the frozen problem set; it also caught and fixed two clean `end_turn` arithmetic/decimal errors on `LCS-47` (`25.0` vs. `31.25 psi`, `20%`) and `LCS-48` (`0.49` vs. `0.049 W`, `10×`) to `VERIFIED`.*

### Frozen Shorter Live-LLM Runs (`v0.2.5` → `v0.2.6`, `160` Instances, Zero Planted Errors)

Full report: [`benchmarks/results/liveRerunV026_20261228.md`](benchmarks/results/liveRerunV026_20261228.md) · Unit conventions spec: [`docs/verifierUnitConventions.md`](docs/verifierUnitConventions.md) · Frozen harder-set SHA-256: `2d5c7b04…`

| Frozen Live Suite (`v0.2.6` vs. `v0.2.5`) | Models Tested | Correct Answers | Field-Unit False Flags | Answers Lost After FP | Latency & Cost |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Harder 20-problem set** *(10 chained + 10 messy field units: `cfm`, `gpm`, `psi`, `°F`, `kW`, `mA`) × 2 arms* | `haiku-5-5`, `sonnet-5-6`, `sonnet-4-6` | **120 / 120** | **`0 / 60`** *(down from **`60 / 60`** in `v0.2.5`)* | **`0`** *(down from **`5`** in `v0.2.5`)* | `$0.34` LLM API (`$0.00` guard) |
| **Original 40-problem live suite** | `claude-sonnet-5-6` | **40 / 40** *(40/40 SymPy-equiv)* | **0 / 40** | **0** | **Guard p50 `4.07 ms`** vs. **LLM `1006.5 ms`** (`$0.03`) |

> **Honest scope & limits (live-LLM & deterministic):**
> - None of the three models made errors on the `160` shorter live instances, so those runs evidence **zero false alarms on field units** (not real catches); real catches come from the 384-step continuous-chat stress pilot above (`sonnet-4-6` `12/12` fixed, `haiku-5-5` `1/1` fixed in `max2000` + `2/2` in `max400`), while reasoning `sonnet-5-6` made `0/128` errors on that chain.
> - **Encoded error classes only:** Orthog-PhysGuard catches only the error classes it encodes; it does not catch wrong input numbers, wrong physical modeling assumptions, or dimensionally/symbolically consistent equations that mismodel the system.
> - **No-value convention limits:** Without numeric values, absolute affine conversions (`T_K = T_C + 273.15`) and single literals combining a unit conversion with a physical prefactor (`577.35 = 1000/sqrt(3)`) are refused (with values they verify), and a wrong conversion matching an equation's own literal is reported unverified naming that literal (never `VERIFIED`).
> - **Blind external evaluation:** The partner protocol in [`evaluation_kit/blind_external_protocol/`](evaluation_kit/blind_external_protocol/) is ready and recruiting, and still has **no collected external results**.

---

## What's New in `v0.2.6`: One Orthogonal Backbone Across Two Layers

Orthog-PhysGuard applies **one shared mathematical principle — exact orthogonality — across both internal role–filler representations and external physical verification**, for supported algebraic engineering expressions:

1. **Inside the Model / Role Store (Algebraic Layer):** Euclidean Clifford `Cl(N,0)` sparse blades (`OrthogonalStructureStore`) and Cayley `SO(K)` orthogonal subspaces (`RecursiveOrthogonalSubspaceModule`) preserve nested `(component, role)` bindings with `0.00e+00` L2 recovery error and catch **swapped same-unit component variables** (e.g., `F_bolt [N]` vs `F_tip [N]`, `Q_cond [W]` vs `Q_evap [W]`, `I_b2 [A]` vs `I_b1 [A]`) that dimensional checking alone cannot catch.
2. **Around the Model (Physical Layer):** The 7 SI base dimensions `[M, L, T, Θ, I, N, J]` act as an exact rational orthogonal basis with strict dimensional-before-numerical gating, paired with pluggable `DomainPackage` physics rules (`thermo_hvac`, `mechanics_structures`, `electrical_circuits`, `fluid_systems`) and either a bounded post-generation retry loop (hosted LLMs) or a BPE prefix trie (local models).

## Comparison Table #2 — Deterministic Suites & Tool Positioning (vs. SymPy, Lean 4, Unit Checkers & XGrammar)

Orthog-PhysGuard does **not** claim to replace SymPy for open-ended symbolic algebra or Lean 4 / Coq / Z3 for formal mathematical theorem proving. It targets the fast, zero-proof-script verification layer built specifically for live engineering AI workflows. *(Author-written planted-error **synthetic deterministic fixtures** below are separated from the zero-planted-error **live-LLM runs** in Table #1 above.)*

| Tool / Category | 7D Rational SI + Scales / Gauge | Domain Physics & AST Role Swaps | Zero-Numeric Symbolic Laws | Live LLM Loop / Trie / MCP | Workflow & Measured Latency | Verified Result / Honest Role |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **SymPy 1.14 CAS** *(general-purpose CAS)* | Manual *(no dim-before-numeric gate or affine/gauge rules)* | None built in | Engine only *(caller authors laws)* | None built in | `p50 = 4.01–4.35 ms` *(N=64 mean `5.30 ms`; N=240 mean `6.98 ms`)* | **44/64 (68.8%)**, **155/240 (64.6%)** *(77/168 missed, 0/32 AST swaps, 0/24 0-num laws)* |
| **Lean 4 / Coq / Isabelle / Z3** *(formal provers & SMT)* | Custom library *(no built-in SI scales, `degC^4`, or psig)* | Manual axioms | **Gold standard** *(full proofs)* | High friction *(brittle auto-formalization; no MCP)* | Seconds–minutes *(tactic / type authoring & proof compile)* | Not replaced for formal theorem proving or kernel verification *(qualitative)* |
| **Pint / `astropy.units` / Basic SI** *(unit-only checkers)* | Unit algebra *(integer SI fails `Re^0.8`, `ln`)* | None *(misses 7/7 kit & 32/32 AST swaps)* | None *(misses 30/30 Stage 5 defects)* | None built in *(post-hoc only)* | `p50 = 0.27–0.54 ms` *(surrogate baselines)* | **76/240 (31.7%)\*** Int-SI (`124` missed, **`24/64` false rej**); Dict+7D SI: `155/240` |
| **XGrammar / Outlines / Guidance** *(grammar decoders)* | Syntax / CFG only | None | None | Logit masking *(no MCP / cert)* | `0.60–0.96 ms` guard *(grammar-trie surrogate)* | **1/12 (8.3%)\*** live ONNX (`DistilGPT-2` & `GPT-2`, vs. `0/12` unconstrained) |
| **HRR / MAP VSA & Plain Dict + AST** *(binding baselines)* | None *(representation only)* | Dict+AST matches w/ same 5-stage rules | None alone *(needs Stage 5)* | Non-diff dict *(cannot backprop)* | Dict+AST `p50 = 1.39 ms` on N=240 *(CPU lookup)* | HRR **`1.0083`**, MAP **`1.0323`** L2 err at `K=64, d=16` (`0.331` / `0.256` min cos) |
| **Orthog-PhysGuard v0.2.6 (AReCoS LLC)** | **Exact $\mathbb{Q}^7$ SI** + ISO 80000-1 conventions, 176 units, BIPM `C`/`F`, gauge & affine | **Yes** (4 domains, CoolProp, `Cl(N,0)` + AST) | **Yes (opt-in Stage 5)**, **72 curated laws** *(32 benchmarked)* + Wikidata | **Yes** (free **10-tool MCP**, REST/Docker, Action, BPE trie, SHA-256 cert) | **`p50 = 1.07–1.81 ms`** routine *(Stage 5 opt-in `444.6 ms`)* | **64/64 · 240/240 (`168/168`) · 40/40 · 48/48 · 24 HVAC (`0/15`) · 12/12 ONNX** *(0 missed, 0 false rej, `Cl(N,0)` **`0.00e+00`** L2)* |

**Measured Engineering-Workflow & Orthogonal-Basis Takeaways:**
- **Selective CAS efficiency:** On unseen `N=64`, Orthog-PhysGuard runs in `p50 = 1.07 ms` (`mean = 2.71 ms`) vs. SymPy 1.14 CAS `4.01 ms` (`mean = 5.30 ms`) — **`1.96×` faster mean / `3.73×` faster p50**. On `N=240`, routine median is `1.81 ms` vs. `4.35 ms` (`2.40×` faster p50); mean rises to `132.4 ms` (`p95 = 587.0 ms`) only because 24 problems invoke opt-in Stage 5 SymPy law equivalence (`p50 = 444.6 ms`).
- **Low footprint & live generation guard:** Peak Python RAM is **`331.1 KB`** (500-eq fuzz) to **`388.2 KB`** (24-case HVAC + CoolProp). Zero-oracle 7D SI BPE prefix trie achieves **12/12 (100.0%)** on live local DistilGPT-2 and GPT-2 (`0.81 ms` / `0.72 ms` guard overhead) vs. **1/12 (8.3%)** grammar-only trie and **0/12** unconstrained.
- **Zero-proof-script live loop:** Verifies equation + JSON unit/role context locally at `$0.00` API cost (est. `$0.00127/prob` 1-retry LLM API overhead on `N=240`), ships with a free zero-dependency MCP plugin for Claude/Gemini/Codex, and emits SHA-256 Verification Certificates.
- **Honest orthogonal-basis edge:** Against non-orthogonal binding at `K=64, d=16`, Clifford `Cl(N,0)` achieves **`0.00e+00` L2 error** (`1.0000` min cosine) vs. HRR (`1.0083`) and MAP VSA (`1.0323`). On deterministic CPU checking alone with identical 5-stage rules, a plain Python `dict` + AST checker matches `240/240` slightly faster (`1.39 ms` vs. `1.81 ms`) — the unique value of `Cl(N,0)` + Cayley `SO(K)` is one unified, zero-interference, **differentiable** basis inside open-weight neural models where discrete hash tables cannot backpropagate.

*\*Note on baselines: SymPy 1.14 CAS, HRR, MAP VSA, and the plain `dict` + AST isolation baseline were executed directly (`benchmarks/results/unseen_240_benchmark.json`, `independent_cross_domain_and_baseline.json`, `exact_governing_law_benchmark.json`, `algebraic_capacity_and_binding.json`). Pint / `astropy.units` and XGrammar / Outlines / Guidance binaries were not run directly; rows report our Basic Integer-SI (`76/240`), Role-Set + 7D SI (`155/240`), and grammar-only BPE prefix-trie (`1/12`) surrogates. Lean 4 / Coq / Isabelle / Z3 are positioned qualitatively as the formal-verification gold standard.*

---

## 4 Reference Domain Evaluation Kits (48/48 Verified)

Run all four standalone domain evaluation kits on the shared core:
```bash
python evaluation_kit/run_all_kits.py
```

Consolidated results ([`evaluation_kit/consolidated_report.json`](evaluation_kit/consolidated_report.json), deterministic verification + scripted revision fixtures; optional `--live-llm` mode with zero reference-answer leakage):
- **Total:** **48 / 48 exact status matches (100.0%)**, **0 missed errors**, **0 false rejections**, **7 / 7 same-unit component-role swaps caught** (dimensional checking alone missed **7 / 7**), and **`0.00e+00` Clifford `Cl(N,0)` L2 error** across all 4 assemblies.

| Domain Kit | Package | Cases | Same-Unit Swaps Caught | `Cl(N,0)` L2 Err (vs HRR Matched) | Links |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **HVAC-R & Heat Transfer** | `thermo_hvac` | 12 / 12 | 1 / 1 (`Q_cond` vs `Q_evap` [W]) | `0.00e+00` (vs `0.984`) | [Kit](evaluation_kit/hvac_r/) · [JSON](evaluation_kit/hvac_r/reference_results.json) |
| **Mechanics & Structures** | `mechanics_structures` | 12 / 12 | 2 / 2 (`F_tip` vs `F_bolt` [N]) | `0.00e+00` (vs `0.927`) | [Kit](evaluation_kit/mechanics_structures/) · [JSON](evaluation_kit/mechanics_structures/reference_results.json) |
| **Electrical Circuits** | `electrical_circuits` | 12 / 12 | 2 / 2 (`I_b1` vs `I_b2` [A], nodes [V]) | `0.00e+00` (vs `1.002`) | [Kit](evaluation_kit/electrical_circuits/) · [JSON](evaluation_kit/electrical_circuits/reference_results.json) |
| **Fluid Systems** | `fluid_systems` | 12 / 12 | 2 / 2 (`P_1` vs `P_2`, `v_1` vs `v_2`) | `0.00e+00` (vs `0.983`) | [Kit](evaluation_kit/fluid_systems/) · [JSON](evaluation_kit/fluid_systems/reference_results.json) |

---

## One-Command Benchmark Reproduction & Pinned Dependencies

Core usage (`pip install .`) requires **zero third-party dependencies**. To reproduce every published benchmark suite against exact pinned versions ([`requirements-benchmarks.lock.txt`](requirements-benchmarks.lock.txt)):

```bash
pip install -r requirements-benchmarks.lock.txt
pip install --no-deps -e .

# 1. Verify all committed benchmark JSON artifacts & invariants (< 2s)
python reproduce_benchmarks.py --verify-only

# 2. Reproduce all deterministic suites & gates (or pass --full to include ONNX & neural ablations)
python reproduce_benchmarks.py --fast
python reproduce_benchmarks.py --full
```

*(Transparency note: the `N=24`, `N=48`, `N=64`, `N=40`, and `N=240` suites use **synthetic deterministic fixtures** with scripted revisions; Pint/`astropy.units` and XGrammar/Outlines rows report **surrogate baselines**; live decoding results use local DistilGPT-2 / GPT-2 ONNX. External validation on real engineer-supplied problems is organized below.)*

---

## Blind External-Engineer Evaluation Program (Recruiting 3–5 Engineering AI Teams)

Because synthetic fixtures cannot test natural-language context extraction or unseen real-world ambiguity, our top empirical priority is a **blind external evaluation** using real problems supplied and reviewed by engineers outside AReCoS:

- **Protocol:** [`evaluation_kit/blind_external_protocol/PROTOCOL.md`](evaluation_kit/blind_external_protocol/PROTOCOL.md) · **Submission Schema:** [`submission_template.json`](evaluation_kit/blind_external_protocol/submission_template.json) · **Success Criteria & Publication Terms:** [`PARTNER_EVALUATION_AGREEMENT.md`](evaluation_kit/blind_external_protocol/PARTNER_EVALUATION_AGREEMENT.md)
- **End-to-End 3-Way Harness ([`benchmarks/blind_external_eval_harness.py`](benchmarks/blind_external_eval_harness.py)):** Tests the complete pipeline from raw question through Stage-0 extraction of variables, units, assumptions, and component roles (scoring extraction fidelity & extraction-induced failures explicitly), comparing the exact same LLM across:
  1. **Unverified LLM** (single-shot),
  2. **Conventional `dict`-and-AST checker** with identical 5-stage rules, and
  3. **Complete Orthog-PhysGuard workflow** (diagnostics, bounded revision loop, tamper-evident SHA-256 certificates).
- **All 9 metrics measured:** errors caught, missed errors, false rejections, unresolved cases, correction success, context extraction fidelity, separated latencies (routine Stages 1–4 `p50`, opt-in Stage 5 `p50`, LLM `p50`, total `p50`), retry cost, and blinded engineer review time saved.

```bash
# Deterministic 6-problem protocol & extraction-fault self-test (no API key)
python benchmarks/blind_external_eval_harness.py --self-test

# Live blind evaluation on an external engineer cohort
ANTHROPIC_API_KEY=... python benchmarks/blind_external_eval_harness.py \
  --problems path/to/blind_cohort.json --provider anthropic --model claude-sonnet-4-20250514
```

*Interested engineering AI teams (with agreed upfront success criteria and named or anonymized publication permission): email **`info@arecos.net`** with subject `Orthog-PhysGuard Blind External Evaluation`.*

---

## Reproducible Benchmarks & Component Ablations

All deterministic suite metrics below match the committed raw JSON outputs verbatim (generated across `v0.2.0`–`v0.2.4` on Python `3.13.2`, NumPy `2.5.1`, PyTorch `2.16.0+cpu`, ONNXRuntime `1.30.0`, CoolProp `7.2.0`, SymPy `1.14.0`; re-running on `v0.2.6` reproduces every full-verifier pass/fail decision identically). Live-LLM results in Table #1 above were executed directly on `v0.2.6` (`ruleset 2026.12.v3`).

### 1. Deterministic 24-Case Verification & Live Local ONNX Decoding
Script: [`benchmarks/hvac_comprehensive_benchmark.py`](benchmarks/hvac_comprehensive_benchmark.py) · Raw JSON: [`benchmarks/results/hvac_comprehensive_benchmark.json`](benchmarks/results/hvac_comprehensive_benchmark.json)

*Note: The 24-case table evaluates deterministic verification on pre-supplied synthetic fixtures and simulated revisions (no live LLM inference); latency measures routine verifier overhead only.*

| Method (`N = 24` Deterministic Fixtures: 15 Defective/Blocked, 9 Valid/Unverified) | Missed Errors | False Rejections | Scripted Corrected | Unresolved | Verifier Overhead |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Unverified Input Fixtures (no verifier)** | 15 / 15 | 0 | 0 | 0 | 0.00 ms |
| **2. Basic Dimensional Checker (integer SI only)** | 9 / 15 | 2 | 0 | 0 | 0.42 ms |
| **3. Grammar Constraints Only (algebraic syntax/tokens)** | 13 / 15 | 0 | 0 | 0 | 0.46 ms |
| **4. Complete Orthog-PhysGuard `v0.2` (+ CoolProp 7.2)** | **0 / 15** | **0** | **8 / 15** | **7 / 15** | **2.74 ms warm / 9.82 ms cold** *(388.24 KB peak)* |

**Component Ablation (`N = 24`):**
- Full `v0.2`: `0` missed, `0` false rejections (`2.74 ms`)
- Minus CoolProp: `1` missed (R410A impossible `h_dis < h_dis_s` compressor)
- Minus HVAC-R domain rules: `4` missed (Carnot, HX pinch, crossflow `F`, transient storage, 2-phase)
- Minus unit-scales / gauge / affine conventions & domain: `7` missed (`kW` vs `W`, `degC^4`, `psig/psig`)
- Basic integer-only SI checker: `9` missed, **`2` false rejections** (`Re^0.8 * Pr^0.4`, `ln(dT1/dT2)`)

**Live Local Pretrained ONNX Decoding (50,257-Token BPE Vocab, 6 Held-Out HVAC-R Prompts × 3 Runs):**

| Model & Decoding Mode | Exact String Acc | 7D SI Dim-Equiv Acc | Guard Overhead | Total LLM + Guard Latency |
| :--- | :---: | :---: | :---: | :---: |
| `Xenova/distilgpt2` — Unconstrained LLM | 0 / 6 (0.0%) | 0 / 6 (0.0%) | 0.00 ms | 1020.22 ms |
| `Xenova/distilgpt2` — Grammar Trie (all 6 unit strings) | 3 / 6 (50.0%) | 3 / 6 (50.0%) | 0.54 ms | 173.33 ms |
| **`Xenova/distilgpt2` — Deployment-Derived 7D SI Trie (zero oracle)** | **1 / 6 (16.7%)** | **6 / 6 (100.0%)** | **1.15 ms** | **373.35 ms** |
| `Xenova/distilgpt2` — Supplied-Constraint Trie (caller oracle) | 6 / 6 (100.0%) | 6 / 6 (100.0%) | 0.74 ms | 217.37 ms |
| `Xenova/gpt2` — Unconstrained LLM | 0 / 6 (0.0%) | 0 / 6 (0.0%) | 0.00 ms | 2913.93 ms |
| `Xenova/gpt2` — Grammar Trie (all 6 unit strings) | 2 / 6 (33.3%) | 2 / 6 (33.3%) | 1.67 ms | 1337.03 ms |
| **`Xenova/gpt2` — Deployment-Derived 7D SI Trie (zero oracle)** | **1 / 6 (16.7%)** | **6 / 6 (100.0%)** | **1.59 ms** | **1521.05 ms** |
| `Xenova/gpt2` — Supplied-Constraint Trie (caller oracle) | 6 / 6 (100.0%) | 6 / 6 (100.0%) | 1.86 ms | 1311.19 ms |

### 2. Identical-Payload Algebraic Capacity & Real Memory Accounting (`d = 16`)
Script: [`benchmarks/algebraic_capacity_and_binding_benchmark.py`](benchmarks/algebraic_capacity_and_binding_benchmark.py) · Raw JSON: [`benchmarks/results/algebraic_capacity_and_binding.json`](benchmarks/results/algebraic_capacity_and_binding.json)

| Method (`K = 64`, Identical 16D Payloads) | Recovery L2 Err | Min Cosine | Total Bytes (incl. Indices & Roles) | Tradeoff |
| :--- | :---: | :---: | :---: | :--- |
| **Clifford `Cl(N,0)` Sparse Blades (Ours)** | **0.00e+00** | **1.0000** | **16,896 B** *(depth-3: 16,384 B vs 33.55 MB dense TPR)* | Continuous, differentiable algebraic superposition |
| Sparse TPR *(exact baseline)* | 0.00e+00 | 1.0000 | 9,216 B | Exact on CPU; discrete sparse keys |
| Direct Role-Indexed Array *(exact baseline)* | 0.00e+00 | 1.0000 | 8,192 B | Fastest/smallest on CPU; non-differentiable lookup |
| HRR Circular Convolution *(matched floats)* | 1.0083 | 0.3313 | 532,480 B *(8,192 B superpos.)* | Crosstalk interference |
| MAP Bipolar VSA *(matched floats)* | 1.0323 | 0.2559 | 73,728 B *(8,192 B superpos.)* | Crosstalk interference |
| Non-Orthogonal Linear Projection | 0.9324 | 0.4398 | 40,960 B | Cross-role interference |

### 3. Verifier-DISABLED Internal LLM Structure Ablation (Strict Orthogonality Isolation, `K = 3` & `K = 6`)
Script: [`benchmarks/llm_internal_structure_ablation.py`](benchmarks/llm_internal_structure_ablation.py) · Raw JSON: [`benchmarks/results/llm_internal_structure_ablation.json`](benchmarks/results/llm_internal_structure_ablation.json)

<!-- README_ABLATION_START -->
*All 4 variants receive identical explicit `role_masks` (verified live sensitivity deltas: `0.35–1.79`); external verifier is completely OFF (3 seeds, 120 steps).*

| Variant (`Verifier OFF`, Identical `role_masks`) | Params | `K = 3` Unfamiliar Acc | `K = 6` Unfamiliar Acc | `K = 6` Reordered Unfam | `K = 6` CE Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline` *(role-conditioned FFN)* | 46,968 | 98.57% ± 1.25% | 84.51% ± 15.41% | 46.88% ± 11.27% | 0.4457 |
| `non_orth_projection` *(role-gated twin, no orthogonality)* | 47,736 | 100.00% ± 0.00% | 96.62% ± 3.63% | 33.72% ± 5.33% | 0.1206 |
| `hrr_hadamard_vsa` *(multiplicative role keys)* | 46,328 | 99.74% ± 0.23% | 99.22% ± 1.35% | 34.37% ± 8.73% | 0.0347 |
| **`orthog_subspace` *(fixed orthonormal + Cayley `SO(32)`)*** | **46,200** | **96.88% ± 0.79%** | **93.23% ± 1.48%** | **33.85% ± 6.99%** | **0.2809** |

> **Honest confound-free finding:** Once all variants receive identical explicit `role_masks`, `orthog_subspace` improves over `baseline` at `K=6` (`93.23% ± 1.48%` vs `84.51% ± 15.41%`, 10× tighter seed variance, fewest trainable parameters), while `non_orth_projection` (`96.62%`) and `hrr_hadamard_vsa` (`99.22%`) converge faster in 120 steps on this synthetic task and all 4 neural variants drop to `33%–47%` on unseen clause token reordering. Exact zero-crosstalk recovery (`0.00e+00`) is guaranteed by the algebraic `Cl(N,0)` role store (`OrthogonalStructureStore`), whereas learned neural layers remain sensitive to unseen token-order shifts.
<!-- README_ABLATION_END -->

### 4. Independent 64-Case Cross-Domain Suite vs. SymPy 1.14 CAS & Role-Set Baselines, Coupled Chains, 500-Eq Fuzz & 12-Prompt Cross-Domain ONNX
Script: [`benchmarks/independent_cross_domain_and_baseline_benchmark.py`](benchmarks/independent_cross_domain_and_baseline_benchmark.py) · Raw JSON: [`benchmarks/results/independent_cross_domain_and_baseline.json`](benchmarks/results/independent_cross_domain_and_baseline.json)

*Zero overlap with the 24-case HVAC suite or 48-case evaluation kits (`16` unseen cases × `4` domains, including `8` both-variables-present AST component swaps).*

| Method (`N = 64` Fresh Unseen 4-Domain Corpus) | Exact Matches | Missed Errors | False Rejections | Both-Vars AST Swaps | p50 / Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Unverified Pass-Through** | 16 / 64 (25.0%) | 44 / 44 | 0 | 0 / 8 | 0.00 / 0.00 ms |
| **2. Basic Integer-SI Checker** | 19 / 64 (29.7%) | 31 / 44 | 6 | 0 / 8 | 0.23 / 0.31 ms |
| **3. SymPy 1.14.0 CAS Baseline** *(rational SI + numeric)* | 44 / 64 (68.8%) | 16 / 44 | 0 | 0 / 8 | 4.01 / 5.30 ms |
| **4. Role-Set Dict + Rational 7D SI Baseline** | 44 / 64 (68.8%) | 16 / 44 | 0 | 0 / 8 | 0.42 / 0.80 ms |
| **5. Orthog-PhysGuard *(7D SI + Domain + `Cl(N,0)` AST; committed JSON, reproduced on `v0.2.6`)*** | **64 / 64 (100.0%)** | **0 / 44** | **0** | **8 / 8** | **1.07 / 2.71 ms** *(1.96× faster mean / 3.73× p50 vs SymPy)* |

- **Study B — Coupled 3-Equation Engineering Chains (`8` chains = `24` linked equations across 4 domains):** **8 / 8 exact (100.0%)** pinpointing upstream scale, yield, power, and pump efficiency defects with 0 false alarms.
- **Study C — 500-Equation Adversarial Fuzz & Stress Test:** **0 unhandled crashes**, `112.8 eq/s`, `p50 = 7.61 ms`, `p95 = 21.23 ms`, **`331.1 KB` peak RAM**.
- **Study D — 12 Unseen Cross-Domain Live Local ONNX Prompts (`4` domains × `Xenova/distilgpt2` & `Xenova/gpt2`):** Zero-oracle deployment-derived 7D SI trie achieved **12 / 12 (100.0%)** dimensional accuracy on both models (`0.81 ms` / `0.72 ms` guard overhead) vs. **0 / 12 (0.0%)** unconstrained LLM and **1 / 12 (8.3%)** multi-domain grammar trie.

### 5. Stage 5: Exact Symbolic Governing-Equation & Term-Level Law Verification (`N = 40`, Zero Numeric Values)
Script: [`benchmarks/exact_governing_law_benchmark.py`](benchmarks/exact_governing_law_benchmark.py) · Raw JSON: [`benchmarks/results/exact_governing_law_benchmark.json`](benchmarks/results/exact_governing_law_benchmark.json)

*Verifies exact physical terms, rational constants (`1/2`, `1/3`, `pi^2`, `2*g`), signs (`T1 - T2` vs `T1 + T2`), missing Bernoulli terms, spurious terms, and functional forms (`ln(dT1/dT2)` vs AMTD) across 32 canonical laws (`F = m*a`, `KE = 1/2 m v^2`, etc.) modulo algebraic rearrangements (`a = F/m`, `2*KE = m*v^2`) and unfamiliar symbol aliases — with **zero numeric inputs** (`30 / 30` defects pass 7D SI dimensional consistency!).*

| Method (`N = 40` Zero-Numeric Symbolic Physics Cases) | Exact Matches | Missed Defects | False Rejections | Exact Defect Class | p50 / p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Unverified Pass-Through** | 10 / 40 (25.0%) | 30 / 30 | 0 | — | 0.00 / 0.00 ms |
| **2. Dimensional Analysis Alone (7D SI)** | 10 / 40 (25.0%) | 30 / 30 | 0 | — | 0.44 / 1.12 ms |
| **3. Orthog-PhysGuard 4-Stage (no law check, no numbers)** | 10 / 40 (25.0%) | 30 / 30 | 0 | — | 0.72 / 2.59 ms |
| **4. Orthog-PhysGuard 5-Stage (`law_verifier.py`, 32 laws)** | **40 / 40 (100.0%)** | **0 / 30** | **0** | **30 / 30** *(6/6 per class)* | **444.6 / 3591.9 ms** *(opt-in SymPy)* |

> **Honest latency tradeoff:** Stage 5 exact symbolic law checking uses exact SymPy rational algebra (`p50 = 444.6 ms`, `p95 = 3592 ms` on transcendental LMTD/conduction), whereas Stages 1–4 run in `p50 = 1.07 ms`. Stage 5 is therefore cleanly opt-in via `governing_law="..."` (or the `verify_governing_law` MCP tool) whenever exact governing-equation term verification is needed.

### 6. `N = 240` Previously Unseen Cross-Domain Benchmark, Clifford vs. AST Isolation & Retry Cost
Script: [`benchmarks/unseen_240_benchmark.py`](benchmarks/unseen_240_benchmark.py) · Raw JSON: [`benchmarks/results/unseen_240_benchmark.json`](benchmarks/results/unseen_240_benchmark.json)

*240 procedurally generated unseen problems (`60`/domain × `4` domains, `seed=20261224`): `64` valid, `168` defective (incl. `32` both-vars AST swaps and `24` zero-numeric symbolic law defects), and `8` unverified honest-boundary cases. Retry API cost assumes frontier hosted pricing (`$3/1M` input, `$15/1M` output); verifier runs locally at `$0.00`.*

| Method (`N = 240` Unseen Problems) | Exact Acc | Missed | False Rej | Unresolved | AST Swaps | Zero-Num Laws | p50 Latency | Est. Retry Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Unverified Output *(synthetic fixtures)*** | 64 / 240 (26.7%) | 168 / 168 | 0 | 0 | 0 / 32 | 0 / 24 | 0.00 ms | `$0.00000 / prob` |
| **2. Basic Integer-SI Checker** | 76 / 240 (31.7%) | 124 / 168 | 24 | 0 | 0 / 32 | 2 / 24 | 0.27 ms | `$0.00045 / prob` |
| **3. SymPy 1.14 CAS Baseline** | 155 / 240 (64.6%) | 77 / 168 | 0 | 8 | 0 / 32 | 0 / 24 | 4.35 ms | `$0.00055 / prob` |
| **4. Role-Set Dict + 7D SI Baseline** | 155 / 240 (64.6%) | 77 / 168 | 0 | 8 | 0 / 32 | 0 / 24 | 0.54 ms | `$0.00056 / prob` |
| **5. Conventional AST Dict + All Rules *(Clifford OFF)*** | 240 / 240 (100.0%) | 0 / 168 | 0 | 16 | 32 / 32 | 24 / 24 | 1.39 ms | `$0.00122 / prob` |
| **6. Complete Orthog-PhysGuard *(Cl(N,0) + All 5 Stages)*** | **240 / 240 (100.0%)** | **0 / 168** | **0** | **16** | **32 / 32** | **24 / 24** | **1.81 ms** | **`$0.00127 / prob`** |

> **Clifford vs. Conventional AST Isolation (Rows 5 vs. 6):** On classical CPU verification with identical rules, AST role-tree constraints, and Stage 5 governing laws, a plain dict-backed AST checker matches `240/240` slightly faster (`1.39 ms` vs. `1.81 ms`). The accuracy jump from `64.6%` to `100.0%` is driven by the 5-stage deterministic verifier + AST role-tree + governing-law engine; Clifford `Cl(N,0)` + Cayley `SO(K)` provides continuous, differentiable algebraic superposition (`0.00e+00` crosstalk) for open-weight neural models where discrete dicts cannot backpropagate.

**Downloadable Verification Certificates:** Call `report.to_certificate_html(variables=..., component_bindings=...)`, run `orthog-physguard verify ... --format certificate`, or click **Export Certificate** in the browser studio to export a print-to-PDF ready Verification Certificate with SHA-256 digest, stage-by-stage pass/fail/unverified table, and explicit unverified scope boundaries.

### 7. Turn-Key 40-Problem Live Frontier LLM Benchmark Harness (Claude, Gemini, GPT, Ollama)
Script: [`benchmarks/live_frontier_llm_benchmark.py`](benchmarks/live_frontier_llm_benchmark.py) · Launch & PyPI Guide: [`docs/RELEASE_AND_BENCHMARK_GUIDE.md`](docs/RELEASE_AND_BENCHMARK_GUIDE.md)

Evaluate **any live frontier or local LLM** (zero extra SDK installs — pure Python `urllib`) across 40 trap-laden engineering problems (10/domain × 4 domains: dimensional factors, unit scales/affine/gauge, domain 2nd-law bounds, same-unit AST swaps, and zero-numeric governing laws), comparing **Unverified Single-Shot LLM** vs. **LLM + Orthog-PhysGuard bounded retry loop**:

```bash
# Verify all 40 schemas & adversarial traps deterministically (no API key required — 40/40 pass)
python benchmarks/live_frontier_llm_benchmark.py --self-test

# Evaluate live on Claude, Gemini, OpenAI, OpenRouter, or local Ollama
ANTHROPIC_API_KEY=... python benchmarks/live_frontier_llm_benchmark.py --provider anthropic --model claude-sonnet-4-20250514
GEMINI_API_KEY=...    python benchmarks/live_frontier_llm_benchmark.py --provider gemini --model gemini-2.5-flash
OPENAI_API_KEY=...    python benchmarks/live_frontier_llm_benchmark.py --provider openai --model gpt-4o-mini
python benchmarks/live_frontier_llm_benchmark.py --provider ollama --model qwen2.5:14b
```

---

## How It Works

![Orthog-PhysGuard LLM Architecture Overview](docs/banner.png)

- **Product Spec, Guarantees & Honest Limits:** [`docs/PRODUCT_SPEC.md`](docs/PRODUCT_SPEC.md)
- **Commercial Roadmap (Milestones 1–7), Flagship Pre-Approval Workflow & 6-Week Joint Evaluation Offer:** [`docs/COMMERCIAL_ROADMAP_AND_PILOTS.md`](docs/COMMERCIAL_ROADMAP_AND_PILOTS.md) · [`examples/pre_approval_workflow.py`](examples/pre_approval_workflow.py)
- **Independent Clean-Room Reproduction Guide (University & Engineering Software Teams):** [`docs/INDEPENDENT_REPRODUCTION_GUIDE.md`](docs/INDEPENDENT_REPRODUCTION_GUIDE.md)
- **Standard Drop-In Repository Test Class (`OrthogPhysGuardTestCase` & MATLAB `testOrthogPhysGuardGate.m`):** [`docs/STANDARD_REPO_TEST_CLASS.md`](docs/STANDARD_REPO_TEST_CLASS.md)
- **Production Load, Concurrency & Bounded-Execution Telemetry (`v0.2.4`, Ruleset `2026.12.v1`):** [`benchmarks/results/production_load_benchmark.json`](benchmarks/results/production_load_benchmark.json) — Routine Stages 1–4 SDK `p50 = 1.503 ms` / `p95 = 4.147 ms` (`544.1 eq/s`, `253.1 KB` tracemalloc / `34.4 MB` RSS); opt-in Stage 5 symbolic `p50 = 240.5 ms` / `p95 = 1316.4 ms` (`75.5 MB` RSS, reported separately); live concurrent HTTP `ThreadingHTTPServer` `0` errors across `C = 1, 4, 8, 16` (`10.9–15.6 req/s`); hard bounds (`4096` chars, depth `64`, `500` batch items, HTTP `413` `> 1 MiB`) all verified.
- **Tutorial & Custom Rule-Authoring Guide:** [`docs/TUTORIAL_AND_RULE_AUTHORING.md`](docs/TUTORIAL_AND_RULE_AUTHORING.md)
- **Technical Preprint PDF (`v0.2.6` — 10 pages, 6 native vector TikZ/PDF figures, 4-discipline visual worked examples, deterministic suites & 384-step live-LLM pilot):** [`paper/OrthogPhysGuard_Preprint_2026.pdf`](paper/OrthogPhysGuard_Preprint_2026.pdf)

---

## 5-Minute Installation & Pre-Publish Integrity Gate

```bash
git clone https://github.com/AReCoS-LLC/orthogAndphysGuardLLM.git
cd orthogAndphysGuardLLM

# Install Python SDK (+ optional CoolProp refrigerant verifier & SymPy algebraic equivalence)
pip install -e ".[numpy,coolprop,sympy]"

# 1. Run all 4 domain evaluation kits (48 cases + Cl(N,0) swap detection)
python evaluation_kit/run_all_kits.py

# 2. Run the automated pre-publish integrity gate (P1-P5: Node.js browser demo, SDK, benchmarks, kits, claims)
python checks/publish_gate.py

# 3. Run CLI verifier on a supported algebraic equation
python -m orthog_physguard verify \
  --equation "Q_dot = h_conv*A_area*(T1 - T2)" \
  --vars '{"Q_dot":{"unit":"W","value":5000},"h_conv":{"unit":"W/(m^2*K)","value":50},"A_area":{"unit":"m^2","value":2},"T1":{"unit":"K","value":350},"T2":{"unit":"K","value":300}}'

# 4. Build & test native C++17 core + CLI
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure -C Release
```

---

## Module C2 — Slow Memory Governor (`GainScheduledKalmanMemoryGovernor`)

Companion estimation-theoretic state governor (`python/orthog_physguard/memory_governor.py`, covered under the same **`AGPL-3.0-only OR Commercial`** dual license; lazily imported so core `import orthog_physguard` remains zero-dependency) designed to protect persistent numerical engineering/HVAC agent state $x_t \in \mathbb{R}^d$ against unverified hallucinated spikes while immediately absorbing C1-verified (`Orthog-PhysGuard`) regime shifts:

- **First-principles formulation (zero clamps/patches):** Exact Joseph-form SPD Kalman covariance update ($P^+ = (I-K)P^-(I-K)^\top + K R K^\top$, matching exact information form to $10^{-10}$), exact prior diffusion $P_t = P_{t-1} + Q_{\text{nom}}$ on gated turns, C1-aware measurement noise ($R_{\text{ver}} \ll R_{\text{unv}}$), $\chi^2_d$ Mahalanobis outlier gate (`0.000` drift on isolated spikes), coherent-cluster confirmation with exact $(1 + 1/c)\sigma_{\text{unv}}^2 I$ variance factor, and calibrated Crosier (1988) MCUSUM with Page/GLR rank-1 directional covariance inflation.
- **20-Seed Empirical Verification ([`benchmarks/results/module_c2_governor_20seed.json`](benchmarks/results/module_c2_governor_20seed.json), [`docs/PREREGISTRATION_MODULE_C2_GOVERNOR.md`](docs/PREREGISTRATION_MODULE_C2_GOVERNOR.md)):**
  - **Pre-registered default (`k_confirm = 2`):** Passes the locked kill criterion across all 3 core regimes (`A–C`) and adversarial misspecified Regime `D` vs. all 7 baselines (including `C1`-aware Huber & RAG upgrades) at `p < 0.01` (`0.1384` / `0.7929` / `0.4273` / `0.6482` Pareto loss, `100%` spike rejection); fails Regime `E` (`3.1854`, 2-shot correlated hallucinations) as predicted by the exact breakdown law.
  - **Post-hoc burst-hardened arm (`k_confirm = 3`):** Beats all 7 baselines across **all 6 regimes (A–F)** at `p < 0.05` (and at `p < 0.01` on Regimes `A`, `C`, and `E`), including correlated 2-shot hallucinations (`0.4473`, `100%` rej vs. `c1_rag 0.8643`) and severe `3×` noise + ramp drift (`0.9479` vs. `mad_trimmed 1.1981`, `c1_rag 8.0010`), with a transparent `+0.11` to `+0.31` Pareto-loss lag tradeoff vs. `k = 2` in Regimes `B/C/D`.
- **Honest scope & exact breakdown law:** Verified on 4D numerical engineering/HVAC state vectors (not free-form text); exact sequential confirmation guarantee is **`k_confirm >= m + 1`** against $m$-shot identical correlated hallucinations (provided no unrelated out-of-gate draw falls inside the cluster radius within `cand_ttl` in-gate turns).

---

## Commercial Licensing, Domain Packages & Integration Support

`orthogAndphysGuardLLM` is **dual-licensed** by **[AReCoS LLC](https://arecos.net)**. Full terms, SLA response times, and fulfillment steps are in **[`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md)**.

| Tier | Scope | Includes | Price / Checkout |
| :--- | :--- | :--- | :---: |
| **Open-Source / Academic** | GNU AGPL-3.0 (`LICENSE`) | Full source, REST API, Dockerfile, 4 reference domain kits & eval suite | **Free** |
| **Commercial Developer Pro** | **1 developer** (< 10 employees) | Closed-source/SaaS/private Docker rights, all 4 maintained domain packages, 3-day SLA | **[$299 / yr (Stripe)](https://buy.stripe.com/4gMcN53q506jbY62U000000)** |
| **Commercial Team / Growth** | **≤ 10 developers** (≤ 50 employees) | Pro + **2 hrs guided LLM/REST integration**, all 4 domain packages + CoolProp updates, 1-day SLA | **[$2,500 / yr (Stripe)](https://buy.stripe.com/7sYdR9bWB4mz2nw52800001)** |
| **Enterprise Evaluation Pilot** | **Fixed-scope 2–4 week pilot** | AReCoS integrates into your engineering AI workflow, builds custom rules, & benchmarks on your own problems | **$5,000–$10,000** — [Contact `info@arecos.net`](mailto:info@arecos.net) |
| **Enterprise Unlimited** | **> 50 employees or > 10 devs** | Unlimited teams, custom rules & property bridges, air-gapped on-prem/vLLM, PO/W-9 & SLA | **[Contact `info@arecos.net`](mailto:info@arecos.net)** |

---

## Cite the Paper

Preprint: [Orthog-PhysGuard: Five-Stage Physical and Dimensional Verification of AI-Drafted Engineering Equations (v0.2.6)](https://arecos-llc.github.io/orthogAndphysGuardLLM/paper/) ([PDF](https://arecos-llc.github.io/orthogAndphysGuardLLM/paper/OrthogPhysGuard_Preprint_2026.pdf), DOI [10.5281/zenodo.25724221](https://doi.org/10.5281/zenodo.25724221)).

```bibtex
@misc{hussein2026orthogphysguard,
  author    = {Hussein, Ahmed},
  title     = {{Orthog-PhysGuard: Five-Stage Physical and Dimensional Verification of AI-Drafted Engineering Equations (v0.2.6)}},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25724221},
  url       = {https://doi.org/10.5281/zenodo.25724221}
}
```

---

*Copyright (c) 2026 Ahmed Hussein (AReCoS LLC).*
