---
name: verify-engineering
description: Deterministically verify engineering equations, SI units, numerical calculations, domain physics laws (HVAC-R, mechanics, electrical circuits, fluid systems), and Clifford Cl(N,0) same-unit component-role bindings using the Orthog-PhysGuard MCP tools.
---

# Orthog-PhysGuard Engineering Verification Skill

Whenever you derive, propose, or review an algebraic engineering equation or calculation across **HVAC-R / heat transfer**, **mechanics & structures**, **electrical circuits**, or **fluid systems**, verify it with the `orthog-physguard` MCP server before presenting the final answer.

## Standard Workflow (Generate → Verify → Revise → Recheck)

1. **Collect explicit variable definitions & SI units:**
   Never guess undefined symbols. List every symbol in the equation with its exact unit (e.g., `"W"`, `"W/(m^2*K)"`, `"barg"`, `"psig"`, `"degC"`, `"mA"`, `"kOhm"`, `"uF"`, `"mH"`) and numeric value when available.
2. **Call `verify_engineering_equation`:**
   - Pass `equation`, `variables`, `domain` (`thermo_hvac` | `mechanics_structures` | `electrical_circuits` | `fluid_systems`), and any explicit `assumptions`.
   - When multiple components share the **same physical unit** (for example `F_tip [N]` vs `F_bolt [N]`, `Q_evap [W]` vs `Q_cond [W]`, `I_b1 [A]` vs `I_b2 [A]`, `P_1 [Pa]` vs `P_2 [Pa]`), also pass `role_bindings` and `role_slot_constraints` (or call `verify_role_bindings`) so Clifford `Cl(N,0)` AST verification catches same-unit swaps that dimensional checking alone misses.
   - When checking whether an equation matches a **canonical governing physics law** (72 curated textbook laws: `F = m*a`, `KE = (1/2)*m*v^2`, Bernoulli, counterflow LMTD, cantilever deflection, Euler buckling, Ohm's law, Darcy-Weisbach, Fourier conduction, Carnot COP, zeotropic dew superheat & bubble subcooling, supercritical gas-cooler balance, moist-air enthalpy, coil sensible/latent SHR, capacitor/inductor energy, RLC resonance, drag force, Mach number, Hagen-Poiseuille, orifice valve flow, etc.) — especially when **no numeric values** are given — pass `governing_law` (or call `verify_governing_law` directly with optional `symbol_map`) to verify exact rational constants, signs, physical terms, and functional forms modulo algebraic rearrangement!
   - When an equation or unit/constant is **not hardcoded** in the 72 curated core laws or built-in units, call `lookup_governing_law` (resolving from Wikidata `P2534`/`P7235`/`P4020` with automatic 7D SI self-verification and SHA-256 caching) or `lookup_unit_or_constant` (BIPM 2022 SI prefixes, NIST CODATA 2022 355 constants, UCUM v2.3, QUDT 2,606 physical units), or set `allow_external_lookup: true` on `verify_governing_law` / `verify_engineering_equation`. Use `sync_knowledge_sources` to pre-cache UCUM/QUDT/CODATA or load custom JSON packs offline.
3. **Interpret the separated stages honestly:**
   - `VERIFIED`: Syntax, 7D rational SI dimensions, independent numeric recomputation, and stated domain rules all passed. Still note any unstated physical assumptions.
   - `ERROR_DETECTED`: Read the exact diagnostic (`dimensions`, `numerical`, `physical_constraints`, `governing_law`), revise the equation from first-principles physics and mathematics, and re-run `verify_engineering_equation` (max 3 retries).
   - `DIMENSIONALLY_CONSISTENT_UNVERIFIED`: Do **not** claim full physical proof; clearly tell the user what remains unverified (e.g., an arbitrary dimensionless multiplier or missing operating-point values).
   - `MISSING_DEFINITIONS`: Ask the user for the missing symbol units or define them explicitly before rechecking.
   - `UNSUPPORTED_EXPRESSION`: State honestly that symbolic calculus/non-algebraic operators fall outside the supported algebraic verifier.
4. **For coupled derivations, code files, or multi-equation audits:**
   - Call `verify_equation_chain` to verify coupled multi-step derivations with automatic SI handoff propagation and upstream-failure blocking.
   - Call `verify_code_or_document` to audit inline `physguard:` annotated equations in Python, MATLAB, C++, LaTeX, or Markdown files in one shot.
   - Call `verify_engineering_batch` for independent multi-equation audit summaries.
