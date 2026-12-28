# Real-World Unit Conventions, Gauge Pressure Algebra, and `C`/`F` SI Symbols (`v0.2.6`)

This document derives the first-principles mathematical rules implemented in `orthog_physguard` (`v0.2.6`, ruleset `2026.12.v3`) for handling non-coherent real-world engineering units, gauge pressures, affine temperatures, and the BIPM SI symbols `C` (coulomb) and `F` (farad).

---

## 1. Two Explicit Unit Conventions (ISO 80000-1 / BIPM SI Brochure §2.1)

Every physical quantity $Q$ is the product of a numerical value $\{Q\}$ and a unit $[Q]$:
$$Q = \{Q\}\,[Q], \qquad Q_{\text{SI}} = \phi_u(\{Q\}).$$
For linear units $\phi_u(v) = s_u \cdot v$ (exact BIPM/NIST scale factor $s_u > 0$). For affine temperature units $\phi_u(v) = (v + a_u) s_u + b_u$ (`degC`: $s=1, a=0, b=273.15\text{ K}$; `degF`: $s=\tfrac{5}{9}, a=-32, b=273.15\text{ K}$).

ISO 80000-1 distinguishes two fundamentally different kinds of equations:

1. **Quantity equations (`unit_convention="quantity"`, ISO 80000-1 §3.22):**
   Every variable symbol denotes a physical quantity $Q$ (carrying its unit internally). Because unit choice is merely a representation of the same physical quantity, the equation itself contains **no unit-conversion literals**:
   $$P_{\text{shunt}} = I_{\text{sense}}^2 R_{\text{shunt}} \qquad (I_{\text{sense}} = 150\text{ mA} = 0.15\text{ A},\; R_{\text{shunt}} = 2\,\Omega \implies P_{\text{shunt}} = 0.045\text{ W}).$$
   Verification checks 7D rational SI dimensions and evaluates numeric equality in coherent SI ($L(\mathbf{x}_{\text{SI}}) = R(\mathbf{x}_{\text{SI}})$). No "unit-scale mismatch" error is raised for mixed prefixes/units.

2. **Numerical-value equations (`unit_convention="numeric_value"`, default, ISO 80000-1 §3.25):**
   Every variable symbol denotes the plain numerical value $\{Q\}$ in its declared unit $[Q]$ — matching Python/MATLAB/Excel code and 60/60 live-LLM answers on real-world unit problems. Literal conversion factors must therefore equal the exact unit conversions:
   $$P_w = \left(\frac{I_{\text{mA}}}{1000}\right)^2 R_{\Omega}, \qquad \dot{Q} = \dot{V}_{\text{cfm}} \cdot 0.00047194745 \cdot \rho \, c_p \, (T_2 - T_1) \cdot \frac{5}{9}.$$
   Verification evaluates the equation directly on the raw numbers in their stated units ($L(\mathbf{x}_{\text{raw}}) = R(\mathbf{x}_{\text{raw}})$), without pattern-matching conversion factors. Any missing or wrong conversion factor (e.g., off by $1000\times$, $1.8\times$, $3.517\times$, $745.7\times$) fails the numeric residual check.

3. **Auto mode (`unit_convention="auto"`):**
   Accepts when dimensions and affine/gauge rules are consistent **and** numeric equality holds under either `quantity` or `numeric_value`, reporting which convention matched via `VerificationReport.unit_convention_matched` (`"coherent_si"`, `"quantity"`, or `"numeric_value"`).

### Why `"numeric_value"` Is the Default (Exact Mathematical Tradeoff)

Consider an equation with no conversion literals and mixed scales, such as `V_v = I_ma * R_ohm` (`V_v = 6 V`, `I_ma = 20 mA`, `R_ohm = 300 Ohm`) or `Q_kw = U * A * dT` (`Q_kw = 5 kW`, `U*A*dT = 5000 W`):
- Under **quantity calculus**, it is **true** ($6\text{ V} = 20\text{ mA} \times 300\,\Omega$).
- Under **numerical-value evaluation** (floating-point code/spreadsheets), it is a **$1000\times$ bug** ($6 \neq 20 \times 300 = 6000$).

Because `P_shunt = I_sense^2 * R_shunt` (`I_sense [mA]`) and `V_v = I_ma * R_ohm` (`I_ma [mA]`) are mathematically isomorphic, no deterministic verifier without a convention flag can accept one while rejecting the other. Defaulting to `unit_convention="numeric_value"` preserves strict detection of unscaled `kW = W` / `mA * Ohm = V` bugs in engineering code and coupled chains while accepting all correctly converted real-world unit equations; callers working in textbook quantity calculus select `unit_convention="quantity"` or `unit_convention="auto"`.

### Verification Without Numeric Values (Fail-Closed Seeded Sampling)

When numeric values are omitted (`VariableSpec.value is None`), `analyze_expression` samples $M = 3$ positive physical SI states $\mathbf{x}_{\text{SI}}^{(k)}$ using a deterministic seed derived from the equation and sorted variable names, maps each variable to its exact stated-unit raw value $\mathbf{x}_{\text{raw}}^{(k)} = \phi^{-1}(\mathbf{x}_{\text{SI}}^{(k)})$, and computes the residual scale factor $\kappa = (R(\mathbf{x}_{\text{raw}}) \cdot s_L) / R_{\text{strip}}(\mathbf{x}_{\text{SI}})$.

- **Under `numeric_value` (default, fail-closed):** When unit scales differ and no values are supplied, scales are accepted if $|\kappa - 1| \le \text{rel\_tol}$, or if $\kappa$ is fully explained by **dimensionless physical prefactors among the equation's own literals** (see *Literal attribution* below). Otherwise the equation is rejected. Any equation with $\kappa \neq 1$ — including wrong conversion factors whose error ratio is a small integer or unit fraction such as `V_m3s = V_cfm * 0.0283168466` ($\kappa = 60$), `L_in = L_ft * 3` ($\kappa = 0.25$), `t_s = t_min * 2` ($\kappa = 1/30$), or `V_m3h = V_m3s * 60` ($\kappa = 1/60$) — is **rejected** with a diagnostic naming $\kappa$ and instructing the caller to fix the conversion factor, supply numeric values, or provide a Stage 5 `governing_law` if a physical prefactor is present. Coherent-unit equations (unit-scale ratio $1$) keep standard behavior (prefactors are checked by Stage 3 with values or Stage 5 with a governing law).
- **Literal attribution (exact, no tolerance widening).** In a product-form equation the stripped evaluation removes every numeric literal $\ell_i$ that multiplies or divides a non-literal, so $\kappa = \prod_i \ell_i^{e_i}$, where $e_i$ is the literal's effective exponent: $\pm 1$ from `*` or `/`, multiplied by $p$ under `^p` and by $1/2$ or $1/3$ under `sqrt` or `cbrt`. Each literal is either a unit-conversion factor or a dimensionless physical prefactor such as $\sqrt{3}$, $1/2$, $5/384$ or $\pi/4$. The unit scales therefore balance if and only if some subset $P$ of the literals, read as physical prefactors, satisfies $\prod_{i\in P} |\ell_i|^{e_i} = |\kappa|$ within `rel_tol` at every seeded sample. The verifier searches the subsets exhaustively, for up to 20 literals, and keeps the smallest matching $P$. A match is accepted as `DIMENSIONALLY_CONSISTENT_UNVERIFIED`, and an unverified aspect names the literals that were read as physical prefactors. For example, `I_line = P_kW * 1000 / (sqrt(3) * V_LL * pf)` has $\kappa = 1/\sqrt{3}$, explained by `sqrt(3)`; `delta_mm = 5*q*L^4/(384*E*I)*1000` has $\kappa = 5/384$. The wrong-conversion cases above have no matching subset ($\kappa = 0.25$ against the single literal `3`), so they stay rejected.
- **Limits without values.**
  - A single literal that combines a conversion and a prefactor, such as `577.35` $= 1000/\sqrt{3}$, cannot be split, so the equation is rejected. Supply values, or write the factors separately.
  - A wrong conversion whose error ratio equals one of the equation's own literals is accepted as a prefactor reading. Example: `L_in = L_ft * 12 * 12` reads one `12` as a physical prefactor. It is still reported as unverified, never `VERIFIED`, and the aspect names the literal.
  - Absolute affine conversions without values (`T_K = T_C + 273.15`) are rejected because the additive offset is not a multiplicative literal. With values they verify.
  - With values, every one of these cases is decided by Stage 3.
- **Under `quantity` and `auto` without values (dimensions-only for pure-symbol equations):** When no numeric values are provided, `unit_convention="quantity"` (and `unit_convention="auto"` when no numeric conversion literals appear in the equation) reduces to a **dimensions-only check** — for example, `t_s = t_min` (`s` vs `min`, no values) is accepted as `DIMENSIONALLY_CONSISTENT_UNVERIFIED` under `quantity`/`auto`, whereas under the default `numeric_value` convention it is rejected with residual scale factor `60x`. Under `auto`, equations that *do* include conversion literals on mixed-scale units still fail closed unless $|\kappa - 1| \le \text{rel\_tol}$.

---

## 2. Exact Affine Temperature & Transducer Span Normalization

### Affine Temperature Map $T_{\text{K}} = s \cdot v + b$

Every temperature AST node tracks its exact affine-to-Kelvin map $(s, b)$:
- `K`: $(s=1,\; b=0)$ — absolute.
- `R`: $(s=\tfrac{5}{9},\; b=0)$ — absolute.
- `degC`: $(s=1,\; b=273.15\text{ K})$ — affine.
- `degF`: $(s=\tfrac{5}{9},\; b=273.15 - 32\cdot\tfrac{5}{9} = 255.3722\dots\text{ K})$ — affine.

Under arithmetic with a numeric literal $c$:
- $v' = v \pm c \implies T_{\text{K}} = s v' + (b \mp s c)$.
  - `T_C + 273.15`: $b' = 273.15 - 1 \cdot 273.15 = 0 \implies$ **exact absolute Kelvin**.
  - `T_F + 459.67`: $b' = (273.15 - 32\cdot\tfrac{5}{9}) - \tfrac{5}{9}(459.67) = 0 \implies$ **exact absolute Rankine**.
  - `(T_F - 32) * 5/9 + 273.15`: $b: 255.372 \to 273.15 \to 0$ and $s: \tfrac{5}{9} \to 1 \implies$ **exact absolute Kelvin**.
  - `T_C + 100` or `T_C^4`: $b' \neq 0 \implies$ remains affine and is **rejected** in powers, products, and thermodynamic state equations.
- $T_1 - T_2$ (same affine scale): $b$ cancels identically, yielding a temperature interval ($b' = 0$).

### Linear Transducer Calibration Span `(X - c_1) / c_2`

Industrial instrumentation signals (e.g., 4–20 mA loops: `p_meas = p_lo + (p_hi - p_lo) * (I_loop - 4) / 16`) subtract a zero-scale numeric literal and divide by a span numeric literal of the same implied dimension. The expression engine tracks `impliedLiteralDim` on `X ± c_1` and resolves it to dimensionless `[1]` **only** when divided by a nonzero numeric literal `c_2` (or literal difference `20 - 4`). Any bare literal added to a dimensional quantity without a normalizing span divisor (e.g., `Q_dot = h_conv * A_area * (T1 - T2) + 5`) is still rejected as a `DIMENSIONAL_ERROR`.

---

## 3. Exact Gauge Pressure Algebra ($p_g \equiv p_{\text{abs}} - p_{\text{atm}}$)

A gauge pressure reading is a **pressure difference relative to local atmospheric pressure**, analogous to a temperature difference:
$$p_g \equiv p_{\text{abs}} - p_{\text{atm}}, \qquad \Delta p_{g,\text{SI}} = \{p_g\} \cdot s_{p_g}.$$
Inside expression evaluation, a gauge variable carries its differential SI value $\Delta p_{g,\text{SI}}$ — the engine **never silently adds `101325 Pa`** when the user supplies their own `p_atm`.

| Operation | Physical Derivation | Verifier Decision |
| :--- | :--- | :--- |
| `p_g + p_atm` (gauge + absolute) | $(p_{\text{abs}} - p_{\text{atm}}) + p_{\text{atm}} = p_{\text{abs}}$ | **Valid** (returns absolute pressure; uses user's `p_atm`) |
| `p_g1 - p_g2` (gauge $-$ gauge) | $(p_1 - p_{\text{atm}}) - (p_2 - p_{\text{atm}}) = \Delta p$ | **Valid** (returns pressure difference) |
| `p_g * c` or `p_g / c` (scalar literal) | Unit rescaling, e.g., `p_tankGauge * 1000` (`kPag -> Pag`) | **Valid** (stays gauge pressure) |
| `p_g * A`, `V_dot * p_g`, `p_g / (rho * g)` | Net force/work/head across atmospheric boundary | **Valid** (mechanical differential; non-pressure, non-thermal) |
| `p_g1 + p_g2` | $p_1 + p_2 - 2 p_{\text{atm}}$ (double-subtracts $p_{\text{atm}}$) | **Rejected** (`Gauge pressure error`) |
| `p_g - p_abs` | Reference convention mismatch | **Rejected** (`Incompatible pressure reference conventions`) |
| `p_g1 / p_g2`, `(p_g1 + p_atm) / p_g2` | Pressure ratio requires absolute pressures | **Rejected** (`Gauge pressure misuse in '/'`) |
| `p_g^k` ($k \neq 1$) | Nonlinear/polytropic power requires absolute pressure | **Rejected** (`Gauge pressure misuse in exponentiation`) |
| `p_g * V / (R * T)` or `p_g * V = m * R * T` | Ideal-gas / thermal state equation ($\Theta$-coupled) | **Rejected** (`Gauge pressure misuse in thermodynamic state equation`) |

---

## 4. Parser Continuation & Analytical Prefactors

- **Parser continuation fix (`expr_engine.py`):** Removed early `return` statements inside the operator `while` loops of `parse_mul()` and `_parse_add_body()`. Semantic errors (e.g., gauge pressure in `y = p_g * b / c`) now record their diagnostic and continue consuming tokens so trailing operators never trigger a spurious `"Syntax error: Unexpected trailing token '/'"`.
- **Exact analytical prefactors (`HARD-C06`):** `_isAnalyticalConstant()` classifies exact integers ($|c| \ge 1$ with zero fractional part, no arbitrary upper bound), exact unit fractions $1/n$ ($n \in \mathbb{Z}_{\ge 2}$), exact $\pi/\sqrt{2}/\sqrt{3}$ constants, and Stage-3-verified `numeric_value` unit-conversion literals as analytical rather than arbitrary empirical multipliers. Whenever numeric values are provided, Stage 3 still verifies every integer/rational prefactor numerically (e.g., catching `5/384` vs `5/32` on `HARD-C06`), while non-integer empirical constants (`1.7`, `1.37`, `1.25`, `1.18`, etc.) continue to report `DIMENSIONALLY_CONSISTENT_UNVERIFIED`.

---

## 5. BIPM SI Symbols `C` (Coulomb) and `F` (Farad) & Compound-Unit Precedence

Per the BIPM SI Brochure (9th ed., Table 4):
- **`C`** is the coherent SI derived unit of electric charge, **coulomb** ($\mathrm{T}\mathrm{I}$, scale `1.0`, consistent with `uC`, `mC`, `nC`, `pC` and alias `coulomb`). Degrees Celsius is strictly **`degC`** and **`°C`**.
- **`F`** is the coherent SI derived unit of capacitance, **farad** ($\mathrm{M}^{-1}\mathrm{L}^{-2}\mathrm{T}^{4}\mathrm{I}^{2}$, scale `1.0`, consistent with `mF`, `uF`, `nF`, `pF` and alias `farad`). Degrees Fahrenheit is strictly **`degF`** and **`°F`**.
- **Compound-unit resolution precedence (`units.py`):** Exact local atomic units (Core $\to$ Dynamic $\to$ BIPM SI prefix) and local compound algebra over atomic tokens take precedence over whole-expression external parsers (UCUM/QUDT). This prevents external grammars such as UCUM—where bare `ft` denotes femto-tonne ($10^{-12}\text{ kg}$) rather than international foot (`[ft_i]`)—from silently overriding core engineering symbols in compound units (`ft/min`, `ft/s`, `ft/s^2`), while preserving UCUM/QUDT fallback for bracketed or dot-syntax forms (`[Btu_IT]/h`, `mm[Hg]`, `kg.m/s2`).
