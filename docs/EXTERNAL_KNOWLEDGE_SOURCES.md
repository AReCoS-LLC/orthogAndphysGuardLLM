# Authoritative External Knowledge Sources (Units, Constants & Governing Laws)

Orthog-PhysGuard no longer requires manually hardcoding every physical unit, fundamental constant, or governing equation. Instead, it connects to **authoritative, machine-readable global standards and open knowledge graphs** through a layered, zero-dependency, SHA-256-cached resolver (`orthog_physguard.sources.KnowledgeHub`).

---

## 1. Layered Resolution Architecture (Offline-First & Air-Gap Safe)

| Layer | Units & Physical Constants | Governing Equations | Latency & Network |
| :--- | :--- | :--- | :--- |
| **1. Built-in Curated Core** | 160+ atomic units + **BIPM 2022 SI Prefix Algebra** (all 24 official decimal prefixes `Q..q` across 40 SI/metric roots; excludes US Customary imperial units to prevent `MBTU` ambiguity) + **NIST CODATA 2022** bundled snapshot (355 fundamental physical constants, 355/355 exact SI dims) | 72 curated first-principles governing laws across 4 engineering domains | `< 0.1 ms` · **100% offline** |
| **2. Local SHA-256 Cache & Custom Packs** | Synced **UCUM v2.3** (`320` units, `257` linear SI + compositional algebra; refuses non-linear & `isArbitrary` units) & **QUDT** (`2,606` linear/affine physical units with exact 7D SI dimension vectors; excludes currencies & logarithmic loudness) + organization JSON packs | Cached **Wikidata** / **TheorIA** laws + organization JSON packs | `< 1 ms` · **100% offline** |
| **3. Opt-In Live External Lookup** | Live sync/resolve from **NIST CODATA**, **UCUM (`ucum-essence.xml`)**, and **QUDT (`VOCAB_QUDT-UNITS-ALL.ttl`)** | Live lookup from **Wikidata (`P2534` / `P7235` / `P9758` / `P4020`)** and **TheorIA** | Opt-in only (`allow_external_lookup=True` or `--online`); blocked when `ORTHOG_PHYSGUARD_OFFLINE=1` |

---

## 2. Trust Tiers & First-Principles Self-Verification (Never Blindly Trust External Data)

Community knowledge graphs such as Wikidata can contain non-SI conventions (e.g., CGS Gaussian electromagnetism), differential/vector equations outside algebraic scope, or occasional source errors. Orthog-PhysGuard enforces four strict safeguards:

1. **Explicit Algebraic Scope Refusal:** `sources/latex_parser.py` normalizes scientific LaTeX (including legacy TeX `{\rm ...}` font switches and `{A \over B}` fractions) while refusing ODEs (`\frac{dp}{dt}`, `{dp \over dt}`), PDEs (`\partial`, `\nabla`), integrals (`\int`, `\oint`), vectors (`\vec`, `\hat`), matrices, discrete sums/products/limits, and non-equality relations (`\approx`, `\propto`, `\le`, `\ge`) honestly rather than silently stripping operators.
2. **Automatic 7D Rational SI Self-Check & 1-Hop Ontology Resolution:** When Wikidata supplies `P7235 -> P9758` symbols, Orthog-PhysGuard resolves exact 7D SI dimensions from direct `P4020` ISQ dimensions, 1-hop authoritative ontology links (`P111` measured physical quantity, `P279` subclass, `P8111`/`P1181` unit `P7825` UCUM code, and exact `P31=Q173227` NIST CODATA 2022 constants — never guessing overloaded single-letter symbols like $h$, $G$, or $c$). Across multi-`P2534` items, all supported formulas are checked and ranked so SI-valid formulas are preferred over CGS forms:
   - `external_dimensionally_verified` (`dimensional_self_check="passed"`): All symbols carry verified 7D SI dimensions and LHS = RHS closes identically (and only 7D-SI-verified chained alternates are exposed).
   - `external_dimension_mismatch_rejected` (`dimensional_self_check="failed"`): Dimensional mismatch detected (e.g., CGS convention or broken entry) — **Orthog-PhysGuard refuses to verify against it** (`defect_type="external_source_dimension_error"`).
   - `external_unverified_dimensions` (`dimensional_self_check="unverified"`): Partial ISQ metadata on Wikidata — explicitly surfaced to the engineer.
3. **Non-Linear Unit Honesty (UCUM):** Affine temperatures (`Cel`, `[degF]`) carry exact affine offsets, while non-linear logarithmic units (`dB`, `B`, `Np`, `[pH]`) raise explicit errors rather than faking linear scale factors.
4. **Tamper-Evident SHA-256 Local Cache:** Every cached unit table and equation stores its `payload_sha256`, `raw_sha256`, `source_url`, and Wikidata `lastrevid`; tampered cache files are automatically rejected.

---

## 3. Quick Usage (Python SDK, CLI, MCP & REST API)

### Sync Authoritative Standards Locally (Once, for Fast Offline Use)
```bash
orthog-physguard sync-sources --sources codata,ucum,qudt
```

### Look Up Units, NIST CODATA Constants, or Un-Hardcoded Laws
```bash
# Offline BIPM SI prefixes & NIST CODATA 2022 constants (355 constants)
orthog-physguard lookup-unit "nm"
orthog-physguard lookup-unit "sigma_SB"
orthog-physguard lookup-unit "[Btu_IT]/h" --online    # UCUM v2.3
orthog-physguard lookup-unit "DARCY" --online         # QUDT (2,606 physical units)

# Resolve un-hardcoded equations from Wikidata (with automatic 7D SI self-check)
orthog-physguard lookup-law "Coulomb's law" --online
orthog-physguard lookup-law "Snell's law" --online
orthog-physguard lookup-law "Tsiolkovsky rocket equation" --online
```

### Verify an Un-Hardcoded Equation via Stage 5 SymPy
```python
from orthog_physguard import verify_governing_law

# Not hardcoded — resolved from Wikidata Q83152, 7D SI self-checked, cached with SHA-256:
res_ok = verify_governing_law(
    "F * r^2 = q_1 * q_2 / (4 * pi * eps_0)",
    "Coulomb's law",
    allow_external_lookup=True,
)
assert res_ok.status == "passed"
assert res_ok.law_source == "wikidata"
assert res_ok.law_dimensional_self_check == "passed"

# Catches missing 4*pi factor automatically:
res_bad = verify_governing_law(
    "F = q_1 * q_2 / (eps_0 * r^2)",
    "Coulomb's law",
    allow_external_lookup=True,
)
assert res_bad.status == "failed"
assert res_bad.defect_type == "constant_factor"
```

### Load a Custom Organization / Handbook JSON Pack
```bash
orthog-physguard sync-sources --sources codata --pack path/to/handbook_pack.json
```
See [`python/orthog_physguard/sources/custom_pack.py`](../python/orthog_physguard/sources/custom_pack.py) for the `schema_version: "1.0"` JSON format.

### Air-Gap / Zero-Network Enforcement
Set `ORTHOG_PHYSGUARD_OFFLINE=1` (and optionally `ORTHOG_PHYSGUARD_CACHE_DIR=/path/to/preseeded_cache`) in Docker or CI to hard-block all outbound HTTP calls while still using BIPM SI prefixes, NIST CODATA 2022, curated core laws, custom packs, and any pre-synced SHA-256 caches.
