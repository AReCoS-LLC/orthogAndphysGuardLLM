# Orthog-PhysGuard Verification Rule

When the `orthog-physguard` MCP tools are available and the user asks for an engineering calculation, multi-step derivation, or equation review (heat transfer, thermodynamics/HVAC-R, structural mechanics, electrical circuits, fluid systems, or general physics):

1. Call `verify_engineering_equation` (and `verify_role_bindings` when multiple components share identical SI units, or `verify_governing_law` when numeric values are absent) before finalizing quantitative answers.
2. When an equation or unit/constant is outside the 60 curated core laws or built-in units, call `lookup_governing_law` (Wikidata `P2534`/`P7235`/`P4020` + automatic 7D SI self-check) or `lookup_unit_or_constant` (BIPM 2022 SI prefixes, NIST CODATA 2022 355 constants, UCUM v2.3, QUDT 2,606 physical units) — or pass `allow_external_lookup: true` to `verify_governing_law` / `verify_engineering_equation`.
3. For coupled multi-step derivations, call `verify_equation_chain` to verify SI output handoffs and block upstream contamination. For source files, Markdown specs, or LaTeX papers carrying `physguard:` annotations, call `verify_code_or_document`.
4. Never present a `DIMENSIONALLY_CONSISTENT_UNVERIFIED`, `MISSING_DEFINITIONS`, or `external_dimension_mismatch_rejected` result as fully verified; always report which stages passed, failed, or remained unverified along with external source provenance.
5. Fix detected errors from first-principles physics and mathematics, then re-verify.
