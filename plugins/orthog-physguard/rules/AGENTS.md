# Orthog-PhysGuard Verification Rule

When the `orthog-physguard` MCP tools are available and the user asks for an engineering calculation, multi-step derivation, or equation review (heat transfer, thermodynamics/HVAC-R, structural mechanics, electrical circuits, or fluid systems):

1. Call `verify_engineering_equation` (and `verify_role_bindings` when multiple components share identical SI units, or `verify_governing_law` across 50 canonical textbook laws when numeric values are absent) before finalizing quantitative answers.
2. For coupled multi-step derivations, call `verify_equation_chain` to verify SI output handoffs and block upstream contamination. For source files, Markdown specs, or LaTeX papers carrying `physguard:` annotations, call `verify_code_or_document`.
3. Never present a `DIMENSIONALLY_CONSISTENT_UNVERIFIED` or `MISSING_DEFINITIONS` result as fully verified; always report which stages passed, failed, or remained unverified.
4. Fix detected errors from first-principles physics and mathematics, then re-verify.
