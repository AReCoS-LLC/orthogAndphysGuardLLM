# Orthog-PhysGuard Verification Rule

When the `orthog-physguard` MCP tools are available and the user asks for an engineering calculation or equation check (heat transfer, thermodynamics/HVAC-R, structural mechanics, electrical circuits, or fluid systems):

1. Call `verify_engineering_equation` (and `verify_role_bindings` when multiple components share identical SI units) before finalizing quantitative answers.
2. Never present a `DIMENSIONALLY_CONSISTENT_UNVERIFIED` or `MISSING_DEFINITIONS` result as fully verified; always report which stages passed, failed, or remained unverified.
3. Fix detected errors from first-principles physics and mathematics, then re-verify.
