# Evaluation Kit: Mechanics & Structures (`mechanics_structures`)

Reference application of the shared Orthog-PhysGuard **Clifford `Cl(N,0)` orthogonal structure core** and **7D rational SI verification engine** on a multi-component mechanical assembly (**cantilevered beam + pinned bracket + bolted flange**).

## Documented Assumptions
- Default regime: `regime="static"`, `elastic_regime=True` (linear Hookean material), `small_deflections=True`, `isotropic_homogeneous=True`.
- Yield / allowable stress check enforces `|sigma| <= sigma_y / SF` under elastic conditions; setting `elastic_regime=False` rejects linear elastic stress/strain-energy formulas.
- Dimensional-before-numerical gating prevents comparing incompatible units (e.g., `N/m^3` vs `Pa`).

## Orthogonal Core Demonstration
Binds 9 component–role pairs across the assembly, including **identical-unit variables belonging to different components**:
- `cantilever_beam.tip_force -> F_tip [N]` vs `bolted_flange.clamp_force -> F_bolt [N]`
- `cantilever_beam.root_moment -> M_wall [N*m]` vs `pinned_bracket.local_moment -> M_bracket [N*m]`
- `cantilever_beam.bending_stress -> sigma_b [Pa]` vs `bolted_flange.axial_stress -> sigma_bolt [Pa]`

Dimensional checking alone passes `M_wall = F_bolt * L_beam` and `sigma_b = M_bracket * c_dist / I_xx` because the units match; orthogonal `Cl(N,0)` role recovery catches both swaps with zero crosstalk.

## Run
```bash
python evaluation_kit/mechanics_structures/demo.py
# Optional real-LLM workflow (no reference answers passed to LLM):
OPENAI_API_KEY=... python evaluation_kit/mechanics_structures/demo.py --live-llm
```
