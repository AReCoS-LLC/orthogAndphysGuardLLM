# Evaluation Kit: HVAC-R & Heat Transfer (`thermo_hvac`)

Reference application of the shared Orthog-PhysGuard **Clifford `Cl(N,0)` orthogonal structure core** and **7D rational SI verification engine** for heat transfer and vapor-compression HVAC-R workflows.

## Documented Assumptions
- Default regime: `steady_state=True`, `adiabatic_shell=True`, `single_phase=True`, `flow_arrangement="counterflow"`.
- Explicit override supported for `regime="transient"` (requires storage term `dE_dt`) and non-counterflow HX (`F_lmtd` correction required).
- Numerical comparisons are strictly gated behind dimensional and unit-scale verification (`numerical="unverified"` whenever dimensions fail).

## Orthogonal Core Demonstration
Binds 7 component–role pairs (`evaporator.heat_rate -> Q_evap [W]`, `condenser.heat_rate -> Q_cond [W]`, `hx_hot_side.inlet_temp -> T_hot_in [K]`, `hx_cold_side.inlet_temp -> T_cold_in [K]`, etc.) into a single `Cl(N,0)` superposition, demonstrating `0.00e+00` L2 recovery error and catching same-unit role swaps (`Q_cond [W]` substituted for `Q_evap [W]`) that dimensional checking alone cannot detect.

## Run
```bash
python evaluation_kit/hvac_r/demo.py
# Optional real-LLM workflow (no reference answers passed to LLM):
OPENAI_API_KEY=... python evaluation_kit/hvac_r/demo.py --live-llm
```
