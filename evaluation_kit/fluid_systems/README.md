# Evaluation Kit: Fluid Systems (`fluid_systems`)

Reference application of the shared Orthog-PhysGuard **Clifford `Cl(N,0)` orthogonal structure core** and **7D rational SI verification engine** on a **pump-and-pipe fluid network** with elevation change, pump head, and Darcy-Weisbach friction losses.

## Documented Assumptions
- Default regime: `incompressible=True`, `steady_flow=True`, `inviscid=False` (viscous pipe flow requires friction head loss `h_f` when non-zero), `flow_regime="turbulent"`.
- Verifies extended Bernoulli head balance, Darcy-Weisbach head loss, incompressible continuity, 2nd-law pump shaft vs hydraulic power (`P_shaft >= P_hyd`), and laminar/turbulent Reynolds regime validity (`f = 64/Re` rejected for `Re > 4000`).

## Orthogonal Core Demonstration
Binds 10 pump/pipe–role pairs including **identical-unit variables on distinct stations**:
- `pump_suction.pressure -> P_suc [Pa]` vs `pump_discharge.pressure -> P_dis [Pa]`
- `pipe_1.velocity -> v_1 [m/s]` vs `pipe_2.velocity -> v_2 [m/s]`
- `pipe_1.elevation -> z_1 [m]` vs `pipe_2.elevation -> z_2 [m]` vs `pump.added_head -> H_p [m]` vs `pipe_network.head_loss -> h_f [m]`

Catches swapped pipe velocities (`v_2` used in Pipe 1 head loss) and swapped suction/discharge pressures (`P_dis` used in static suction head) that pass dimensional verification alone.

## Run
```bash
python evaluation_kit/fluid_systems/demo.py
# Optional real-LLM workflow (no reference answers passed to LLM):
OPENAI_API_KEY=... python evaluation_kit/fluid_systems/demo.py --live-llm
```
