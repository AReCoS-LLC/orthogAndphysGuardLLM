# Evaluation Kit: Electrical Circuits (`electrical_circuits`)

Reference application of the shared Orthog-PhysGuard **Clifford `Cl(N,0)` orthogonal structure core** and **7D rational SI verification engine** on a **2-node / 3-branch DC resistor network** (12 V source, series `R1`, parallel branches `R2` and `R3`).

## Documented Assumptions
- Default regime: `regime="dc_steady"`, `linear_dc=True` (ohmic passive resistors), `lumped_elements=True`, `passive_resistors=True`.
- Verifies Ohm's law, Kirchhoff's Current Law (KCL) at Node A, Kirchhoff's Voltage Law (KVL) around loops, passive power conservation (`P_diss <= P_src`), and unit-scale consistency (`mA`, `kOhm`, `mW`, `V`).
- Setting `linear_dc=False` rejects constant-resistance Ohm's law on nonlinear semiconductor elements.

## Orthogonal Core Demonstration
Binds 10 node/branch–role pairs including **identical-unit variables on different nodes/branches**:
- `source.voltage -> V_src [V]` vs `node_A.voltage -> V_nodeA [V]` vs `resistor_R1.voltage_drop -> V_R1 [V]`
- `source.current -> I_src [A]` vs `branch_1.current -> I_b1 [A]` vs `branch_2.current -> I_b2 [A]`

Catches swapped branch currents (`P_R2 = I_b2^2 * R_2`) and swapped node voltages (`I_b2 = V_src / R_3`) that pass dimensional verification alone.

## Run
```bash
python evaluation_kit/electrical_circuits/demo.py
# Optional real-LLM workflow (no reference answers passed to LLM):
OPENAI_API_KEY=... python evaluation_kit/electrical_circuits/demo.py --live-llm
```
