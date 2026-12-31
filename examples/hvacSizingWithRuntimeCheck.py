#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""HVAC sizing script with Orthog-PhysGuard checking every equation at the calculation step.

Picture an AI assistant that wrote this sizing script (air-handler coil load -> chilled-water flow ->
pump power -> motor current) in the units the project uses (cfm, degF, gpm, psi, kW). Each equation is
declared as text next to the code that computes it, and ``CalcSession`` checks it with the actual inputs
and the computed result before the number moves on.

Three runs:
  A. correct script                          -> 4/4 steps verified, certificate bundle written
  B. wrong equation (degF difference used     -> step 2 rejected; steps 3-4 never run on the bad flow
     as if it were kelvin, missing 5/9)
  C. code drifts from its declared equation   -> step 3 rejected (numeric mismatch)
     (kW conversion /1000 forgotten in code)

Run:
    python examples/hvacSizingWithRuntimeCheck.py [--out calcRecord]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
PY_SRC = ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from orthog_physguard import CalcSession, PhysGuardRejection

CFM_TO_M3S = 0.00047194744320000004   # 1 cfm = 0.3048^3 / 60 m^3/s (exact)
GPM_TO_M3S = 6.30901964e-05           # 1 US gpm = 3.785411784e-3 / 60 m^3/s (exact)
PSI_TO_PA = 6894.757293168            # 1 psi = 0.45359237 * 9.80665 / 0.0254^2 Pa (12 sig figs, matches units.py)

DESIGN = {
    "V_air": 4000.0, "rho_air": 1.20, "cp_air": 1006.0, "T_return": 76.0, "T_supply": 55.0,   # cfm, kg/m^3, J/(kg K), degF
    "Q_lat": 9000.0,                                                                            # W latent load
    "rho_w": 999.0, "cp_w": 4190.0, "T_chwIn": 44.0, "T_chwOut": 56.0,                          # kg/m^3, J/(kg K), degF
    "dp_pump": 30.0, "eta_pump": 0.70, "eta_motor": 0.90,                                        # psi, -, -
    "V_LL": 460.0, "pf_mot": 0.85,                                                               # V, -
}


def runSizing(calc: CalcSession, variant: str = "correct") -> dict:
    d = DESIGN
    # Step 1: sensible coil load (cfm, degF -> W)
    qSens = d["V_air"] * CFM_TO_M3S * d["rho_air"] * d["cp_air"] * (d["T_return"] - d["T_supply"]) * 5 / 9
    calc.check(
        "1 sensible coil load",
        "Q_sens = V_air * 0.00047194744320000004 * rho_air * cp_air * (T_return - T_supply) * 5 / 9",
        inputs={"V_air": (d["V_air"], "cfm"), "rho_air": (d["rho_air"], "kg/m^3"), "cp_air": (d["cp_air"], "J/(kg*K)"),
                "T_return": (d["T_return"], "degF"), "T_supply": (d["T_supply"], "degF")},
        output=("Q_sens", qSens, "W"),
    )

    # Step 2: chilled-water flow for the total coil load (W, degF -> gpm)
    qCoil = qSens + d["Q_lat"]
    if variant == "wrongEquation":
        # Typical slip: the degF temperature rise is used as if it were kelvin (5/9 missing), in code AND in the declared equation.
        eq2 = "V_chw = (Q_sens + Q_lat) / (rho_w * cp_w * (T_chwOut - T_chwIn)) / 6.30901964e-05"
        vChw = qCoil / (d["rho_w"] * d["cp_w"] * (d["T_chwOut"] - d["T_chwIn"])) / GPM_TO_M3S
    else:
        eq2 = "V_chw = (Q_sens + Q_lat) / (rho_w * cp_w * (T_chwOut - T_chwIn) * 5 / 9) / 6.30901964e-05"
        vChw = qCoil / (d["rho_w"] * d["cp_w"] * (d["T_chwOut"] - d["T_chwIn"]) * 5 / 9) / GPM_TO_M3S
    calc.check(
        "2 chilled-water flow",
        eq2,
        inputs={"Q_sens": (qSens, "W"), "Q_lat": (d["Q_lat"], "W"), "rho_w": (d["rho_w"], "kg/m^3"),
                "cp_w": (d["cp_w"], "J/(kg*K)"), "T_chwIn": (d["T_chwIn"], "degF"), "T_chwOut": (d["T_chwOut"], "degF")},
        output=("V_chw", vChw, "gpm"),
    )

    # Step 3: pump electrical power (gpm, psi -> kW), decorator form
    @calc.equation(
        "P_pump = V_chw * 6.30901964e-05 * dp_pump * 6894.757293168 / (eta_pump * eta_motor) / 1000",
        units={"V_chw": "gpm", "dp_pump": "psi", "eta_pump": "1", "eta_motor": "1"},
        output=("P_pump", "kW"),
        stepName="3 pump electrical power",
    )
    def pumpPower(V_chw: float, dp_pump: float, eta_pump: float, eta_motor: float) -> float:
        watts = V_chw * GPM_TO_M3S * dp_pump * PSI_TO_PA / (eta_pump * eta_motor)
        return watts if variant == "codeDrift" else watts / 1000.0   # codeDrift: /1000 forgotten in code only

    pPump = pumpPower(vChw, d["dp_pump"], d["eta_pump"], d["eta_motor"])

    # Step 4: motor line current on a three-phase supply (kW -> A), verified in quantity mode
    # against the canonical Stage 5 governing law ``three_phase_real_power`` so sqrt(3) is proven symbolically
    # while Pass 2 still checks exact SI numeric agreement (catches a forgotten * 1000 in code).
    iLine = pPump * 1000.0 / (math.sqrt(3.0) * d["V_LL"] * d["pf_mot"])
    calc.check(
        "4 motor line current",
        "I_line = P_pump / (sqrt(3) * V_LL * pf_mot)",
        inputs={"P_pump": (pPump, "kW"), "V_LL": (d["V_LL"], "V"), "pf_mot": (d["pf_mot"], "1")},
        output=("I_line", iLine, "A"),
        domain="electrical_circuits",
        unitConvention="quantity",
        governingLaw="three_phase_real_power",
        lawSymbolMap={"P_pump": "P_3ph", "V_LL": "V_ll", "I_line": "I_line", "pf_mot": "PF"},
    )
    return {"Q_sens_W": qSens, "V_chw_gpm": vChw, "P_pump_kW": pPump, "I_line_A": iLine}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=None, help="Folder for the run A certificate bundle (default: a temp folder)")
    args = ap.parse_args(argv)
    outBase = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="physguardCalc_"))
    exitCode = 0

    print("=== Run A: correct sizing script ===")
    calcA = CalcSession("AHU-3 chilled-water sizing (run A)", domain="thermo_hvac")
    res = runSizing(calcA)
    for k, v in res.items():
        print(f"  {k:10s} = {v:,.4g}")
    print("  ", calcA.summary())
    bundle = calcA.writeBundle(outBase)
    print(f"  certificate bundle -> {bundle}")
    if calcA.summary()["verified"] != 4:
        exitCode = 1

    for label, variant, expectStep in (("B", "wrongEquation", "2 chilled-water flow"),
                                       ("C", "codeDrift", "3 pump electrical power")):
        print(f"\n=== Run {label}: {variant} ===")
        calc = CalcSession(f"AHU-3 chilled-water sizing (run {label})", domain="thermo_hvac")
        try:
            runSizing(calc, variant)
            print("  NOT CAUGHT: the run finished")
            exitCode = 1
        except PhysGuardRejection as exc:
            rec = exc.record
            print(f"  blocked at step '{rec.stepName}' before its result was used")
            for e in rec.errors[:2]:
                print(f"    - {e[:160]}")
            if rec.stepName != expectStep:
                exitCode = 1
        print("  ", calc.summary())
    return exitCode


if __name__ == "__main__":
    raise SystemExit(main())
