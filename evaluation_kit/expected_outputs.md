# Expected Outputs — Orthog-PhysGuard Evaluation Kit

Running `python evaluation_kit/run_eval_kit.py` should produce `6/6 workloads matched expected outcomes`:

| Workload | Expected Status | Key Stage Outcomes |
| :--- | :--- | :--- |
| `EVAL-01` Convection Missing Area | `ERROR_DETECTED` | `syntax=passed`, `dimensions=failed` (`W` vs `W/m^2`), `numerical=failed` |
| `EVAL-02` Counterflow HX LMTD | `VERIFIED` | `syntax=passed`, `dimensions=passed`, `numerical=passed`, `physical_constraints=passed` |
| `EVAL-03` 2nd-Law Carnot COP Violation | `ERROR_DETECTED` | `syntax=passed`, `dimensions=passed`, `numerical=passed`, `physical_constraints=failed` (`COP_c 8.5 > Carnot 6.875`) |
| `EVAL-04` Gauge Pressure Ratio (`psig/psig`) | `ERROR_DETECTED` | `syntax=passed`, `dimensions=failed` (gauge pressure misuse) |
| `EVAL-05` Arbitrary `1.7x` Multiplier | `DIMENSIONALLY_CONSISTENT_UNVERIFIED` | `syntax=passed`, `dimensions=passed`, `numerical=passed`, `physical_constraints=unverified` |
| `EVAL-06` Unsupported Calculus Integral | `UNSUPPORTED_EXPRESSION` | `syntax=unverified`, `dimensions=unverified`, `numerical=unverified`, `physical_constraints=unverified` |

Running `python benchmarks/hvac_comprehensive_benchmark.py --skip-onnx` should report `24/24` exact status matches, `0` missed errors, and `0` false rejections.
