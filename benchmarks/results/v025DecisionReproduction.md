# Decision-level reproduction on v0.2.5 (2026-12-27)

The committed JSON reports were generated with earlier releases (`software_manifest` / `version` fields):

| Report | Recorded version |
| :--- | :--- |
| `unseen_240_benchmark.json` | 0.2.2 |
| `independent_cross_domain_and_baseline.json` | 0.2.2 |
| `hvac_comprehensive_benchmark.json` | 0.2.0 |
| `algebraic_capacity_and_binding.json` | 0.2.0 |
| `llm_internal_structure_ablation.json` | 0.2.0 |
| `production_load_benchmark.json` | 0.2.4 (ruleset 2026.12.v1) |
| `evaluation_kit/consolidated_report.json` | 0.2.1 |
| `exact_governing_law_benchmark.json`, `heat_transfer_benchmark.json` | not recorded |

To check that the v0.2.5 code gives the same results, every deterministic suite was re-run on v0.2.5 with
`python reproduce_benchmarks.py --fast` (ONNX decoding and the neural ablation are skipped in this mode;
`heat_transfer_benchmark.py` is not part of the reproducer). Each regenerated report was then compared
with the committed one, field by field, ignoring timing, memory, token-cost and version fields.

| Suite | Non-timing fields that differ |
| :--- | :---: |
| 240-case unseen suite | 0 |
| 64-case cross-domain suite, chains, fuzz (ONNX study skipped) | 0 |
| 40-case governing-law suite | 0 |
| 24-case HVAC-R suite (ONNX study skipped) | 0 |
| Production load and bounded-execution guards (now ruleset 2026.12.v2; all guards passed) | 0 |
| K=64 algebraic binding | 0 |
| 4-domain evaluation kits: decisions (48/48, 7/7 swaps) | 0 |
| 4-domain evaluation kits: HRR / MAP matched-payload baseline errors | changed (see below) |

So every pass/fail decision reported in the paper is reproduced exactly by v0.2.5. Timings in the paper are
from the committed runs; timings re-measured on a busy workstation were slower and were not used.

The evaluation kits' matched-payload comparison (seeded, `seed=7`) gives different HRR and MAP errors on
v0.2.5 because the kit contents changed after v0.2.1:

| Kit | HRR L2, committed (v0.2.1) | HRR L2, v0.2.5 |
| :--- | :---: | :---: |
| electrical_circuits | 1.002 | 1.011 |
| fluid_systems | 0.983 | 1.174 |
| hvac_r | 0.984 | 1.279 |
| mechanics_structures | 0.927 | 0.780 |

The orthogonal store's own error stays 0.00e+00 in both runs. The committed kit reports were kept, and the
paper quotes both ranges.

Not re-run here: ONNX decoding studies, the neural ablation (`llm_internal_structure_ablation.json`), and the
heat-transfer suite.
