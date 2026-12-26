# Independent Clean-Room Reproduction Guide (Milestone 5)

This guide enables an **independent university research team** or **external engineering software team** to reproduce Orthog-PhysGuard's published benchmarks and production measurements **without direct assistance from AReCoS LLC**, and to publish their findings and limitations transparently.

---

## 1. Clean-Room Environment Setup

```bash
git clone https://github.com/AReCoS-LLC/orthogAndphysGuardLLM.git
cd orthogAndphysGuardLLM
git checkout v0.2.4

# Create an isolated virtual environment (Python 3.11–3.13)
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate

# Core engine verification requires ZERO third-party dependencies:
pip install --no-deps -e .
python -m unittest discover -s tests -v
```

To reproduce **all** published benchmark suites (including CoolProp refrigerant properties, Stage 5 SymPy symbolic laws, PyTorch neural ablation, and live local ONNX constrained decoding), install the pinned lockfile:

```bash
pip install -r requirements-benchmarks.lock.txt
pip install --no-deps -e .
```

---

## 2. One-Command Reproduction Modes

```bash
# Mode A: Verify committed raw JSON artifacts & lockfile integrity (< 2 s)
python reproduce_benchmarks.py --verify-only --out repro_verify_only.json

# Mode B: Re-run all deterministic verification suites, kits, load benchmark & gates (~2–4 min)
python reproduce_benchmarks.py --fast --out repro_fast.json

# Mode C: Full reproduction including live local ONNX GPT-2 decoding & neural ablations
python reproduce_benchmarks.py --full --out repro_full.json
```

---

## 3. Exact Metrics to Cross-Check Against Committed JSONs

| Suite | Artifact | Expected Exact Invariant | Expected Hardware-Dependent Range |
| :--- | :--- | :--- | :--- |
| **4 Domain Kits (`N=48`)** | `evaluation_kit/consolidated_report.json` | `48/48`, `0` missed, `0` false rej, `7/7` swaps | Latency varies by CPU (~5–20 ms/kit) |
| **Unseen 4-Domain (`N=240`)** | `benchmarks/results/unseen_240_benchmark.json` | Orthog `240/240`, Dict+AST `240/240`, SymPy `155/240`, Int-SI `76/240` | Routine p50 ~1–5 ms; Stage 5 mean depends on CPU |
| **64-Case + Chains + Fuzz** | `benchmarks/results/independent_cross_domain_and_baseline.json` | Orthog `64/64`, SymPy `44/64`, `8/8` chains, `0/500` crashes | Peak RAM ~300–500 KB |
| **Stage 5 Symbolic Laws (`N=40`)** | `benchmarks/results/exact_governing_law_benchmark.json` | `40/40`, `30/30` exact defect class vs `10/40` 7D SI alone | Opt-in SymPy p50 ~250–600 ms |
| **Algebraic Binding (`K=64, d=16`)** | `benchmarks/results/algebraic_capacity_and_binding.json` | `Cl(N,0)` L2 `= 0.00e+00`, min cos `= 1.0000` | HRR ~1.01, MAP ~1.03 L2 |
| **Production Load & Concurrency** | `benchmarks/results/production_load_benchmark.json` | `0` HTTP errors across `C=1,4,8,16`; `all_guards_passed: true` | Throughput & RSS scale with host CPU/OS |

---

## 4. Independent Reproduction Report Template

Independent teams are encouraged to open a GitHub Issue or Pull Request (or email `info@arecos.net`) using this concise template so both confirmations and limitations are published verbatim:

```markdown
# Independent Reproduction Report — Orthog-PhysGuard v0.2.4

- **Reproducing Team / Affiliation:** <University lab or engineering software company>
- **Date & Git Tag / Commit:** <YYYY-MM-DD / v0.2.4 / commit SHA>
- **Hardware & OS:** <CPU, RAM, OS, Python version>
- **Mode Executed:** `--verify-only` | `--fast` | `--full`
- **Direct AReCoS Assistance Used:** None (clean-room)

## Summary of Results
- Unit tests (`tests/`): <passed / total>
- Publish gate (`checks/publish_gate.py`): PASS / FAIL
- Exact accuracy invariants matched: YES / NO (list any discrepancy)
- Measured routine Stages 1–4 p50 / p95 latency: <X / Y ms>
- Measured opt-in Stage 5 symbolic p50 / p95 latency: <X / Y ms>
- Measured concurrent HTTP capacity (C=16): <X req/s, 0 errors>
- Measured CPU RAM footprint: <tracemalloc KB / RSS MB>

## Observed Limitations, Friction & Recommendations
1. <Installation, dependency, or platform friction observed>
2. <Domain/grammar/extraction edge cases discovered>
3. <Recommendations for engineering AI teams evaluating adoption>
```
