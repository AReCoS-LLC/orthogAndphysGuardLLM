# Orthog-PhysGuard Buyer & Engineering Evaluation Kit

This self-contained evaluation kit lets engineering teams verify `orthogAndphysGuardLLM` on realistic heat-transfer and HVAC-R workloads in under 5 minutes.

## 1. Quick Installation

```bash
git clone https://github.com/AReCoS-LLC/orthogAndphysGuardLLM.git
cd orthogAndphysGuardLLM
pip install -e ".[numpy,coolprop,sympy]"
```

*(Optional: add `torch` for PyTorch `SO(K)` orthogonal layer benchmarks and `onnx` for local DistilGPT-2 / GPT-2 constrained-decoding tests.)*

## 2. Run the Evaluation Commands

```bash
# A. Run the curated evaluation workloads (error caught, valid accepted, unverified flagged)
python evaluation_kit/run_eval_kit.py

# B. Run the flagship end-to-end HVAC-R workflow demonstration
python examples/flagship_hvac_workflow.py

# C. Run the full 24-case 4-way comparison & component ablation benchmark
python benchmarks/hvac_comprehensive_benchmark.py --skip-onnx

# D. Run the algebraic capacity & matched-resource binding benchmark (Clifford vs HRR/MAP/TPR)
python benchmarks/algebraic_capacity_and_binding_benchmark.py

# E. Run the verifier-disabled PyTorch internal-structure ablation (requires torch)
python benchmarks/llm_internal_structure_ablation.py
```

## 3. Included Files
- [`sample_workloads.json`](sample_workloads.json) — 6 representative engineering workloads (convection missing area, valid LMTD, Carnot violation, gauge pressure ratio error, transient missing storage, unverified multiplier).
- [`run_eval_kit.py`](run_eval_kit.py) — Executable runner printing pass/fail vs expected status and generating reviewable Markdown reports.
- [`expected_outputs.md`](expected_outputs.md) — Exact expected outcomes for every workload and benchmark.
- [`FEEDBACK_FORM.md`](FEEDBACK_FORM.md) — Short structured feedback form for pilot evaluators to send to `info@arecos.net`.
