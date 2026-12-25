# PyPI Release, Live LLM Evaluation & Community Launch Guide

Concise operational playbook for publishing `orthog-physguard` to PyPI, running the live frontier LLM benchmark on Claude / Gemini / GPT / Ollama, and announcing honestly to engineering and AI communities.

---

## 1. Publish `orthog-physguard` to PyPI (60 Seconds via Existing GitHub Action)

`.github/workflows/release.yml` is already wired to build the sdist + wheel, run `twine check`, publish to PyPI, and push the Docker image to GHCR whenever a `v*.*.*` tag is pushed:

1. Generate a PyPI API token at `https://pypi.org/manage/account/token/` and save it in GitHub repository secrets as **`PYPI_API_TOKEN`**.
2. Bump `version` in `pyproject.toml` and `python/orthog_physguard/__init__.py` (e.g. `0.2.3`), commit, and push a release tag:
   ```bash
   git tag v0.2.3
   git push origin v0.2.3
   ```
3. Once live, developers install and try Orthog-PhysGuard in two commands with **zero required dependencies**:
   ```bash
   pip install orthog-physguard
   orthog-physguard demo --cert-out verification_certificate.html
   ```
   Or connect directly as a free MCP server:
   ```bash
   claude mcp add orthog-physguard -- orthog-physguard mcp
   ```

---

## 2. Run the 40-Problem Live Frontier LLM Benchmark (Claude, Gemini, GPT, Ollama)

`benchmarks/live_frontier_llm_benchmark.py` uses pure Python stdlib HTTP (zero SDK installs) and evaluates **Unverified Single-Shot LLM** vs. **LLM + Orthog-PhysGuard 5-Stage Loop** across 40 trap-laden problems (`thermo_hvac`, `mechanics_structures`, `electrical_circuits`, `fluid_systems`):

```bash
# Schema + adversarial-trap self-test (zero API key)
python benchmarks/live_frontier_llm_benchmark.py --self-test

# Live Anthropic Claude
ANTHROPIC_API_KEY=... python benchmarks/live_frontier_llm_benchmark.py --provider anthropic --model claude-sonnet-4-20250514

# Live Google Gemini
GEMINI_API_KEY=... python benchmarks/live_frontier_llm_benchmark.py --provider gemini --model gemini-2.5-flash

# Live OpenAI GPT
OPENAI_API_KEY=... python benchmarks/live_frontier_llm_benchmark.py --provider openai --model gpt-4o-mini

# Live Local Ollama (zero API cost)
python benchmarks/live_frontier_llm_benchmark.py --provider ollama --model qwen2.5:14b
```

Each run writes a reproducible JSON transcript to `benchmarks/results/live_llm_<provider>_<model>.json` and prints a GitHub-ready Markdown table.

---

## 3. Honest Community Launch Templates (Zero Hype, 100% Verified Numbers)

### A. Show HN (Hacker News)
- **Title:** `Show HN: Orthog-PhysGuard – 5-stage deterministic physics/SI/AST verifier & free MCP plugin for Engineering AI`
- **Body:**
  > LLMs are great at drafting engineering math, but they fail silently on five specific classes of bugs that unit libraries or syntax decoders miss: missing geometric factors (`W` vs `W/m^2`), unit-scale/gauge/affine traps (`kW` vs `W`, `degC^4`, `psig/psig`), 2nd-law bounds (`COP > Carnot`, `eta_p > 1`, `SF < 1`), same-unit component swaps (`F_bolt [N]` swapped into `F_tip [N]` even when both appear in the same equation), and missing dimensionless prefactors (`KE = m*v^2` missing `1/2`, `P_cr = E*I/L^2` missing `pi^2`).
  >
  > I built **Orthog-PhysGuard** — a zero-dependency Python/C++17 verifier and free `stdio` MCP plugin for Claude Code, Gemini CLI / Antigravity, and Codex CLI (`orthog-physguard mcp`, lazy-loaded core, `p50 = 1.07–1.81 ms`, `331–388 KB` peak RAM, printable SHA-256 Verification Certificates).
  >
  > **Honest benchmarks (raw JSON committed in repo):**
  > - Unseen N=64 cross-domain suite: `64/64 (100%)` vs. SymPy 1.14 CAS `44/64 (68.8%)` (`1.96x` faster mean / `3.73x` faster `p50`).
  > - Unseen N=240 suite: `240/240 (100%, 0 missed, 0 false rej, 32/32 AST swaps, 24/24 zero-numeric laws)` vs. SymPy 1.14 CAS `155/240 (64.6%)` and Basic Integer-SI `76/240 (31.7%)`.
  > - Transparent ablation: on CPU alone with identical 5-stage rules, a plain `dict` + AST checker matches `240/240` slightly faster (`1.39 ms` vs. `1.81 ms`); Clifford `Cl(N,0)` + Cayley `SO(K)` (`0.00e+00` L2 vs `1.008` HRR / `1.032` MAP at `K=64`) is for differentiable neural layers where discrete dicts cannot backpropagate.
  > - Doesn't replace Lean 4 / Coq / Z3 for formal proofs or SymPy for general CAS — we invoke SymPy opt-in only inside Stage 5 (`p50 = 444.6 ms`) for zero-numeric symbolic law equivalence.
  >
  > Interactive browser studio + preprint PDF (DOI `10.5281/zenodo.25617324`): https://arecos-llc.github.io/orthogAndphysGuardLLM/
  > Repo & 40-problem live LLM harness (`benchmarks/live_frontier_llm_benchmark.py`): https://github.com/AReCoS-LLC/orthogAndphysGuardLLM

### B. LinkedIn (Engineering & Industrial AI Leaders)
- **Hook:** Engineers love using LLMs for heat transfer, structural sizing, circuits, and piping — until an LLM quietly outputs `COP = 8.5` above Carnot, drops `1/2` from kinetic energy, mixes `kW` and `W`, or swaps a `12 kN` flange bolt force into a `4 kN` beam tip (both in Newtons, so unit checkers pass!).
- **Proof + Call to Action:** Link to the live interactive studio (`https://arecos-llc.github.io/orthogAndphysGuardLLM/`), highlight the printable **SHA-256 Verification Certificate**, air-gapped Docker/REST API, CoolProp refrigerant checks, free MCP plugin, and confidential 2–4 week enterprise evaluation pilots (`info@arecos.net`).
