# Orthog-PhysGuard — Free Plugin for Claude, Gemini & Codex

Add deterministic **7D rational SI dimensional verification**, **independent numerical checking**, **4 engineering domain physics packages** (`thermo_hvac`, `mechanics_structures`, `electrical_circuits`, `fluid_systems`), and **Clifford `Cl(N,0)` same-unit component-role swap detection** directly into **Claude**, **Gemini (Antigravity & Gemini CLI)**, and **OpenAI Codex CLI**.

- **License:** Free for open-source, personal, and academic use under **GNU AGPL-3.0**. For closed-source, SaaS, private Docker, or custom domain rules, see [`COMMERCIAL_LICENSE.md`](../../COMMERCIAL_LICENSE.md).
- **5-Minute Onboarding Tutorial & Client Compatibility Matrix:** [`ONBOARDING_5MIN.md`](ONBOARDING_5MIN.md)
- **Zero extra MCP dependencies:** Uses the built-in Python stdlib JSON-RPC 2.0 `stdio` MCP server (`python -m orthog_physguard mcp`).

---

## Step 1 — Install the Python Engine (Pinned `v0.2.6`, 30 seconds, Zero Required Dependencies)

```bash
pip install "git+https://github.com/AReCoS-LLC/orthogAndphysGuardLLM.git@v0.2.6"
```

*(Optional extras: add `numpy CoolProp sympy` for accelerated arrays, refrigerant property validation, and opt-in Stage 5 symbolic equivalence.)*

---

## Step 2 — Connect to Your AI Client

### Option A — Automated Installer (Recommended)

```bash
python install.py --client claude-desktop   # or: claude-code | antigravity | gemini-cli | codex | cursor | vscode | all
```
*(Add `--dry-run` first to preview changes without editing any config file.)*

---

### Option B — Manual 1-Step Configs

#### 1. Claude Code (1 command)
```bash
claude mcp add orthog-physguard -- orthog-physguard mcp
```

#### 2. Claude Desktop
Add to `claude_desktop_config.json` (macOS: `~/Library/Application Support/Claude/`, Windows: `%APPDATA%\Claude\`):
```json
{
  "mcpServers": {
    "orthog-physguard": {
      "command": "orthog-physguard",
      "args": ["mcp"]
    }
  }
}
```

#### 3. Google Antigravity (Native Plugin Bundle)
Copy this `orthog-physguard/` folder into `~/.gemini/config/plugins/orthog-physguard/` (`%USERPROFILE%\.gemini\config\plugins\orthog-physguard\` on Windows). It bundles `plugin.json`, `mcp_config.json`, `skills/verify-engineering/SKILL.md`, `rules/AGENTS.md`, and `assets/logo.svg`.

#### 4. Gemini CLI
Add to `~/.gemini/settings.json`:
```json
{
  "mcpServers": {
    "orthog-physguard": {
      "command": "orthog-physguard",
      "args": ["mcp"]
    }
  }
}
```

#### 5. OpenAI Codex CLI
Add to `~/.codex/config.toml`:
```toml
[mcp_servers.orthog_physguard]
command = "orthog-physguard"
args = ["mcp"]
```

---

## 10 Tools Exposed by the Free Plugin

| Tool | What It Does |
| :--- | :--- |
| `verify_engineering_equation` | 4+1 stage check (syntax, exact 7D SI + BIPM 2022 SI prefixes + scales/gauge/affine, numeric recomputation, domain laws + optional `Cl(N,0)` AST swap check + optional Stage 5 `governing_law` check + optional `allow_external_lookup`) with revision feedback. |
| `verify_governing_law` | Stage 5 exact symbolic governing-equation & term-level verification across 60 curated physics laws — plus opt-in live lookup (`allow_external_lookup: true`) from Wikidata/TheorIA with automatic 7D SI dimensional self-verification — catching missing constants, flipped signs, and missing/spurious terms even with zero numeric values (opt-in SymPy). |
| `verify_role_bindings` | Clifford `Cl(N,0)` orthogonal component-role binding (`0.00e+00` crosstalk) catching same-unit swaps (`F_bolt` vs `F_tip` [N], `Q_cond` vs `Q_evap` [W], etc.). Requires explicit `role_slot_constraints` for `VERIFIED`. |
| `verify_engineering_batch` | Multi-equation engineering audit returning Markdown & JSON summary reports. |
| `verify_equation_chain` | Coupled multi-step engineering derivation verifier with automatic SI propagation and upstream failure isolation. |
| `verify_code_or_document` | Audits inline `physguard:` annotations across Python, MATLAB, C/C++, LaTeX, and Markdown text with SARIF 2.1.0 & Markdown reporting. |
| `list_domains_and_units` | Lists installed domain packages, 60 curated governing laws, BIPM SI prefixes, physics rules, functions, SI units, and connected external knowledge sources status. |
| `lookup_governing_law` | Resolves un-hardcoded physics/engineering equations from Wikidata (`P2534`/`P7235`/`P4020`, CC0) and TheorIA with automatic 7D SI self-verification and SHA-256 caching. |
| `lookup_unit_or_constant` | Resolves physical units (BIPM 2022 SI prefixes, UCUM v2.3, QUDT 2,606 physical units) and NIST CODATA 2022 fundamental physical constants (355 constants) into exact 7D SI dimensions and values. |
| `sync_knowledge_sources` | Downloads, compiles, and SHA-256 caches official standards (NIST CODATA 2022, UCUM v2.3, QUDT) or loads custom organization JSON unit/law packs for offline use. |
