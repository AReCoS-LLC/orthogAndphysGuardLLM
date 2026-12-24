# Orthog-PhysGuard — Free Plugin for Claude, Gemini & Codex

Add deterministic **7D rational SI dimensional verification**, **independent numerical checking**, **4 engineering domain physics packages** (`thermo_hvac`, `mechanics_structures`, `electrical_circuits`, `fluid_systems`), and **Clifford `Cl(N,0)` same-unit component-role swap detection** directly into **Claude**, **Gemini (Antigravity & Gemini CLI)**, and **OpenAI Codex CLI**.

- **License:** Free for open-source, personal, and academic use under **GNU AGPL-3.0**. For closed-source, SaaS, private Docker, or custom domain rules, see [`COMMERCIAL_LICENSE.md`](../../COMMERCIAL_LICENSE.md).
- **5-Minute Onboarding Tutorial & Client Compatibility Matrix:** [`ONBOARDING_5MIN.md`](ONBOARDING_5MIN.md)
- **Zero extra MCP dependencies:** Uses the built-in Python stdlib JSON-RPC 2.0 `stdio` MCP server (`python -m orthog_physguard mcp`).

---

## Step 1 — Install the Python Engine (Pinned `v0.2.2`, 30 seconds)

```bash
pip install "git+https://github.com/AReCoS-LLC/orthogAndphysGuardLLM.git@v0.2.2" numpy
```

*(Optional extras: add `CoolProp sympy` for refrigerant property validation and symbolic equivalence.)*

---

## Step 2 — Connect to Your AI Client

### Option A — Automated Installer (Recommended)

```bash
python install.py --client claude-desktop   # or: claude-code | antigravity | gemini-cli | codex | all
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

## Tools Exposed by the Free Plugin

| Tool | What It Does |
| :--- | :--- |
| `verify_engineering_equation` | 4+1 stage check (syntax, exact 7D SI + scales/gauge/affine, numeric recomputation, domain laws + optional `Cl(N,0)` AST swap check + optional Stage 5 `governing_law` check) with revision feedback. |
| `verify_governing_law` | Stage 5 exact symbolic governing-equation & term-level verification across 32 curated physics laws (`F = m*a`, `KE = 1/2 m v^2`, Bernoulli, LMTD, Euler buckling, etc.) modulo algebraic rearrangements — catching missing constants, flipped signs, and missing/spurious terms even with zero numeric values. |
| `verify_role_bindings` | Clifford `Cl(N,0)` orthogonal component-role binding (`0.00e+00` crosstalk) catching same-unit swaps (`F_bolt` vs `F_tip` [N], `Q_cond` vs `Q_evap` [W], etc.). Requires explicit `role_slot_constraints` for `VERIFIED`. |
| `verify_engineering_batch` | Multi-equation engineering audit returning Markdown & JSON summary reports. |
| `list_domains_and_units` | Lists installed domain packages, 32 governing laws, physics rules, functions, and SI units. |
