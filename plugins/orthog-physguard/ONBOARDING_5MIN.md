# 5-Minute Onboarding Tutorial — Orthog-PhysGuard Free MCP Plugin (`v0.2.4`)

Get live deterministic engineering verification running inside **Claude**, **Gemini (Antigravity / Gemini CLI)**, **OpenAI Codex CLI**, **Cursor**, or **VS Code Copilot** in under 5 minutes.

---

## Minute 1 — Install the Package (Pinned Zero-Dependency Core)

```bash
pip install "git+https://github.com/AReCoS-LLC/orthogAndphysGuardLLM.git@v0.2.4"
```

Verify the CLI, lazy-loaded startup, and 4-case engineering walkthrough respond cleanly:

```bash
orthog-physguard --version
# Expected: orthog-physguard 0.2.4
orthog-physguard demo
```

---

## Minute 2 — Connect Your AI Client

Choose your client (or run `python plugins/orthog-physguard/install.py --client all --dry-run` to preview every path):

| Client | Transport / Framing | Install Command / Path | Tested Verification Scope |
| :--- | :--- | :--- | :--- |
| **Claude Code** | MCP `stdio` (newline JSON-RPC 2.0) | `claude mcp add orthog-physguard -- orthog-physguard mcp` | Protocol + `stdio` subprocess roundtrip tested (`test_mcp_server.py`) |
| **Claude Desktop** | MCP `stdio` (newline JSON-RPC 2.0) | `python install.py --client claude-desktop` | Config schema + `stdio` subprocess tested |
| **Google Antigravity** | Native plugin bundle (`plugin.json` + `mcp_config.json` + `SKILL.md`) | `python install.py --client antigravity` | Live `GetAllPlugins` discovery + live MCP tool calls + `stdio` subprocess tested |
| **Gemini CLI** | MCP `stdio` (`~/.gemini/settings.json`) | `python install.py --client gemini-cli` | Config schema + `stdio` subprocess tested |
| **OpenAI Codex CLI** | MCP `stdio` (`~/.codex/config.toml`) | `python install.py --client codex` | TOML schema + `stdio` subprocess tested |
| **LSP-Framed Clients** | `Content-Length:` JSON-RPC 2.0 | `orthog-physguard mcp` (auto-detected) | Auto-detected framing verified (`test_mcp_server.py`) |

*(Transparency note: Automated tests verify the `stdio` JSON-RPC protocol, both framings, CLI subprocess startup, and every client manifest/config schema; live interactive GUI testing depends on your locally installed desktop/CLI client version.)*

---

## Minute 3 — First Live Check: Catch a Dimensional Mistake & Revise

Paste this prompt into Claude, Gemini, or Codex:

> *"Use Orthog-PhysGuard to verify `Q_dot = h_conv * (T1 - T2)` with `Q_dot = 5000 W`, `h_conv = 50 W/(m^2*K)`, `T1 = 350 K`, `T2 = 300 K`, `A_area = 2 m^2`. If it fails, revise the equation and re-verify."*

**What happens:**
1. The assistant calls `verify_engineering_equation`.
2. Orthog-PhysGuard returns **`ERROR_DETECTED`**:
   - `dimensions: failed` — expected `W [M L^2 T^-3]`, received `W/m^2 [M T^-3]` (missing `m^2`).
   - `numerical: unverified` — refuses to compute a `%` mismatch across incompatible dimensions.
3. The assistant revises to `Q_dot = h_conv * A_area * (T1 - T2)` and re-calls `verify_engineering_equation`.
4. Orthog-PhysGuard returns **`VERIFIED`** across all 4 stages (`5000 W == 5000 W`).

---

## Minute 4 — Second Live Check: Catch a Same-Unit Component-Role Swap

Paste this prompt into Claude, Gemini, or Codex:

> *"Use `verify_role_bindings` to check `M_wall = F_bolt * L_beam + F_tip * d_bolt` where `beam_tip.force = F_tip [N]`, `flange_bolt.force = F_bolt [N]`, `beam.length = L_beam [m]`, `flange.lever = d_bolt [m]`, `beam_root.moment = M_wall [N*m]`, requiring `beam_tip.force` to be `paired_with` `beam.length`."*

**What happens:**
- A conventional unit checker approves the equation because `N*m == N*m`.
- Orthog-PhysGuard encodes all bindings in Clifford `Cl(N,0)` (`0.00e+00` L2 error), inspects the AST product clusters, and returns **`ERROR_DETECTED`**: `F_tip` is not paired with `L_beam` (swapped with `F_bolt`).
- **Strict verification policy:** If you omit `role_slot_constraints`, `verify_role_bindings` refuses to return an unrestricted `VERIFIED` and instead reports **`PARTIAL_VERIFICATION`** (or `ERROR_DETECTED` if a same-unit swap is flagged) with explicit `unverified_aspects`.

---

## Minute 5 — Next Steps: Confidential Enterprise Evaluation Pilot

Ready to integrate Orthog-PhysGuard into your team's proprietary engineering AI workflow, private air-gapped Docker stack, or custom domain rules?

- **Confidential Enterprise Evaluation Pilot ($5,000–$10,000):** 2–4 week fixed-scope pilot where AReCoS LLC integrates Orthog-PhysGuard into your workflow and benchmarks error reduction on your own confidential engineering problems under NDA.
- Contact: **info@arecos.net** · Commercial terms: [`COMMERCIAL_LICENSE.md`](../../COMMERCIAL_LICENSE.md)
