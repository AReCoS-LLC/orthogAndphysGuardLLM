#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Generate crisp 300-DPI publication figures for OrthogPhysGuard_Preprint_2026.pdf (v0.2.2).

Produces 7 figures under paper/figures/:
  1. fig1_architecture_5stage.png    - Two-track architecture + 5-stage closed verification loop
  2. fig2_domain_hvac.png            - HVAC-R worked examples (convection fix + VCP cycle & chain)
  3. fig3_domain_mechanics.png       - Mechanics worked examples (Euler-Bernoulli beam swap + Stage 5 KE)
  4. fig4_domain_electrical.png      - Electrical worked examples (DC parallel swap + Stage 5 KCL sign)
  5. fig5_domain_fluids.png          - Fluids worked examples (Pump-pipe continuity swap + Stage 5 Bernoulli)
  6. fig6_benchmarks_240_and_law.png - N=240 unseen + Clifford-vs-AST isolation + Stage 5 + ONNX
  7. fig7_clifford_and_ablation.png  - Cl(N,0) capacity vs HRR/MAP + confound-free K=3/K=6 ablation

All quantitative plots read directly from the committed JSON benchmark files so zero numbers drift.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# AReCoS Corporate Palette
NAVY = "#0F2744"
BLUE = "#1F4E9E"
BLUE_SOFT = "#EEF4FC"
TEAL = "#0F766E"
TEAL_SOFT = "#E7F6F3"
INDIGO = "#4F46E5"
INDIGO_SOFT = "#EEF0FF"
RED = "#B42318"
RED_SOFT = "#FEF3F2"
GREEN = "#067647"
GREEN_SOFT = "#ECFDF3"
AMBER = "#B54708"
AMBER_SOFT = "#FFFAEB"
SLATE = "#526370"
MUTED = "#64748B"
BORDER = "#CBD5E1"
BG = "#F8FAFC"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.9,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
})


def _box(ax, x, y, w, h, fc=WHITE, ec=BORDER, lw=1.4, r=0.08, zorder=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(p)
    return p


def _arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.6, ls="-", rad=0.0, zorder=4):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          arrowstyle="-|>,head_length=6,head_width=3.5",
                          color=color, linewidth=lw, linestyle=ls,
                          connectionstyle=f"arc3,rad={rad}", zorder=zorder)
    ax.add_patch(arr)
    return arr


# =============================================================================
# FIG 1: TWO-TRACK ARCHITECTURE + 5-STAGE CLOSED VERIFICATION LOOP
# =============================================================================
def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=300)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # Top title strip
    ax.text(5.1, 4.98, "Orthog-PhysGuard v0.2.2 — Two Deployment Tracks & Five-Stage Closed Verification Loop",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color=NAVY)

    # ---- Top Half: Two-Track Architecture ----
    _box(ax, 3.6, 4.18, 3.0, 0.52, fc="#EEF2F6", ec=NAVY, lw=1.7, r=0.1)
    ax.text(5.1, 4.44, "Orthog-PhysGuard Core", ha="center", va="center", fontsize=10.5, fontweight="bold", color=NAVY)

    # Connectors down
    ax.plot([5.1, 5.1], [4.18, 3.98], color=MUTED, lw=1.5)
    ax.plot([2.55, 7.65], [3.98, 3.98], color=MUTED, lw=1.5)
    _arrow(ax, 2.55, 3.98, 2.55, 3.74, color=TEAL, lw=1.6)
    _arrow(ax, 7.65, 3.98, 7.65, 3.74, color=INDIGO, lw=1.6)

    # Left Track: External Verifier
    _box(ax, 0.25, 2.78, 4.6, 0.96, fc=TEAL_SOFT, ec=TEAL, lw=1.7, r=0.1)
    ax.text(2.55, 3.52, "Track 1: External Verification (Drop-In Today)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.text(2.55, 3.24, "Existing LLMs + Free MCP Plugin (Claude/Gemini/Codex) + REST/Docker", ha="center", va="center", fontsize=6.7, color=NAVY)
    ax.text(2.55, 2.96, "Target: Engineering software companies, AI startups & industrial teams", ha="center", va="center", fontsize=6.6, color=TEAL, fontweight="bold")

    # Right Track: Internal Architecture
    _box(ax, 5.35, 2.78, 4.6, 0.96, fc=INDIGO_SOFT, ec=INDIGO, lw=1.7, r=0.1)
    ax.text(7.65, 3.52, "Track 2: Internal Architecture (Open-Weight Models)", ha="center", va="center", fontsize=8.8, fontweight="bold", color=NAVY)
    ax.text(7.65, 3.24, "Differentiable Cl(N,0) + Cayley SO(K) PyTorch Layer + BPE Prefix Trie", ha="center", va="center", fontsize=6.7, color=NAVY)
    ax.text(7.65, 2.96, "Target: AI model developers & architecture licensing (zero-oracle SI)", ha="center", va="center", fontsize=6.6, color=INDIGO, fontweight="bold")

    # Divider line
    ax.plot([0.35, 9.85], [2.48, 2.48], color=BORDER, lw=1.0, ls="--")
    ax.text(5.1, 2.30, "Five-Stage Deterministic Verification Pipeline (Separated Pass / Fail / Unverified Reporting)",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color=SLATE)

    # ---- Bottom Half: 5-Stage Closed Verification Loop ----
    stages = [
        ("Stage 1\nSyntax", "Safe recursive\nparser; rejects\ncalculus/typos", BLUE_SOFT, BLUE),
        ("Stage 2\n7D Rational SI", "Q^7 basis, scales\n(kW/mA), gauge\n& affine temp", TEAL_SOFT, TEAL),
        ("Stage 3\nNumeric Check", "Gated strictly on\nStage 2; exposed\nrel/abs tolerance", BLUE_SOFT, BLUE),
        ("Stage 4\nDomain + Cl(N,0)", "4 physics packs +\nCl(N,0) AST swaps\n(same-unit roles)", TEAL_SOFT, TEAL),
        ("Stage 5\nGoverning Law", "32 exact laws;\ncatches 1/2, signs,\nmissing terms", INDIGO_SOFT, INDIGO),
    ]
    w_s = 1.66
    gap = 0.24
    x0 = 0.38
    y_s = 0.96
    h_s = 1.12
    for idx, (title, body, fc, ec) in enumerate(stages):
        xs = x0 + idx * (w_s + gap)
        _box(ax, xs, y_s, w_s, h_s, fc=fc, ec=ec, lw=1.5, r=0.08)
        ax.text(xs + w_s / 2, y_s + 0.86, title, ha="center", va="center", fontsize=8.4, fontweight="bold", color=NAVY)
        ax.text(xs + w_s / 2, y_s + 0.34, body, ha="center", va="center", fontsize=7.3, color=SLATE)
        if idx < len(stages) - 1:
            _arrow(ax, xs + w_s, y_s + h_s / 2, xs + w_s + gap, y_s + h_s / 2, color=NAVY, lw=1.4)

    # Outcome & feedback strip at bottom
    _box(ax, 0.25, 0.14, 4.65, 0.60, fc=RED_SOFT, ec=RED, lw=1.3, r=0.07)
    ax.text(2.575, 0.44, "On Error -> Structured First-Principles Feedback\nLLM Revises & Rechecks (bounded retries; unresolved preserved)",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=RED)

    _box(ax, 5.30, 0.14, 4.65, 0.60, fc=GREEN_SOFT, ec=GREEN, lw=1.3, r=0.07)
    ax.text(7.625, 0.44, "On Pass -> VERIFIED + Printable SHA-256 Certificate\n(Explicitly records stated rules & unverified assumptions)",
            ha="center", va="center", fontsize=7.0, fontweight="bold", color=GREEN)

    _arrow(ax, 3.5, 0.96, 2.8, 0.72, color=RED, lw=1.3)
    _arrow(ax, 8.7, 0.96, 7.9, 0.72, color=GREEN, lw=1.3)

    fig.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "fig1_architecture_5stage.png", dpi=300)
    plt.close(fig)


# =============================================================================
# FIG 2: FIELD 1 — HVAC-R & HEAT TRANSFER (2 WORKED VISUAL EXAMPLES)
# =============================================================================
def make_fig2_hvac() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.15), dpi=300)
    for ax in (ax1, ax2):
        ax.set_xlim(0, 5.0)
        ax.set_ylim(0, 4.0)
        ax.axis("off")

    # ---- Panel A: Vapor-Compression Cycle + Same-Unit Swap + Carnot ----
    ax1.text(2.5, 3.82, "(a) Vapor-Compression Cycle: Same-Unit Swap & 2nd-Law Carnot",
             ha="center", va="center", fontsize=9.3, fontweight="bold", color=NAVY)
    _box(ax1, 0.12, 0.15, 4.76, 3.45, fc=BG, ec=BORDER, lw=1.1, r=0.1)

    # Evaporator (left - Red on swap)
    _box(ax1, 0.35, 1.48, 1.35, 1.32, fc=RED_SOFT, ec=RED, lw=1.8, r=0.09)
    ax1.text(1.025, 2.62, "EVAPORATOR", ha="center", va="center", fontsize=8.0, fontweight="bold", color=RED)
    # Serpentine coil
    cx = [0.52, 1.52, 1.52, 0.52, 0.52, 1.52]
    cy = [2.36, 2.36, 2.18, 2.18, 2.00, 2.00]
    ax1.plot(cx, cy, color=RED, lw=1.6, alpha=0.8)
    _box(ax1, 0.44, 1.56, 1.17, 0.32, fc=WHITE, ec=RED, lw=1.0, r=0.05)
    ax1.text(1.025, 1.72, "Q_cond [W] X", ha="center", va="center", fontsize=7.6, fontweight="bold", color=RED, family="monospace")

    # Condenser (right - Blue source)
    _box(ax1, 3.30, 1.48, 1.35, 1.32, fc=BLUE_SOFT, ec=BLUE, lw=1.8, r=0.09)
    ax1.text(3.975, 2.62, "CONDENSER", ha="center", va="center", fontsize=8.0, fontweight="bold", color=BLUE)
    cx2 = [3.47, 4.48, 4.48, 3.47, 3.47, 4.48]
    ax1.plot(cx2, cy, color=BLUE, lw=1.6, alpha=0.8)
    _box(ax1, 3.39, 1.56, 1.17, 0.32, fc=WHITE, ec=BLUE, lw=1.0, r=0.05)
    ax1.text(3.975, 1.72, "Q_cond 10.5 kW", ha="center", va="center", fontsize=7.2, fontweight="bold", color=BLUE, family="monospace")

    # Compressor (top)
    comp = Circle((2.5, 3.16), 0.30, facecolor=WHITE, edgecolor=NAVY, linewidth=1.7, zorder=3)
    ax1.add_patch(comp)
    ax1.text(2.5, 3.16, "COMP", ha="center", va="center", fontsize=7.4, fontweight="bold", color=NAVY, zorder=4)

    # Expansion Valve (bottom)
    ax1.add_patch(Polygon([[2.20, 1.00], [2.50, 1.14], [2.20, 1.28]], closed=True, fc=WHITE, ec=NAVY, lw=1.4, zorder=3))
    ax1.add_patch(Polygon([[2.80, 1.00], [2.50, 1.14], [2.80, 1.28]], closed=True, fc=WHITE, ec=NAVY, lw=1.4, zorder=3))
    ax1.text(2.5, 0.85, "Expansion Valve", ha="center", va="center", fontsize=7.0, color=SLATE)

    # Refrigerant lines (thermal color coded)
    ax1.plot([1.025, 1.025, 2.20], [2.80, 3.16, 3.16], color=TEAL, lw=1.8)
    _arrow(ax1, 1.75, 3.16, 2.20, 3.16, color=TEAL, lw=1.6)
    ax1.plot([2.80, 3.975, 3.975], [3.16, 3.16, 2.80], color="#C2410C", lw=1.8)
    _arrow(ax1, 3.975, 3.05, 3.975, 2.80, color="#C2410C", lw=1.6)
    ax1.plot([3.975, 3.975, 2.80], [1.48, 1.14, 1.14], color="#D97706", lw=1.8)
    _arrow(ax1, 3.25, 1.14, 2.80, 1.14, color="#D97706", lw=1.6)
    ax1.plot([2.20, 1.025, 1.025], [1.14, 1.14, 1.48], color="#0284C7", lw=1.8)
    _arrow(ax1, 1.025, 1.25, 1.025, 1.48, color="#0284C7", lw=1.6)

    # Swap arrow
    _arrow(ax1, 3.28, 2.18, 1.72, 2.18, color=RED, lw=1.8, ls="--")
    _box(ax1, 1.84, 2.28, 1.32, 0.28, fc=RED, ec=RED, lw=1.0, r=0.06, zorder=5)
    ax1.text(2.5, 2.42, "Q_cond swapped", ha="center", va="center", fontsize=6.2, fontweight="bold", color=WHITE, zorder=6)

    # Bottom diagnostic callout
    _box(ax1, 0.22, 0.24, 4.56, 0.48, fc=WHITE, ec=RED, lw=1.1, r=0.06)
    ax1.text(2.5, 0.48, "Dim Check: PASS ([W]==[W])  |  Cl(N,0) Role Check: CAUGHT\n+ Carnot 2nd Law: COP_c = 8.50 > 6.88 -> REJECTED",
             ha="center", va="center", fontsize=6.3, fontweight="bold", color=RED)

    # ---- Panel B: Convection Revision + Coupled 3-Eq Chain ----
    ax2.text(2.5, 3.82, "(b) Worked Examples: Generate-Revise Loop & Coupled Chain",
             ha="center", va="center", fontsize=9.3, fontweight="bold", color=NAVY)
    _box(ax2, 0.12, 0.15, 4.76, 3.45, fc=BG, ec=BORDER, lw=1.1, r=0.1)

    # Example 1A: Missing Area -> Revised
    ax2.text(0.30, 3.40, "Example 1A: Dimensional Gating (Missing Surface Area)", ha="left", va="center", fontsize=7.8, fontweight="bold", color=NAVY)
    _box(ax2, 0.28, 2.66, 2.08, 0.58, fc=RED_SOFT, ec=RED, lw=1.3, r=0.07)
    ax2.text(1.32, 3.06, "LLM Proposes:", ha="center", va="center", fontsize=7.0, fontweight="bold", color=RED)
    ax2.text(1.32, 2.86, "Q_dot = h_conv*(T1 - T2)", ha="center", va="center", fontsize=7.1, family="monospace", color=NAVY)
    ax2.text(1.32, 2.71, "W vs W/m^2 | num=unverified", ha="center", va="center", fontsize=6.4, color=RED)

    _arrow(ax2, 2.38, 2.95, 2.66, 2.95, color=TEAL, lw=1.6)

    _box(ax2, 2.68, 2.66, 2.06, 0.58, fc=GREEN_SOFT, ec=GREEN, lw=1.3, r=0.07)
    ax2.text(3.71, 3.06, "Revised & Verified:", ha="center", va="center", fontsize=7.0, fontweight="bold", color=GREEN)
    ax2.text(3.71, 2.86, "Q_dot = h_conv*A*(T1-T2)", ha="center", va="center", fontsize=7.1, family="monospace", color=NAVY)
    ax2.text(3.71, 2.71, "W == W | 5000 == 5000 W OK", ha="center", va="center", fontsize=6.4, color=GREEN)

    # Example 1B: Coupled 3-Eq Chain (LMTD -> Duty [kW bug] -> COP)
    ax2.text(0.30, 2.36, "Example 1B: Coupled 3-Equation Chain (Upstream kW/W Scale Bug)", ha="left", va="center", fontsize=7.8, fontweight="bold", color=NAVY)

    _box(ax2, 0.28, 1.54, 1.36, 0.66, fc=GREEN_SOFT, ec=GREEN, lw=1.3, r=0.07)
    ax2.text(0.96, 2.04, "1. LMTD  OK", ha="center", va="center", fontsize=7.3, fontweight="bold", color=GREEN)
    ax2.text(0.96, 1.78, "(dT1-dT2)/\nln(dT1/dT2)", ha="center", va="center", fontsize=6.8, family="monospace", color=NAVY)

    _arrow(ax2, 1.66, 1.87, 1.84, 1.87, color=SLATE, lw=1.4)

    _box(ax2, 1.86, 1.54, 1.38, 0.66, fc=RED_SOFT, ec=RED, lw=1.6, r=0.07)
    ax2.text(2.55, 2.04, "2. Duty  FAIL", ha="center", va="center", fontsize=7.3, fontweight="bold", color=RED)
    ax2.text(2.55, 1.78, "Q_evap [kW]=\nU*A*dT_lm [W]", ha="center", va="center", fontsize=6.7, family="monospace", color=RED)

    _arrow(ax2, 3.26, 1.87, 3.44, 1.87, color=RED, lw=1.4, ls="--")

    _box(ax2, 3.46, 1.54, 1.28, 0.66, fc=AMBER_SOFT, ec=AMBER, lw=1.3, r=0.07)
    ax2.text(4.10, 2.04, "3. COP Blocked", ha="center", va="center", fontsize=7.2, fontweight="bold", color=AMBER)
    ax2.text(4.10, 1.78, "COP_c =\nQ_evap/W_c", ha="center", va="center", fontsize=6.8, family="monospace", color=NAVY)

    # Example 1C: Stage 5 Zero-Numeric Sign Error
    ax2.text(0.26, 1.26, "Example 1C: Stage 5 Exact Governing Law (Zero Numeric Values)", ha="left", va="center", fontsize=7.4, fontweight="bold", color=NAVY)
    _box(ax2, 0.22, 0.26, 4.56, 0.86, fc=INDIGO_SOFT, ec=INDIGO, lw=1.3, r=0.07)
    ax2.text(2.50, 0.92, "LLM outputs: Q_dot = h_conv * A_area * (T1 + T2) [no numbers]", ha="center", va="center", fontsize=6.0, family="monospace", fontweight="bold", color=NAVY)
    ax2.text(2.50, 0.67, "Dimensional Check: PASS (W==W)  |  Stage 5 (newton_cooling): FAILED", ha="center", va="center", fontsize=6.1, fontweight="bold", color=RED)
    ax2.text(2.50, 0.43, "Diagnostic: sign_inversion on h_conv*A_area*T2 (+ instead of -)", ha="center", va="center", fontsize=6.0, color=INDIGO)

    fig.tight_layout(pad=0.25)
    fig.savefig(FIG_DIR / "fig2_domain_hvac.png", dpi=300)
    plt.close(fig)


# =============================================================================
# FIG 3: FIELD 2 — MECHANICS & STRUCTURES (EULER-BERNOULLI BEAM + STAGE 5 KE)
# =============================================================================
def make_fig3_mechanics() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.15), dpi=300)

    # ---- Panel A: Exact Analytical Euler-Bernoulli Cantilever Deflection ----
    ax1.set_title("(a) Cantilever Beam: Same-Unit Swap F_bolt (12 kN) -> F_tip (4 kN)", fontsize=9.2, fontweight="bold", color=NAVY, pad=8)
    L = 2.0
    E = 200e9
    I = 5e-6
    x = np.linspace(0, L, 200)
    xi = x / L
    # Exact Euler-Bernoulli deflection w(x) = -(F L^3 / (3 E I)) * (1.5 xi^2 - 0.5 xi^3) in mm
    d_tip_ok = (4000.0 * L**3 / (3 * E * I)) * 1000.0   # 10.67 mm
    d_tip_sw = (12000.0 * L**3 / (3 * E * I)) * 1000.0  # 32.00 mm
    w_ok = -d_tip_ok * (1.5 * xi**2 - 0.5 * xi**3)
    w_sw = -d_tip_sw * (1.5 * xi**2 - 0.5 * xi**3)

    # Fixed wall hatch
    ax1.axvspan(-0.18, 0.0, facecolor="#E2E8F0", edgecolor=NAVY, hatch="///", lw=1.2)
    # Bolted flange indicator
    ax1.add_patch(Rectangle((0.0, -7.0), 0.09, 14.0, facecolor=BLUE_SOFT, edgecolor=BLUE, lw=1.6, zorder=4))
    ax1.plot([0.045, 0.045], [4.5, -4.5], "s", color=BLUE, markersize=5, zorder=5)
    ax1.annotate("Flange Bolt\nF_bolt = 12 kN [N]", xy=(0.05, -5.0), xytext=(0.15, -24.5),
                 fontsize=7.4, fontweight="bold", color=BLUE,
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2))

    # Undeformed axis + deflected curves
    ax1.plot(x, np.zeros_like(x), "--", color=MUTED, lw=1.2, label="Undeformed axis")
    ax1.plot(x, w_ok, color=TEAL, lw=3.0, label=f"Correct: F_tip = 4 kN (δ = {d_tip_ok:.1f} mm)")
    ax1.plot(x, w_sw, color=RED, lw=3.0, ls="-.", label=f"Swapped: F_bolt = 12 kN (3× overload, δ = {d_tip_sw:.1f} mm)")
    ax1.fill_between(x, w_ok, w_sw, color=RED, alpha=0.10)

    # Tip force arrows
    ax1.annotate("", xy=(L, -d_tip_ok), xytext=(L, 6.5), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.2))
    ax1.annotate("", xy=(L, -d_tip_sw), xytext=(L, -d_tip_ok - 1.0), arrowprops=dict(arrowstyle="-|>", color=RED, lw=2.2))
    ax1.text(1.66, 4.8, "F_tip [N]", fontsize=7.5, fontweight="bold", color=TEAL)
    ax1.text(0.66, -39.2, "M_net = F_bolt·L_beam + F_tip·d_bolt\nDim Check: PASS  |  Cl(N,0) AST: CAUGHT",
             fontsize=6.6, fontweight="bold", color=RED, bbox=dict(boxstyle="round,pad=0.32", fc=RED_SOFT, ec=RED, lw=1.0))

    ax1.set_xlim(-0.18, 2.22)
    ax1.set_ylim(-43.0, 17.5)
    ax1.set_xlabel("Beam Span x [m]  (E = 200 GPa, I_xx = 5×10⁻⁶ m⁴)", fontsize=7.8, color=NAVY)
    ax1.set_ylabel("Vertical Deflection w(x) [mm]", fontsize=7.8, color=NAVY)
    ax1.legend(loc="upper left", fontsize=6.5, framealpha=0.96)
    ax1.grid(True, linestyle=":", alpha=0.45)

    # ---- Panel B: Stage 5 Zero-Numeric Mechanics Governing Laws ----
    ax2.set_xlim(0, 5.0)
    ax2.set_ylim(0, 4.0)
    ax2.axis("off")
    ax2.text(2.5, 3.82, "(b) Stage 5 Exact Symbolic Laws (Zero Numeric Values)",
             ha="center", va="center", fontsize=9.2, fontweight="bold", color=NAVY)
    _box(ax2, 0.12, 0.15, 4.76, 3.45, fc=BG, ec=BORDER, lw=1.1, r=0.1)

    cards = [
        ("Example 2A: Kinetic Energy (Missing 1/2 Factor)",
         "Proposed: KE = m * v^2       (Dimensions: [J] == [J] PASS)",
         "Stage 5 (kinetic_energy): FAILED — constant_factor (proposed/exact = 2)",
         "Revised:  KE = (1/2) * m * v^2   or   2*KE = m*v^2   -> VERIFIED",
         2.48),
        ("Example 2B: Euler Buckling & Cantilever Deflection",
         "Proposed: delta = F*L^3/(E*I)  |  P_cr = E*I/L^2  (Dims PASS)",
         "Stage 5: FAILED — missing exact analytical factors 1/3 and pi^2",
         "Valid rearrangements (a = F/m, F - m*a = 0) -> VERIFIED (0 false rej)",
         1.36),
        ("Example 2C: Yield Safety Factor Physics Invariant",
         "Proposed: SF = sigma_y / sigma_b = 0.78 < 1.0 (elastic_regime=True)",
         "Domain Rule: FAILED — SF < 1.0 implies applied stress exceeds sigma_y",
         "Prevented silent allowable-stress inflation (allowable <= sigma_y)",
         0.26),
    ]
    for title, l1, l2, l3, y0 in cards:
        _box(ax2, 0.22, y0, 4.56, 0.96, fc=WHITE, ec=BORDER, lw=1.2, r=0.07)
        ax2.text(0.34, y0 + 0.79, title, ha="left", va="center", fontsize=7.2, fontweight="bold", color=NAVY)
        ax2.text(0.34, y0 + 0.56, l1, ha="left", va="center", fontsize=6.0, family="monospace", color=SLATE)
        ax2.text(0.34, y0 + 0.34, l2, ha="left", va="center", fontsize=6.0, fontweight="bold", color=RED)
        ax2.text(0.34, y0 + 0.14, l3, ha="left", va="center", fontsize=6.0, fontweight="bold", color=GREEN)

    fig.tight_layout(pad=0.25)
    fig.savefig(FIG_DIR / "fig3_domain_mechanics.png", dpi=300)
    plt.close(fig)


# =============================================================================
# FIG 4: FIELD 3 — ELECTRICAL CIRCUITS (DC PARALLEL CIRCUIT + STAGE 5 KCL)
# =============================================================================
def make_fig4_electrical() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.05), dpi=300)
    for ax in (ax1, ax2):
        ax.set_xlim(0, 5.0)
        ax.set_ylim(0, 4.0)
        ax.axis("off")

    # ---- Panel A: DC Parallel Circuit Schematic ----
    ax1.text(2.5, 3.82, "(a) DC Parallel Network: Swapped Branch Currents & Voltages",
             ha="center", va="center", fontsize=9.2, fontweight="bold", color=NAVY)
    _box(ax1, 0.12, 0.15, 4.76, 3.45, fc=BG, ec=BORDER, lw=1.1, r=0.1)

    # Outer wires
    ax1.plot([0.65, 0.65, 1.15], [2.42, 3.12, 3.12], color=NAVY, lw=1.8)
    # R1 zigzag
    zx = np.linspace(1.15, 1.85, 9)
    zy = [3.12, 3.24, 3.00, 3.24, 3.00, 3.24, 3.00, 3.24, 3.12]
    ax1.plot(zx, zy, color=NAVY, lw=1.7)
    ax1.text(1.50, 3.38, "R1", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
    ax1.plot([1.85, 4.25], [3.12, 3.12], color=NAVY, lw=1.8)
    ax1.plot([0.65, 0.65, 4.25], [1.72, 1.05, 1.05], color=NAVY, lw=1.8)

    # Voltage source
    src = Circle((0.65, 2.07), 0.34, facecolor=WHITE, edgecolor=NAVY, lw=1.8, zorder=3)
    ax1.add_patch(src)
    ax1.text(0.65, 2.22, "+", ha="center", va="center", fontsize=9.0, fontweight="bold", color=NAVY, zorder=4)
    ax1.text(0.65, 2.05, "12 V", ha="center", va="center", fontsize=7.6, fontweight="bold", color=BLUE, zorder=4)
    ax1.text(0.65, 1.86, "−", ha="center", va="center", fontsize=9.0, fontweight="bold", color=SLATE, zorder=4)

    # Branch 1 (Teal/Red box)
    _box(ax1, 1.80, 1.24, 1.18, 1.66, fc=RED_SOFT, ec=RED, lw=1.7, r=0.08)
    ax1.plot([2.39, 2.39], [3.12, 2.50], color=RED, lw=1.7)
    ax1.plot([2.39, 2.49, 2.29, 2.49, 2.29, 2.49, 2.39], [2.50, 2.40, 2.28, 2.16, 2.04, 1.92, 1.82], color=RED, lw=1.7)
    ax1.plot([2.39, 2.39], [1.82, 1.05], color=RED, lw=1.7)
    ax1.plot(2.39, 3.12, "o", color=NAVY, ms=5)
    ax1.plot(2.39, 1.05, "o", color=NAVY, ms=5)
    ax1.text(2.12, 2.74, "BRANCH 1", ha="center", va="center", fontsize=7.0, fontweight="bold", color=RED)
    _box(ax1, 1.85, 1.30, 1.08, 0.36, fc=WHITE, ec=RED, lw=0.8, r=0.05, zorder=4)
    ax1.text(2.39, 1.48, "I_b1=0.2A\nV_b1=12V", ha="center", va="center", fontsize=6.2, family="monospace", fontweight="bold", color=NAVY, zorder=5)

    # Branch 2 (Blue box)
    _box(ax1, 3.45, 1.24, 1.22, 1.66, fc=BLUE_SOFT, ec=BLUE, lw=1.7, r=0.08)
    ax1.plot([4.25, 4.25], [3.12, 2.50], color=BLUE, lw=1.7)
    ax1.plot([4.25, 4.35, 4.15, 4.35, 4.15, 4.35, 4.25], [2.50, 2.40, 2.28, 2.16, 2.04, 1.92, 1.82], color=BLUE, lw=1.7)
    ax1.plot([4.25, 4.25], [1.82, 1.05], color=BLUE, lw=1.7)
    ax1.text(3.86, 2.74, "BRANCH 2", ha="center", va="center", fontsize=7.0, fontweight="bold", color=BLUE)
    _box(ax1, 3.52, 1.30, 1.08, 0.36, fc=WHITE, ec=BLUE, lw=0.8, r=0.05, zorder=4)
    ax1.text(4.06, 1.48, "I_b2=0.1A\nV_b2=5V", ha="center", va="center", fontsize=6.2, family="monospace", fontweight="bold", color=NAVY, zorder=5)

    _arrow(ax1, 3.43, 2.15, 3.00, 2.15, color=RED, lw=1.7, ls="--")
    _box(ax1, 0.22, 0.24, 4.56, 0.62, fc=WHITE, ec=RED, lw=1.1, r=0.06)
    ax1.text(2.5, 0.55, "Swapped Power: P_tot = I_b2*V_b1 + I_b1*V_b2 (all 4 vars present!)\nDim Check: PASS (W==W)  |  Role-Set Dict: MISS  |  Cl(N,0) AST: CAUGHT",
             ha="center", va="center", fontsize=5.9, fontweight="bold", color=RED)

    # ---- Panel B: Worked Examples (Unit Scale + Stage 5 KCL / Divider) ----
    ax2.text(2.5, 3.82, "(b) Worked Examples: Scale Traps, KCL & Stage 5 Laws",
             ha="center", va="center", fontsize=9.2, fontweight="bold", color=NAVY)
    _box(ax2, 0.12, 0.15, 4.76, 3.45, fc=BG, ec=BORDER, lw=1.1, r=0.1)

    cards = [
        ("Example 3A: mA / kOhm Unit-Scale Mismatch",
         "Proposed: I_b1 [mA] = V_src [V] / R_load [Ohm]   (1000x factor missing)",
         "Stage 2 (7D SI Scales): FAILED — scale 0.001 vs 1.0 (num=unverified)",
         "Revised:  I_b1 [A] = V_src [V] / R_load [Ohm] -> VERIFIED (0.05 A)",
         2.48),
        ("Example 3B: Stage 5 KCL & Voltage Divider Sign Flips (No Numbers)",
         "Proposed: I_total = I_b1 - I_b2  |  V_out = V_in*R2 / (R1 - R2)",
         "Dim Check: PASS  |  Stage 5 (kcl / voltage_divider): FAILED (sign_inversion)",
         "Pinpoints flipped sign on I_b2 and R2 without numeric operating values",
         1.36),
        ("Example 3C: Passive Resistance & Joule Power",
         "Proposed: P_loss = I_line * R_wire (missing I^2)  |  R_1 = -100 Ohm",
         "Stage 2 catches [W] vs [V] mismatch; Stage 4 catches negative passive R",
         "Revised:  P_loss = I_line^2 * R_wire (R > 0) -> VERIFIED",
         0.26),
    ]
    for title, l1, l2, l3, y0 in cards:
        _box(ax2, 0.22, y0, 4.56, 0.96, fc=WHITE, ec=BORDER, lw=1.2, r=0.07)
        ax2.text(0.34, y0 + 0.79, title, ha="left", va="center", fontsize=7.0, fontweight="bold", color=NAVY)
        ax2.text(0.34, y0 + 0.56, l1, ha="left", va="center", fontsize=5.8, family="monospace", color=SLATE)
        ax2.text(0.34, y0 + 0.34, l2, ha="left", va="center", fontsize=5.9, fontweight="bold", color=RED)
        ax2.text(0.34, y0 + 0.14, l3, ha="left", va="center", fontsize=5.9, fontweight="bold", color=GREEN)

    fig.tight_layout(pad=0.25)
    fig.savefig(FIG_DIR / "fig4_domain_electrical.png", dpi=300)
    plt.close(fig)


# =============================================================================
# FIG 5: FIELD 4 — FLUID SYSTEMS (PUMP-PIPE CONTINUITY + STAGE 5 BERNOULLI)
# =============================================================================
def make_fig5_fluids() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.05), dpi=300)
    for ax in (ax1, ax2):
        ax.set_xlim(0, 5.0)
        ax.set_ylim(0, 4.0)
        ax.axis("off")

    # ---- Panel A: Centrifugal Pump + Continuity Taper ----
    ax1.text(2.5, 3.82, "(a) Pump & Pipe Network: Station Swap & Continuity A₁v₁ = A₂v₂",
             ha="center", va="center", fontsize=9.1, fontweight="bold", color=NAVY)
    _box(ax1, 0.12, 0.15, 4.76, 3.45, fc=BG, ec=BORDER, lw=1.1, r=0.1)

    # Suction zone (wide pipe)
    _box(ax1, 0.26, 1.44, 1.72, 1.48, fc=RED_SOFT, ec=RED, lw=1.7, r=0.09)
    ax1.text(1.12, 2.74, "STATION 1 (SUCTION)", ha="center", va="center", fontsize=7.5, fontweight="bold", color=RED)
    ax1.add_patch(Rectangle((0.36, 2.02), 1.82, 0.44, fc=WHITE, ec=RED, lw=1.6, zorder=3))
    ax1.add_patch(Rectangle((0.36, 2.06), 1.82, 0.36, fc=RED, alpha=0.14, zorder=3))
    _arrow(ax1, 0.55, 2.24, 1.70, 2.24, color=RED, lw=1.7)
    ax1.text(1.12, 1.66, "A₁=0.04 m², v₁=2.0 m/s\nP₁ = 150 kPa", ha="center", va="center", fontsize=6.8, family="monospace", fontweight="bold", color=NAVY)

    # Discharge zone (narrower higher-velocity pipe)
    _box(ax1, 3.00, 1.78, 1.76, 1.48, fc=BLUE_SOFT, ec=BLUE, lw=1.7, r=0.09)
    ax1.text(3.88, 3.08, "STATION 2 (DISCHARGE)", ha="center", va="center", fontsize=6.6, fontweight="bold", color=BLUE)
    ax1.add_patch(Rectangle((2.76, 2.46), 1.88, 0.26, fc=WHITE, ec=BLUE, lw=1.6, zorder=3))
    ax1.add_patch(Rectangle((2.76, 2.49), 1.88, 0.20, fc=BLUE, alpha=0.18, zorder=3))
    _arrow(ax1, 3.10, 2.59, 4.48, 2.59, color=BLUE, lw=1.8)
    ax1.text(3.88, 2.02, "A₂=0.02 m², v₂=4.0 m/s\nP₂ = 420 kPa", ha="center", va="center", fontsize=6.8, family="monospace", fontweight="bold", color=NAVY)

    # Centrifugal Pump
    pump = Circle((2.50, 2.24), 0.40, facecolor=WHITE, edgecolor=NAVY, lw=2.0, zorder=5)
    ax1.add_patch(pump)
    # Impeller blades
    for ang in (0, 90, 180, 270):
        rad = math.radians(ang + 25)
        ax1.plot([2.50, 2.50 + 0.26 * math.cos(rad)], [2.24, 2.24 + 0.26 * math.sin(rad)], color=TEAL, lw=2.2, zorder=6)
    ax1.plot(2.50, 2.24, "o", color=NAVY, ms=5, zorder=7)
    ax1.text(2.50, 1.66, "PUMP\nη_p ≤ 1.0", ha="center", va="center", fontsize=7.3, fontweight="bold", color=NAVY)

    # Swap arc
    _arrow(ax1, 3.12, 3.26, 1.25, 2.94, color=RED, lw=1.7, ls="--", rad=0.22)

    _box(ax1, 0.22, 0.24, 4.56, 0.96, fc=WHITE, ec=RED, lw=1.1, r=0.06)
    ax1.text(2.50, 0.72, "Swapped Continuity: Q_check = A₁·v₂ − A₂·v₁ (all 4 vars present!)\nDim Check: PASS (m³/s) | Role-Set Dict: MISS | Cl(N,0) AST: CAUGHT\n+ 2nd-Law Pump Efficiency: η_pump = 1.15 > 1.0 -> REJECTED",
             ha="center", va="center", fontsize=5.9, fontweight="bold", color=RED)

    # ---- Panel B: Stage 5 Bernoulli & Darcy-Weisbach ----
    ax2.text(2.5, 3.82, "(b) Worked Examples: Stage 5 Bernoulli & Darcy-Weisbach",
             ha="center", va="center", fontsize=9.1, fontweight="bold", color=NAVY)
    _box(ax2, 0.12, 0.15, 4.76, 3.45, fc=BG, ec=BORDER, lw=1.1, r=0.1)

    cards = [
        ("Example 4A: Stage 5 Steady Bernoulli — Missing Kinetic Head",
         "Proposed: P_1 + rho*g*z_1 = P_2 + rho*g*z_2     (Dims: [Pa]==[Pa] PASS)",
         "Stage 5 (bernoulli_steady): FAILED — missing_term (0.5*rho*v_1^2, v_2^2)",
         "Detects omitted dynamic-head terms symbolically with zero numbers!",
         2.48),
        ("Example 4B: Darcy-Weisbach Missing Factor 2 & Gravity g",
         "Missing g: h_f = f*(L/D)*(v^2/2) -> Stage 2 Dim FAIL (m^2/s^2 vs m)",
         "Missing 2: h_f = f*(L/D)*(v^2/g) -> Stage 5 FAIL (constant_factor = 2)",
         "Combined Stages 2 + 5 catch both dimensional & constant errors",
         1.36),
        ("Example 4C: Arbitrary 1.18x Minor-Loss Factor (Honest Boundary)",
         "Proposed: h_tot = 1.18 * f_d * (L/D) * (v_1^2 / (2*g))",
         "Status: DIMENSIONALLY_CONSISTENT_UNVERIFIED (never false VERIFIED)",
         "Flags unexplained dimensionless multiplier 1.18 on dimensionless f_d",
         0.26),
    ]
    for title, l1, l2, l3, y0 in cards:
        _box(ax2, 0.22, y0, 4.56, 0.96, fc=WHITE, ec=BORDER, lw=1.2, r=0.07)
        ax2.text(0.34, y0 + 0.79, title, ha="left", va="center", fontsize=7.0, fontweight="bold", color=NAVY)
        ax2.text(0.34, y0 + 0.56, l1, ha="left", va="center", fontsize=5.8, family="monospace", color=SLATE)
        ax2.text(0.34, y0 + 0.34, l2, ha="left", va="center", fontsize=5.9, fontweight="bold", color=RED if "FAIL" in l2 else AMBER)
        ax2.text(0.34, y0 + 0.14, l3, ha="left", va="center", fontsize=5.9, fontweight="bold", color=GREEN if "Honest" not in title else TEAL)

    fig.tight_layout(pad=0.25)
    fig.savefig(FIG_DIR / "fig5_domain_fluids.png", dpi=300)
    plt.close(fig)


# =============================================================================
# FIG 6: N=240 UNSEEN BENCHMARK + STAGE 5 LAW + CROSS-DOMAIN ONNX
# =============================================================================
def make_fig6_benchmarks() -> None:
    u240 = json.loads((ROOT / "benchmarks" / "results" / "unseen_240_benchmark.json").read_text(encoding="utf-8"))
    law40 = json.loads((ROOT / "benchmarks" / "results" / "exact_governing_law_benchmark.json").read_text(encoding="utf-8"))
    ind64 = json.loads((ROOT / "benchmarks" / "results" / "independent_cross_domain_and_baseline.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=300)

    # Panel A: N=240 Exact Accuracy + Error Recall (6-way incl. Clifford vs AST isolation)
    m_keys = [
        ("1_unverified_llm_output", "Unverified\nLLM"),
        ("2_integer_si_checker", "Integer-SI\nChecker"),
        ("3_sympy_cas_baseline", "SymPy 1.14\nCAS"),
        ("4_role_set_dict_plus_7d_si", "Role-Set +\n7D SI"),
        ("5_conventional_ast_dict_plus_all_rules", "AST Dict +\nAll Rules"),
        ("6_orthog_physguard_complete", "Orthog-\nPhysGuard"),
    ]
    labels = [lbl for _, lbl in m_keys]
    acc = [u240["methods"][k]["exact_accuracy_pct"] for k, _ in m_keys]
    recall = [u240["methods"][k]["error_recall_pct"] for k, _ in m_keys]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, acc, w, label="Exact Accuracy (%)", color=[MUTED, SLATE, BLUE, BLUE, INDIGO, TEAL])
    b2 = ax1.bar(x + w / 2, recall, w, label="Defect Recall (%)", color="#94A3B8", alpha=0.55, edgecolor=NAVY, lw=0.7)
    for bar in b1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=NAVY)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.2)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Score (%)", fontsize=8.2, color=NAVY)
    ax1.set_title("(a) N = 240 Unseen 4-Domain Suite (Clifford vs. AST Isolated)", fontsize=8.9, fontweight="bold", color=NAVY)
    ax1.legend(loc="upper left", fontsize=7.2)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: Stage 5 Zero-Numeric (N=40) + Live Local ONNX Cross-Domain (N=12)
    s5_labels = ["Dim Only\n(N=40 Laws)", "4-Stage\n(No Law)", "5-Stage\nLaw Verif.", "ONNX\nLLM Alone", "ONNX\nGrammar", "ONNX 7D SI\n(Zero-Oracle)"]
    s5_vals = [
        round(law40["methods"]["dimensional_analysis_alone"]["accuracy"] * 100.0, 1),
        round(law40["methods"]["orthog_physguard_4stage"]["accuracy"] * 100.0, 1),
        round(law40["methods"]["orthog_physguard_5stage"]["accuracy"] * 100.0, 1),
        ind64["study_d_12_prompt_cross_domain_live_onnx"]["models"][1]["modes"]["llm_alone"]["dim_accuracy_pct"],
        ind64["study_d_12_prompt_cross_domain_live_onnx"]["models"][1]["modes"]["grammar_trie_all_domains"]["dim_accuracy_pct"],
        ind64["study_d_12_prompt_cross_domain_live_onnx"]["models"][1]["modes"]["deployment_derived_7d_si_trie"]["dim_accuracy_pct"],
    ]
    colors = [SLATE, BLUE, INDIGO, MUTED, SLATE, TEAL]
    x2 = np.arange(len(s5_labels))
    bars = ax2.bar(x2, s5_vals, 0.58, color=colors)
    for bar in bars:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=NAVY)
    ax2.axvline(2.5, color=BORDER, ls="--", lw=1.2)
    ax2.text(1.0, 108, "Zero-Numeric Laws (N=40)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=INDIGO)
    ax2.text(4.0, 108, "GPT-2 ONNX 4-Domain (N=12)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=TEAL)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(s5_labels, fontsize=7.0)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Accuracy (%)", fontsize=8.2, color=NAVY)
    ax2.set_title("(b) Stage 5 Symbolic Laws & Live Local ONNX Decoding", fontsize=8.9, fontweight="bold", color=NAVY)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout(pad=0.35)
    fig.savefig(FIG_DIR / "fig6_benchmarks_240_and_law.png", dpi=300)
    plt.close(fig)


# =============================================================================
# FIG 7: ALGEBRAIC CAPACITY (d=16, K=2..64) + CONFOUND-FREE NEURAL ABLATION
# =============================================================================
def make_fig7_clifford_and_ablation() -> None:
    cap = json.loads((ROOT / "benchmarks" / "results" / "algebraic_capacity_and_binding.json").read_text(encoding="utf-8"))
    abl = json.loads((ROOT / "benchmarks" / "results" / "llm_internal_structure_ablation.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), dpi=300)

    # Panel A: Identical 16D Payload Recovery Error vs K
    rows = cap["capacity_and_binding_comparison"]
    ks = [r["K_bindings"] for r in rows]
    cl_err = [r["clifford_cl_n0"]["max_l2_err"] for r in rows]
    hrr_err = [r["hrr_identical_payload"]["mean_l2_err"] for r in rows]
    map_err = [r["map_vsa_identical_payload"]["mean_l2_err"] for r in rows]
    non_err = [r["non_orth_linear"]["mean_l2_err"] for r in rows]

    ax1.plot(ks, hrr_err, "o-", color=RED, lw=2.0, label="HRR Circular Conv (matched floats)")
    ax1.plot(ks, map_err, "s--", color=AMBER, lw=2.0, label="MAP Bipolar VSA (matched floats)")
    ax1.plot(ks, non_err, "^:", color=BLUE, lw=2.0, label="Non-Orthogonal Linear Projection")
    ax1.plot(ks, cl_err, "D-", color=TEAL, lw=2.5, label="Clifford Cl(N,0) Sparse (0.00e+00)")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ks)
    ax1.set_xticklabels([str(k) for k in ks], fontsize=7.8)
    ax1.set_xlabel("Simultaneous Component-Role Bindings K (d = 16 identical payloads)", fontsize=7.8, color=NAVY)
    ax1.set_ylabel("Payload Recovery L2 Error", fontsize=8.0, color=NAVY)
    ax1.set_title("(a) Identical-Payload Binding Interference (K = 2..64)", fontsize=8.9, fontweight="bold", color=NAVY)
    ax1.legend(loc="center right", fontsize=6.9, framealpha=0.95)
    ax1.grid(True, linestyle=":", alpha=0.5)

    # Panel B: Confound-Free Verifier-OFF Neural Ablation (K=3, K=6, K=6 Reordered)
    variants = ["baseline", "non_orth_projection", "hrr_hadamard_vsa", "orthog_subspace"]
    v_labels = ["Baseline\n(Role FFN)", "Non-Orth\nTwin", "Hadamard\nVSA", "Orthog\nSO(32)"]
    k3_m = [abl["by_clause_count"]["K_3_clauses"][v]["mean_unfamiliar_acc_pct"] for v in variants]
    k6_m = [abl["by_clause_count"]["K_6_clauses"][v]["mean_unfamiliar_acc_pct"] for v in variants]
    k6_s = [abl["by_clause_count"]["K_6_clauses"][v]["std_unfamiliar_acc_pct"] for v in variants]
    k6_r = [abl["by_clause_count"]["K_6_clauses"][v]["mean_reordered_unfamiliar_acc_pct"] for v in variants]

    x = np.arange(len(variants))
    w = 0.26
    ax2.bar(x - w, k3_m, w, label="K=3 Unfamiliar", color="#93C5FD")
    ax2.bar(x, k6_m, w, yerr=k6_s, capsize=3, label="K=6 Unfamiliar (±1σ)", color=TEAL, error_kw=dict(ecolor=NAVY, lw=1.1))
    ax2.bar(x + w, k6_r, w, label="K=6 Reordered Unfam.", color=RED, alpha=0.78)
    for i, val in enumerate(k6_m):
        ax2.text(x[i], val + k6_s[i] + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=NAVY)
    ax2.set_xticks(x)
    ax2.set_xticklabels(v_labels, fontsize=7.4)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Accuracy (%, Verifier OFF)", fontsize=8.0, color=NAVY)
    ax2.set_title("(b) Confound-Free Neural Ablation (Identical role_masks)", fontsize=8.9, fontweight="bold", color=NAVY)
    ax2.legend(loc="lower left", fontsize=6.8, framealpha=0.95)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout(pad=0.35)
    fig.savefig(FIG_DIR / "fig7_clifford_and_ablation.png", dpi=300)
    plt.close(fig)


def main() -> int:
    make_fig1_architecture()
    make_fig2_hvac()
    make_fig3_mechanics()
    make_fig4_electrical()
    make_fig5_fluids()
    make_fig6_benchmarks()
    make_fig7_clifford_and_ablation()
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"Generated {p.name} ({p.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
