#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR Commercial
# Copyright (c) 2026 Ahmed Hussein (AReCoS LLC)
"""Generate pure-vector PDF data charts in clean AReCoS Unified Role-Color publication style.

All architectural diagrams and physical schematics live in native vector TikZ inside
orthog_physguard_v022.tex. This script generates ONLY the 3 quantitative data plots
as crisp vector PDFs under paper/figures/:
  - chart_beam_deflection.pdf   (Exact analytical Euler-Bernoulli cantilever deflection)
  - chart_benchmarks_240.pdf    (N=240 unseen + Clifford-vs-AST isolation + Stage 5 + ONNX)
  - chart_clifford_ablation.pdf (Cl(N,0) capacity K=2..64 + confound-free K=3/K=6 ablation)

Color & chart rules follow the unified role-color palette (paper/physguardDiagramStyles.tex):
  - Baselines in borderSlate (#B9C6CC) / inkMuted (#4E5E69)
  - Orthog-PhysGuard in ctrlDeep (#1F4E9E) / modelLine (#2E8B57)
  - Key accent / callout in allocLine (#E0701F)
  - Signal Red (#DC2626) strictly for faults/interference
  - Clean thin axes (0.6pt), top & right spines removed, subtle horizontal gridlines, pure vector PDF.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Unified role-color publication palette
INK = "#14212A"
MUTED = "#4E5E69"
LINE = "#B9C6CC"
PAPER = "#F4F5F7"
CTRL_FILL = "#D3E6F8"
CTRL_LINE = "#2F6DB0"
CTRL_DEEP = "#1F4E9E"
MODEL_LIGHT = "#E6F4EC"
MODEL_LINE = "#2E8B57"
MODEL_DARK = "#175636"
ALLOC_LINE = "#E0701F"
FAULT = "#DC2626"
FAULT_SOFT = "#FEE2E2"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.edgecolor": LINE,
    "axes.linewidth": 0.65,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
})


def _clean_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(LINE)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(length=3, width=0.6, labelsize=7.5)


# =============================================================================
# CHART 1: EXACT ANALYTICAL EULER-BERNOULLI CANTILEVER DEFLECTION (VECTOR PDF)
# =============================================================================
def make_beam_chart() -> None:
    fig, ax = plt.subplots(figsize=(5.3, 2.85))
    L, E, I = 2.0, 200e9, 5e-6
    x = np.linspace(0, L, 240)
    xi = x / L
    d_ok = (4000.0 * L**3 / (3 * E * I)) * 1000.0   # 10.67 mm
    d_sw = (12000.0 * L**3 / (3 * E * I)) * 1000.0  # 32.00 mm
    w_ok = -d_ok * (1.5 * xi**2 - 0.5 * xi**3)
    w_sw = -d_sw * (1.5 * xi**2 - 0.5 * xi**3)

    # Fixed support wall & bolted flange (neutral grey + controller blue)
    ax.axvspan(-0.14, 0.0, facecolor=PAPER, edgecolor=MUTED, hatch="///", lw=0.7)
    ax.add_patch(Rectangle((0.0, -6.0), 0.075, 12.0, facecolor=CTRL_FILL, edgecolor=CTRL_LINE, lw=1.0, zorder=4))
    ax.plot([0.038, 0.038], [3.6, -3.6], "s", color=CTRL_DEEP, markersize=3.5, zorder=5)

    # Curves
    ax.plot(x, np.zeros_like(x), "--", color=LINE, lw=1.0)
    ax.plot(x, w_ok, color=MODEL_LINE, lw=2.1, zorder=4)
    ax.plot(x, w_sw, color=FAULT, lw=2.0, ls="-.", zorder=4)
    ax.fill_between(x, w_ok, w_sw, color=FAULT, alpha=0.07)

    # Clean vertical orthogonal force arrows at tip x = L
    ax.annotate("", xy=(L, -d_ok + 0.6), xytext=(L, 4.8),
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=MODEL_LINE, lw=1.5))
    ax.annotate("", xy=(L, -d_sw + 0.6), xytext=(L, -d_ok - 1.2),
                arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", color=FAULT, lw=1.5))

    # Direct end-of-curve labels (DESIGN_GUIDE.md: no legend boxes over curves!)
    ax.text(2.04, 0.0, "Undeformed", fontsize=6.8, color=MUTED, va="center")
    ax.text(2.04, -d_ok, f"Correct: F_tip = 4 kN\n(δ = {d_ok:.1f} mm)", fontsize=6.9, fontweight="bold", color=MODEL_DARK, va="center")
    ax.text(2.04, -d_sw, f"Swapped: F_bolt = 12 kN\n(3× overload, δ = {d_sw:.1f} mm)", fontsize=6.9, fontweight="bold", color=FAULT, va="center")
    ax.text(0.11, -18.5, "Flange bolt\nF_bolt = 12 kN [N]", fontsize=6.8, color=CTRL_DEEP, fontweight="bold")
    ax.plot([0.06, 0.06, 0.10], [-4.5, -17.5, -17.5], color=CTRL_LINE, lw=0.8)  # orthogonal leader!

    ax.set_xlim(-0.14, 2.78)
    ax.set_ylim(-37.5, 8.0)
    ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xlabel("Cantilever Span x [m]  (E = 200 GPa, I_xx = 5×10⁻⁶ m⁴)", fontsize=7.6, color=INK)
    ax.set_ylabel("Deflection w(x) [mm]", fontsize=7.6, color=INK)
    ax.set_title("Exact Euler-Bernoulli Deflection: Same-Unit Swap Impact", fontsize=8.4, fontweight="bold", color=INK, loc="left", pad=6)
    ax.grid(axis="y", color=LINE, linestyle=":", linewidth=0.55, alpha=0.65)
    _clean_axes(ax)

    fig.tight_layout(pad=0.35)
    fig.savefig(FIG_DIR / "chart_beam_deflection.pdf")
    plt.close(fig)


# =============================================================================
# CHART 2: N=240 UNSEEN + STAGE 5 LAWS + ONNX (CLEAN HORIZONTAL BAR STYLE)
# =============================================================================
def make_benchmarks_chart() -> None:
    u240 = json.loads((ROOT / "benchmarks" / "results" / "unseen_240_benchmark.json").read_text(encoding="utf-8"))
    law40 = json.loads((ROOT / "benchmarks" / "results" / "exact_governing_law_benchmark.json").read_text(encoding="utf-8"))
    ind64 = json.loads((ROOT / "benchmarks" / "results" / "independent_cross_domain_and_baseline.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(10.4, 3.2),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.72},
    )

    # Panel A: Horizontal bars (clean bar style: baselines grey, Orthog deep blue/green, value at bar end)
    rows = [
        ("1_unverified_llm_output", "Unverified input eqs (fixtures)", LINE),
        ("2_integer_si_checker", "Integer-SI checker", LINE),
        ("3_sympy_cas_baseline", "SymPy 1.14 CAS baseline", "#94A3B8"),
        ("4_role_set_dict_plus_7d_si", "Role-set dict + 7D SI", "#94A3B8"),
        ("5_conventional_ast_dict_plus_all_rules", "AST dict + rules (Clifford OFF)", CTRL_LINE),
        ("6_orthog_physguard_complete", "Orthog-PhysGuard complete", CTRL_DEEP),
    ]
    y = np.arange(len(rows))
    vals = [u240["methods"][k]["exact_accuracy_pct"] for k, _, _ in rows]
    cols = [c for _, _, c in rows]
    labels = [lbl for _, lbl, _ in rows]

    bars = ax1.barh(y, vals, height=0.56, color=cols, edgecolor="none")
    for idx, (bar, (k, _, _)) in enumerate(zip(bars, rows)):
        v = bar.get_width()
        missed = u240["methods"][k]["missed_errors"]
        txt_col = ALLOC_LINE if idx == len(rows) - 1 else (CTRL_DEEP if idx == len(rows) - 2 else MUTED)
        ax1.text(v + 2.0, bar.get_y() + bar.get_height() / 2,
                 f"{v:.1f}% ({missed} missed)", va="center", ha="left",
                 fontsize=6.9, fontweight="bold" if idx >= len(rows) - 2 else "normal", color=txt_col)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.2, color=INK)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 146)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xlabel("Exact Status Accuracy (%, higher is better)", fontsize=7.5, color=INK)
    ax1.set_title("(a) N = 240 Unseen Suite (Clifford vs. AST)", fontsize=8.2, fontweight="bold", color=INK, loc="left", pad=6)
    ax1.grid(axis="x", color=LINE, linestyle=":", linewidth=0.55, alpha=0.65)
    _clean_axes(ax1)

    # Panel B: Stage 5 Zero-Numeric Laws (N=40) + GPT-2 ONNX Cross-Domain (N=12)
    s5_rows = [
        ("7D SI only (N=40 laws)", round(law40["methods"]["dimensional_analysis_alone"]["accuracy"] * 100.0, 1), LINE),
        ("4-Stage, no law check", round(law40["methods"]["orthog_physguard_4stage"]["accuracy"] * 100.0, 1), "#94A3B8"),
        ("5-Stage governing law", round(law40["methods"]["orthog_physguard_5stage"]["accuracy"] * 100.0, 1), MODEL_LINE),
        ("GPT-2 ONNX unconstrained", ind64["study_d_12_prompt_cross_domain_live_onnx"]["models"][1]["modes"]["llm_alone"]["dim_accuracy_pct"], LINE),
        ("GPT-2 ONNX grammar trie", ind64["study_d_12_prompt_cross_domain_live_onnx"]["models"][1]["modes"]["grammar_trie_all_domains"]["dim_accuracy_pct"], "#94A3B8"),
        ("GPT-2 ONNX 7D SI (0-oracle)", ind64["study_d_12_prompt_cross_domain_live_onnx"]["models"][1]["modes"]["deployment_derived_7d_si_trie"]["dim_accuracy_pct"], CTRL_DEEP),
    ]
    y2 = np.arange(len(s5_rows))
    bars2 = ax2.barh(y2, [v for _, v, _ in s5_rows], height=0.56, color=[c for _, _, c in s5_rows])
    ax2.axhline(2.5, color=LINE, ls="--", lw=0.8)
    for idx, (bar, (_, v, _)) in enumerate(zip(bars2, s5_rows)):
        tc = MODEL_DARK if idx == 2 else (CTRL_DEEP if idx == 5 else MUTED)
        ax2.text(v + 2.2, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", ha="left",
                 fontsize=7.1, fontweight="bold" if idx in (2, 5) else "normal", color=tc)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([lbl for lbl, _, _ in s5_rows], fontsize=7.2, color=INK)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 124)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Accuracy (%, higher is better)", fontsize=7.5, color=INK)
    ax2.set_title("(b) Stage 5 Laws & Live ONNX Decoding", fontsize=8.2, fontweight="bold", color=INK, loc="left", pad=6)
    ax2.grid(axis="x", color=LINE, linestyle=":", linewidth=0.55, alpha=0.65)
    _clean_axes(ax2)

    fig.savefig(FIG_DIR / "chart_benchmarks_240.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# =============================================================================
# CHART 3: ALGEBRAIC CAPACITY + CONFOUND-FREE NEURAL ABLATION (VECTOR PDF)
# =============================================================================
def make_clifford_ablation_chart() -> None:
    cap = json.loads((ROOT / "benchmarks" / "results" / "algebraic_capacity_and_binding.json").read_text(encoding="utf-8"))
    abl = json.loads((ROOT / "benchmarks" / "results" / "llm_internal_structure_ablation.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.05))

    # Panel A: Identical 16D payload recovery L2 error (lower is better)
    rows = cap["capacity_and_binding_comparison"]
    ks = [r["K_bindings"] for r in rows]
    cl_err = [r["clifford_cl_n0"]["max_l2_err"] for r in rows]
    hrr_err = [r["hrr_identical_payload"]["mean_l2_err"] for r in rows]
    map_err = [r["map_vsa_identical_payload"]["mean_l2_err"] for r in rows]
    non_err = [r["non_orth_linear"]["mean_l2_err"] for r in rows]

    ax1.plot(ks, hrr_err, "o-", color=FAULT, lw=1.6, ms=4, label="HRR circular conv (matched)")
    ax1.plot(ks, map_err, "s--", color=ALLOC_LINE, lw=1.6, ms=4, label="MAP bipolar VSA (matched)")
    ax1.plot(ks, non_err, "^:", color=MUTED, lw=1.5, ms=4, label="Non-orthogonal linear")
    ax1.plot(ks, cl_err, "D-", color=MODEL_LINE, lw=2.1, ms=4.5, label="Clifford Cl(N,0) sparse (0.00)")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ks)
    ax1.set_xticklabels([str(k) for k in ks], fontsize=7.4)
    ax1.set_ylim(-0.08, 1.48)
    ax1.set_xlabel("Simultaneous Bindings K (d = 16 identical payloads)", fontsize=7.6, color=INK)
    ax1.set_ylabel("Recovery L2 Error (lower is better)", fontsize=7.6, color=INK)
    ax1.set_title("(a) Identical-Payload Binding Interference", fontsize=8.3, fontweight="bold", color=INK, loc="left", pad=6)
    ax1.legend(loc="center right", fontsize=6.6, frameon=True, facecolor="white", edgecolor=LINE)
    ax1.grid(axis="y", color=LINE, linestyle=":", linewidth=0.55, alpha=0.65)
    _clean_axes(ax1)

    # Panel B: Confound-free Verifier-OFF Neural Ablation
    variants = ["baseline", "non_orth_projection", "hrr_hadamard_vsa", "orthog_subspace"]
    v_labels = ["Baseline\n(Role FFN)", "Non-Orth\nTwin", "Hadamard\nVSA", "Orthog\nSO(32)"]
    k3_m = [abl["by_clause_count"]["K_3_clauses"][v]["mean_unfamiliar_acc_pct"] for v in variants]
    k6_m = [abl["by_clause_count"]["K_6_clauses"][v]["mean_unfamiliar_acc_pct"] for v in variants]
    k6_s = [abl["by_clause_count"]["K_6_clauses"][v]["std_unfamiliar_acc_pct"] for v in variants]
    k6_r = [abl["by_clause_count"]["K_6_clauses"][v]["mean_reordered_unfamiliar_acc_pct"] for v in variants]

    x = np.arange(len(variants))
    w = 0.26
    ax2.bar(x - w, k3_m, w, label="K=3 unfamiliar", color=LINE)
    ax2.bar(x, k6_m, w, yerr=k6_s, capsize=2.5, label="K=6 unfamiliar (±1σ)", color=CTRL_DEEP, error_kw=dict(ecolor=INK, lw=0.9))
    ax2.bar(x + w, k6_r, w, label="K=6 reordered (limit)", color=ALLOC_LINE, alpha=0.88)
    for i, val in enumerate(k6_m):
        ax2.text(x[i], val + k6_s[i] + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=CTRL_DEEP)
    ax2.set_xticks(x)
    ax2.set_xticklabels(v_labels, fontsize=7.3, color=INK)
    ax2.set_ylim(0, 134)
    ax2.set_yticks([0, 25, 50, 75, 100])
    ax2.set_ylabel("Accuracy (%, Verifier OFF)", fontsize=7.6, color=INK)
    ax2.set_title("(b) Confound-Free Neural Ablation (Identical role_masks)", fontsize=8.3, fontweight="bold", color=INK, loc="left", pad=6)
    ax2.legend(loc="upper center", ncol=3, fontsize=6.4, frameon=True, facecolor="white", edgecolor=LINE, columnspacing=0.9, handlelength=1.4)
    ax2.grid(axis="y", color=LINE, linestyle=":", linewidth=0.55, alpha=0.65)
    _clean_axes(ax2)

    fig.savefig(FIG_DIR / "chart_clifford_ablation.pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def main() -> int:
    make_beam_chart()
    make_benchmarks_chart()
    make_clifford_ablation_chart()
    for p in sorted(FIG_DIR.glob("*.pdf")):
        print(f"Generated vector PDF: {p.name} ({p.stat().st_size:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
