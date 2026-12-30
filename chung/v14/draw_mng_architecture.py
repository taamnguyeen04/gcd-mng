"""Generate publication-ready vector architecture diagram for MNG (Mutual-Neighbour Grouping).

Color-coded to match all paper figures (Okabe-Ito palette):
  - Multi-Prototype (M)   : #0072B2 (blue)
  - Mutual-kNN Graph      : #475569 (slate)
  - Tail-Aware Ratio (T)  : #E69F00 (amber)
  - Pseudo K/N Gate (K)   : #009E73 (teal)
  - Cut & Assignment      : #6D28D9 (purple)

Outputs (300 dpi PNG + vector PDF):
  - fig0_mng_architecture.png
  - fig0_mng_architecture.pdf
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Rectangle
import numpy as np


def box(ax, x, y, w, h, fc="#ffffff", ec="#cbd5e1", lw=1.4, rad=0.015, z=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.8, rad=0.0, z=5, style="-|>", ms=13):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        mutation_scale=ms,
        color=color,
        linewidth=lw,
        zorder=z,
    )
    ax.add_patch(a)
    return a


def stage_header(ax, x, y, w, title, badge, color):
    # Top colored pill/bar inside card
    hh = 0.056
    box(ax, x + 0.006, y - hh - 0.006, w - 0.012, hh, fc=color, ec="none", lw=0, rad=0.010, z=3)
    ax.text(x + 0.015, y - hh / 2 - 0.006, badge, color="white", fontsize=8.5, fontweight="bold", va="center", ha="left", zorder=4)
    ax.text(x + w - 0.014, y - hh / 2 - 0.006, title, color="white", fontsize=8.8, fontweight="bold", va="center", ha="right", zorder=4)


def draw_architecture(out_dir: Path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    fig = plt.figure(figsize=(15.6, 6.2), dpi=300)
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Colors
    C_IN = "#334155"
    C_M = "#0072B2"
    C_G = "#475569"
    C_T = "#D97706"  # crisp amber for text/border
    C_T_FILL = "#FFFBEB"
    C_K = "#009E73"
    C_K_FILL = "#ECFDF5"
    C_OUT = "#5B21B6"

    # Title banner
    ax.text(
        0.5, 0.962,
        "MNG: Size-Free Mutual-Neighbour Grouping for Long-Tail & Fine-Grained GCD",
        ha="center", va="center", fontsize=13.5, fontweight="bold", color="#0F172A",
    )
    ax.text(
        0.5, 0.922,
        "Plug-and-play post-hoc grouping over any GCD host embeddings (BaCon, SimGCD, SelEx) — zero training changes, zero unlabelled-split label leakage",
        ha="center", va="center", fontsize=9.0, color="#475569",
    )

    # Card vertical span
    Y0 = 0.135
    H = 0.745
    Y_TOP = Y0 + H

    # =========================================================================
    # CARD 0: INPUT EMBEDDINGS
    # =========================================================================
    x0, w0 = 0.012, 0.145
    box(ax, x0, Y0, w0, H, fc="#F8FAFC", ec="#94A3B8", lw=1.4, rad=0.014)
    stage_header(ax, x0, Y_TOP, w0, "Input Features", "0", C_IN)

    # Host pill
    box(ax, x0 + 0.010, 0.725, w0 - 0.020, 0.072, fc="#E2E8F0", ec="#64748B", lw=1.0, rad=0.010, z=3)
    ax.text(x0 + w0 / 2, 0.774, "Any GCD Host", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(x0 + w0 / 2, 0.745, "BaCon / SimGCD / SelEx", ha="center", va="center", fontsize=7.5, color="#334155", zorder=4)

    arrow(ax, x0 + w0 / 2, 0.720, x0 + w0 / 2, 0.675, color="#475569", lw=1.4, ms=10)

    # Mini imbalanced feature cloud
    box(ax, x0 + 0.010, 0.375, w0 - 0.020, 0.290, fc="white", ec="#CBD5E1", lw=1.0, rad=0.010, z=3)
    rng = np.random.default_rng(7)
    # Large head known cloud (teal diamonds + gray dots)
    hx = x0 + 0.056 + rng.normal(0, 0.014, 24)
    hy = 0.575 + rng.normal(0, 0.028, 24)
    ax.scatter(hx[:10], hy[:10], s=22, marker="D", color=C_K, edgecolors="white", linewidths=0.4, zorder=4)
    ax.scatter(hx[10:], hy[10:], s=18, marker="o", color="#64748B", alpha=0.8, zorder=4)
    ax.text(x0 + 0.056, 0.642, "Head Known", ha="center", va="center", fontsize=7.0, fontweight="bold", color=C_K, zorder=5)

    # Medium head novel cloud
    nx = x0 + 0.112 + rng.normal(0, 0.011, 16)
    ny = 0.505 + rng.normal(0, 0.024, 16)
    ax.scatter(nx, ny, s=18, marker="o", color="#64748B", alpha=0.8, zorder=4)
    ax.text(x0 + 0.112, 0.562, "Head\nNovel", ha="center", va="center", fontsize=6.8, color="#334155", zorder=5)

    # Small tail novel cloud
    tx = x0 + 0.050 + rng.normal(0, 0.005, 5)
    ty = 0.430 + rng.normal(0, 0.010, 5)
    ax.scatter(tx, ty, s=18, marker="o", color="#DC2626", alpha=0.85, zorder=4)
    ax.text(x0 + 0.052, 0.396, "Rare Tail Novel", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#B91C1C", zorder=5)

    # Small tail known cloud
    tkx = x0 + 0.114 + rng.normal(0, 0.004, 4)
    tky = 0.415 + rng.normal(0, 0.008, 4)
    ax.scatter(tkx[:2], tky[:2], s=20, marker="D", color=C_K, edgecolors="white", linewidths=0.4, zorder=4)
    ax.scatter(tkx[2:], tky[2:], s=16, marker="o", color="#64748B", alpha=0.85, zorder=4)

    # Input specs
    ax.text(x0 + w0 / 2, 0.328, r"$\ell_2$-normalized features:", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(x0 + w0 / 2, 0.278, r"$\bullet\; (X_L, Y_L)$: $K$ Known" + "\n" + r"$\bullet\; X_U$: $N$ unlabelled" + "\n" + r"$\bullet\;$ Total classes $C$", ha="center", va="center", fontsize=7.4, color="#334155", linespacing=1.45, zorder=4)
    box(ax, x0 + 0.010, 0.155, w0 - 0.020, 0.058, fc="#FEF2F2", ec="#FCA5A5", lw=0.9, rad=0.008, z=3)
    ax.text(x0 + w0 / 2, 0.184, "Never reads $Y_U$ or $Y_{\\mathrm{test}}$", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#991B1B", zorder=4)

    # =========================================================================
    # CARD 1: MULTI-PROTOTYPE (M)
    # =========================================================================
    x1, w1 = 0.178, 0.178
    box(ax, x1, Y0, w1, H, fc="#F0F9FF", ec=C_M, lw=1.6, rad=0.014)
    stage_header(ax, x1, Y_TOP, w1, "Multi-Prototype (M)", "1", C_M)

    # Mini diagram: over-clustering 5C micro-prototypes + K locked anchors
    box(ax, x1 + 0.010, 0.425, w1 - 0.020, 0.375, fc="white", ec="#BAE6FD", lw=1.0, rad=0.010, z=3)
    ax.text(x1 + w1 / 2, 0.775, "Over-cluster $X_U$ into $5C$ micro-prototypes", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_M, zorder=4)

    # Aspect ratio compensation so circles look truly circular on 15.6x6.2 canvas
    ASPECT = 15.6 / 6.2

    def node_circle(cx, cy, r_y, fc, ec, lw=1.3, z=4):
        e = Ellipse((cx, cy), width=2.0 * r_y / ASPECT, height=2.0 * r_y, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
        ax.add_patch(e)
        return e

    # Head class -> 3 small micro circles + 1 anchor diamond
    for cx, cy, r, lbl in [
        (x1 + 0.048, 0.690, 0.036, "m1"),
        (x1 + 0.086, 0.708, 0.036, "m2"),
        (x1 + 0.072, 0.625, 0.035, "m3"),
    ]:
        node_circle(cx, cy, r, "#DBEAFE", C_M, lw=1.3, z=4)
        ax.text(cx, cy, lbl, ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_M, zorder=5)
    # Known Anchor A0
    ax.scatter([x1 + 0.038], [0.610], s=155, marker="D", color=C_K, edgecolors="#065F46", linewidths=1.2, zorder=5)
    ax.text(x1 + 0.038, 0.610, "$A_0$", ha="center", va="center", fontsize=6.6, fontweight="bold", color="white", zorder=6)
    ax.text(x1 + 0.068, 0.550, "Head splits into\nseveral pure micros", ha="center", va="center", fontsize=6.9, color="#334155", zorder=4)

    # Head novel -> 2 micro circles
    for cx, cy, r, lbl in [(x1 + 0.132, 0.680, 0.035, "m4"), (x1 + 0.146, 0.605, 0.034, "m5")]:
        node_circle(cx, cy, r, "#DBEAFE", C_M, lw=1.3, z=4)
        ax.text(cx, cy, lbl, ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_M, zorder=5)

    # Tail novel -> 1 preserved micro circle (highlighted!)
    node_circle(x1 + 0.048, 0.478, 0.030, "#FEE2E2", "#DC2626", lw=1.5, z=4)
    ax.text(x1 + 0.048, 0.478, "m6", ha="center", va="center", fontsize=7.0, fontweight="bold", color="#991B1B", zorder=5)
    ax.text(x1 + 0.114, 0.478, "Tail keeps its own\npure prototype!", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#B91C1C", zorder=4)

    # Bottom explanation box
    ax.text(
        x1 + w1 / 2, 0.335,
        "• $k$-means on $X_U$ with $\\min(N, 5C)$\n  gives small, pure micro-clusters.\n"
        "• Labelled $D_L$ forms $K$ Known\n  anchors ($0\\dots K{-}1$).\n"
        "• Total initial nodes: $M = K + 5C$.",
        ha="center", va="center", fontsize=7.4, color="#1E293B", linespacing=1.45, zorder=4,
    )
    box(ax, x1 + 0.010, 0.155, w1 - 0.020, 0.072, fc="#E0F2FE", ec=C_M, lw=0.9, rad=0.008, z=3)
    ax.text(x1 + w1 / 2, 0.191, "Why 5C? Prevents $k$-means\nfrom swallowing rare tail classes", ha="center", va="center", fontsize=7.1, fontweight="bold", color="#075985", zorder=4)

    # =========================================================================
    # CARD 2: MUTUAL-kNN JACCARD GRAPH
    # =========================================================================
    x2, w2 = 0.377, 0.178
    box(ax, x2, Y0, w2, H, fc="#F8FAFC", ec=C_G, lw=1.5, rad=0.014)
    stage_header(ax, x2, Y_TOP, w2, "Mutual-kNN Graph", "2", C_G)

    box(ax, x2 + 0.010, 0.455, w2 - 0.020, 0.345, fc="white", ec="#CBD5E1", lw=1.0, rad=0.010, z=3)
    ax.text(x2 + w2 / 2, 0.775, "Mutual links on $X_A = [X_L; X_U]$", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_G, zorder=4)

    # Nodes & edges mini-graph
    pts = {
        "A0": (x2 + 0.042, 0.655),
        "m1": (x2 + 0.078, 0.708),
        "m2": (x2 + 0.114, 0.660),
        "m3": (x2 + 0.078, 0.608),
        "m4": (x2 + 0.145, 0.560),
        "m5": (x2 + 0.130, 0.495),
        "m6": (x2 + 0.048, 0.502),
    }
    # Strong intra-class mutual edges
    for u, v, lw, col in [
        ("A0", "m1", 2.4, C_K),
        ("A0", "m3", 2.2, C_K),
        ("m1", "m2", 2.6, C_M),
        ("m2", "m3", 2.0, C_M),
        ("m1", "m3", 1.8, C_M),
        ("m4", "m5", 2.4, C_M),
    ]:
        ax.plot([pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]], color=col, linewidth=lw, alpha=0.85, zorder=3)
    # Weak dashed noise edge (pruned by mutual kNN)
    ax.plot([pts["m2"][0], pts["m4"][0]], [pts["m2"][1], pts["m4"][1]], color="#94A3B8", linewidth=1.0, linestyle=":", zorder=3)
    ax.plot([pts["m3"][0], pts["m6"][0]], [pts["m3"][1], pts["m6"][1]], color="#CBD5E1", linewidth=0.9, linestyle=":", zorder=3)

    for name, (px, py) in pts.items():
        if name == "A0":
            ax.scatter([px], [py], s=145, marker="D", color=C_K, edgecolors="#065F46", linewidths=1.1, zorder=5)
            ax.text(px, py, "$A_0$", ha="center", va="center", fontsize=6.4, fontweight="bold", color="white", zorder=6)
        elif name == "m6":
            node_circle(px, py, 0.029, "#FEE2E2", "#DC2626", lw=1.4, z=5)
            ax.text(px, py, name, ha="center", va="center", fontsize=6.7, fontweight="bold", color="#991B1B", zorder=6)
        else:
            node_circle(px, py, 0.030, "#DBEAFE", C_M, lw=1.3, z=5)
            ax.text(px, py, name, ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_M, zorder=6)

    ax.text(x2 + 0.095, 0.548, "weak/non-mutual\nbridges suppressed", ha="center", va="center", fontsize=6.5, color="#64748B", style="italic", zorder=4)

    # Formulas (cleanly spaced rows)
    box(ax, x2 + 0.010, 0.238, w2 - 0.020, 0.202, fc="#F1F5F9", ec="#94A3B8", lw=0.9, rad=0.008, z=3)
    ax.text(x2 + w2 / 2, 0.415, r"$k = \max(4,\; \mathrm{round}(2.5\sqrt{N/C}))$", ha="center", va="center", fontsize=7.3, color="#0F172A", zorder=4)
    ax.text(x2 + w2 / 2, 0.374, r"$M_{\mathrm{mut}} = A \odot A^\top$  (mutual $k$-NN)", ha="center", va="center", fontsize=7.3, color="#0F172A", zorder=4)
    ax.text(x2 + w2 / 2, 0.326, r"$w_{ij} = \frac{|N_k(i) \cap N_k(j)|}{|N_k(i) \cup N_k(j)|}$  (Jaccard)", ha="center", va="center", fontsize=7.5, color="#0F172A", zorder=4)
    ax.text(x2 + w2 / 2, 0.268, r"$W_{ab} = \sum_{i\in a,\, j\in b} w_{ij},\;\; \mathrm{vol}(a) = \sum_b W_{ab}$", ha="center", va="center", fontsize=7.1, color="#0F172A", zorder=4)
    ax.text(x2 + w2 / 2, 0.184, "Sparse prototype graph $W \\in \\mathbb{R}^{M\\times M}$\nNo cluster-size term in $W$", ha="center", va="center", fontsize=7.3, color="#334155", linespacing=1.4, zorder=4)

    # =========================================================================
    # CARD 3: TAIL-AWARE RATIO (T) + PSEUDO K/N GATE (K)  [CORE!]
    # =========================================================================
    x3, w3 = 0.576, 0.236
    box(ax, x3, Y0, w3, H, fc="#FFFDF7", ec=C_T, lw=1.8, rad=0.014)
    stage_header(ax, x3, Y_TOP, w3, "Tail-Aware (T) + K/N Gate (K)", "3", C_T)

    # Sub-block 3A: Tail-Aware Ratio (T)
    box(ax, x3 + 0.010, 0.565, w3 - 0.020, 0.235, fc=C_T_FILL, ec=C_T, lw=1.2, rad=0.010, z=3)
    ax.text(x3 + w3 / 2, 0.778, "Module T: Size-Free Tail-Aware Affinity", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#92400E", zorder=4)
    # Formula highlight box
    box(ax, x3 + 0.024, 0.665, w3 - 0.048, 0.088, fc="white", ec="#F59E0B", lw=1.1, rad=0.008, z=4)
    ax.text(
        x3 + w3 / 2, 0.709,
        r"$s(a, b) \;=\; \frac{W_{ab}}{\min(\mathrm{vol}(a),\; \mathrm{vol}(b))}$",
        ha="center", va="center", fontsize=10.5, fontweight="bold", color="#78350F", zorder=5,
    )
    ax.text(
        x3 + w3 / 2, 0.612,
        "• Max-heap greedily merges highest $s(a, b)$.\n"
        "• Dividing by $\\min(\\mathrm{vol})$ removes size bias:\n"
        "  large heads merge smoothly; rare tails stay intact.",
        ha="center", va="center", fontsize=7.2, color="#451A03", linespacing=1.35, zorder=4,
    )

    # Sub-block 3B: Pseudo Known/Novel Gate (K)
    box(ax, x3 + 0.010, 0.285, w3 - 0.020, 0.258, fc=C_K_FILL, ec=C_K, lw=1.3, rad=0.010, z=3)
    ax.text(x3 + w3 / 2, 0.520, "Module K: Pseudo Known/Novel Gate", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#065F46", zorder=4)

    # Gate rule 1 & rule 2 icons
    ax.text(
        x3 + 0.020, 0.448,
        "Rule 1 (Anchor Lock):  $A_i$ ↮ $A_j$  (never merge 2 anchors)\n"
        "Rule 2 (Anchor Room): Anchor $a{<}K$ accepts $b$ only if:",
        ha="left", va="center", fontsize=7.2, color="#064E3B", linespacing=1.45, zorder=4,
    )
    box(ax, x3 + 0.024, 0.345, w3 - 0.048, 0.068, fc="white", ec=C_K, lw=1.0, rad=0.008, z=4)
    ax.text(
        x3 + w3 / 2, 0.379,
        r"$\mathrm{size}(a)+\mathrm{size}(b)-n_{L,a} \;\leq\; R_a = 1.5\,e_a + 5$",
        ha="center", va="center", fontsize=8.1, fontweight="bold", color="#065F46", zorder=5,
    )
    ax.text(
        x3 + w3 / 2, 0.312,
        "$e_a = n_{L,a}$ ($D_U$) or $N/C$ (Test)  |  $R_a = +\\infty$ for MNG$^-$",
        ha="center", va="center", fontsize=6.9, color="#047857", zorder=4,
    )

    # Synergy callout pill at bottom of card 3
    box(ax, x3 + 0.010, 0.155, w3 - 0.020, 0.108, fc="#FEF3C7", ec="#D97706", lw=1.0, rad=0.008, z=3)
    ax.text(
        x3 + w3 / 2, 0.209,
        "Key Synergy (Shapley-verified):\n"
        "5C alone hurts (−10 to −13 pp on Test); T rescues M (+14..+16 pp),\n"
        "while K drives the top gain on imbalanced $D_U$ (+5 to +8 pp).",
        ha="center", va="center", fontsize=6.5, fontweight="bold", color="#78350F", linespacing=1.42, zorder=4,
    )

    # =========================================================================
    # CARD 4: TREE CUT & ASSIGNMENT (OUTPUT)
    # =========================================================================
    x4, w4 = 0.833, 0.155
    box(ax, x4, Y0, w4, H, fc="#FAF5FF", ec=C_OUT, lw=1.5, rad=0.014)
    stage_header(ax, x4, Y_TOP, w4, "Cut & Assign", "4", C_OUT)

    # Mini merge tree with horizontal cut line
    box(ax, x4 + 0.010, 0.505, w4 - 0.020, 0.295, fc="white", ec="#DDD6FE", lw=1.0, rad=0.010, z=3)
    ax.text(x4 + w4 / 2, 0.776, "Tree Cut at $C{-}K$ Free Groups", ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_OUT, zorder=4)

    # Draw simple dendrogram branches
    bx = [x4 + 0.026, x4 + 0.052, x4 + 0.078, x4 + 0.104, x4 + 0.130]
    y_bot = 0.545
    # Known group (merged m1,m2,m3 into A0)
    ax.plot([bx[0], bx[0], bx[1], bx[1]], [y_bot, 0.625, 0.625, y_bot], color=C_K, lw=1.6, zorder=4)
    ax.plot([(bx[0] + bx[1]) / 2, (bx[0] + bx[1]) / 2], [0.625, 0.710], color=C_K, lw=1.8, zorder=4)
    # Novel head group (merged m4,m5)
    ax.plot([bx[2], bx[2], bx[3], bx[3]], [y_bot, 0.615, 0.615, y_bot], color=C_M, lw=1.6, zorder=4)
    ax.plot([(bx[2] + bx[3]) / 2, (bx[2] + bx[3]) / 2], [0.615, 0.710], color=C_M, lw=1.8, zorder=4)
    # Tail novel group (m6 preserved alone!)
    ax.plot([bx[4], bx[4]], [y_bot, 0.710], color="#DC2626", lw=1.8, zorder=4)
    # Top merge above cut (grayed out)
    ax.plot([(bx[2] + bx[3]) / 2, (bx[2] + bx[3]) / 2, bx[4], bx[4]], [0.710, 0.742, 0.742, 0.710], color="#CBD5E1", lw=1.2, ls="--", zorder=3)

    # Horizontal cut line
    ax.plot([x4 + 0.015, x4 + w4 - 0.015], [0.665, 0.665], color=C_OUT, lw=1.6, ls="--", zorder=5)
    ax.text(x4 + 0.018, 0.674, "cut", ha="left", va="bottom", fontsize=7.2, fontweight="bold", color=C_OUT, zorder=6)

    # Labels below leaves
    ax.text((bx[0] + bx[1]) / 2, 0.522, "Known", ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_K, zorder=5)
    ax.text((bx[2] + bx[3]) / 2, 0.522, "Novel\n(Head)", ha="center", va="center", fontsize=6.4, fontweight="bold", color=C_M, zorder=5)
    ax.text(bx[4], 0.522, "Tail", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#B91C1C", zorder=5)

    # Cut formula & cosine assignment
    ax.text(
        x4 + w4 / 2, 0.428,
        "Last step with $\\geq C{-}K$\n"
        "free groups ($\\mathrm{size} \\geq m_{\\min}$),\n"
        "$m_{\\min} = \\max(3, \\mathrm{round}(k/4))$.",
        ha="center", va="center", fontsize=7.2, color="#1E293B", linespacing=1.35, zorder=4,
    )
    box(ax, x4 + 0.010, 0.305, w4 - 0.020, 0.068, fc="#F3E8FF", ec=C_OUT, lw=1.0, rad=0.008, z=3)
    ax.text(x4 + w4 / 2, 0.339, r"$\hat{y}_i = \arg\max_g \langle x_i,\; P_g \rangle$", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#4C1D95", zorder=4)

    # Two deployment modes
    box(ax, x4 + 0.010, 0.225, w4 - 0.020, 0.062, fc="white", ec="#A78BFA", lw=0.9, rad=0.008, z=3)
    ax.text(x4 + w4 / 2, 0.256, "Transductive: MNG / MNG$^-$\n(cluster $D_U$ or Test directly)", ha="center", va="center", fontsize=6.8, color="#3B0764", linespacing=1.25, zorder=4)

    box(ax, x4 + 0.010, 0.155, w4 - 0.020, 0.058, fc="white", ec="#A78BFA", lw=0.9, rad=0.008, z=3)
    ax.text(x4 + w4 / 2, 0.184, "Inductive: MNG-ind\n(freeze $P$ from $D_U \\to$ Test)", ha="center", va="center", fontsize=6.8, color="#3B0764", linespacing=1.25, zorder=4)

    # =========================================================================
    # INTER-STAGE ARROWS
    # =========================================================================
    y_mid = 0.56
    arrow(ax, x0 + w0 + 0.003, y_mid, x1 - 0.003, y_mid, color="#334155", lw=2.2, ms=14)
    arrow(ax, x1 + w1 + 0.003, y_mid, x2 - 0.003, y_mid, color=C_M, lw=2.2, ms=14)
    arrow(ax, x2 + w2 + 0.003, y_mid, x3 - 0.003, y_mid, color=C_G, lw=2.2, ms=14)
    arrow(ax, x3 + w3 + 0.003, y_mid, x4 - 0.003, y_mid, color=C_T, lw=2.2, ms=14)

    # =========================================================================
    # BOTTOM LEGEND STRIP (matches Shapley & Ablation figures)
    # =========================================================================
    box(ax, 0.012, 0.025, 0.976, 0.082, fc="#F8FAFC", ec="#CBD5E1", lw=1.0, rad=0.010, z=2)
    legend_items = [
        (0.030, C_M, "Module M — Multi-Prototype (5C)", "Splits large head classes & preserves rare tail clusters"),
        (0.365, C_T, "Module T — Tail-Aware Ratio", r"Size-free affinity $W_{ab} / \min(\mathrm{vol}(a), \mathrm{vol}(b))$"),
        (0.668, C_K, "Module K — Pseudo Known/Novel", r"Locked $D_L$ anchors + room bound $R_a$ (optional MNG$^-$)"),
    ]
    for lx, lcol, ltitle, lsub in legend_items:
        ax.add_patch(Rectangle((lx, 0.047), 0.014, 0.038, facecolor=lcol, edgecolor="none", zorder=4))
        ax.text(lx + 0.020, 0.074, ltitle, ha="left", va="center", fontsize=8.0, fontweight="bold", color="#0F172A", zorder=4)
        ax.text(lx + 0.020, 0.046, lsub, ha="left", va="center", fontsize=7.0, color="#475569", zorder=4)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig0_mng_architecture.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[DONE] Wrote fig0_mng_architecture.png and .pdf to {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack")
    a = ap.parse_args()
    draw_architecture(Path(a.out).resolve())


if __name__ == "__main__":
    main()
