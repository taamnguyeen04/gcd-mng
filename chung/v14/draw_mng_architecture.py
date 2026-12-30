"""Generate publication-ready, print-legible vector architecture diagram for MNG (v2 — post-review).

Fixes all review items on Figure 2:
  - Removes 'Size-Free' -> 'Volume-Normalized Mutual-Neighbour Grouping (MNG)'
  - Explicitly states vol(a) = sum_b W_{ab} INCLUDES internal links W_{aa} and accumulates on merge
  - Shows data-estimated anchor room R_a = 1.5 * r_hat * n_{L,a} + 5 (no 50/50 assumption needed!)
  - Larger, cleaner typography (readable when printed across 2 columns in IJCAI-27)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Rectangle
import numpy as np


def box(ax, x, y, w, h, fc="#ffffff", ec="#cbd5e1", lw=1.5, rad=0.015, z=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=2.0, z=5, ms=14):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>",
        mutation_scale=ms,
        color=color,
        linewidth=lw,
        zorder=z,
    )
    ax.add_patch(a)
    return a


def stage_header(ax, x, y, w, title, badge, color):
    hh = 0.062
    box(ax, x + 0.006, y - hh - 0.006, w - 0.012, hh, fc=color, ec="none", lw=0, rad=0.010, z=3)
    ax.text(x + 0.015, y - hh / 2 - 0.006, badge, color="white", fontsize=9.8, fontweight="bold", va="center", ha="left", zorder=4)
    ax.text(x + w - 0.014, y - hh / 2 - 0.006, title, color="white", fontsize=9.8, fontweight="bold", va="center", ha="right", zorder=4)


def draw_architecture(out_dir: Path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    W_IN, H_IN = 14.8, 5.8
    ASPECT = W_IN / H_IN
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=300)
    ax = fig.add_axes([0.005, 0.01, 0.99, 0.98])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def node_circle(cx, cy, r_y, fc, ec, lw=1.4, z=4):
        e = Ellipse((cx, cy), width=2.0 * r_y / ASPECT, height=2.0 * r_y, facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z)
        ax.add_patch(e)
        return e

    C_IN = "#334155"
    C_M = "#0072B2"
    C_G = "#475569"
    C_T = "#D97706"
    C_T_FILL = "#FFFBEB"
    C_K = "#009E73"
    C_K_FILL = "#ECFDF5"
    C_OUT = "#5B21B6"

    ax.text(
        0.5, 0.962,
        "Volume-Normalized Mutual-Neighbour Grouping (MNG) Pipeline",
        ha="center", va="center", fontsize=14.2, fontweight="bold", color="#0F172A",
    )
    ax.text(
        0.5, 0.918,
        "Post-hoc grouping on frozen embeddings from any host (BaCon, SimGCD, SelEx, or Frozen DINOv2) — no training changes",
        ha="center", va="center", fontsize=9.8, color="#475569",
    )

    Y0, H = 0.135, 0.745
    Y_TOP = Y0 + H

    # CARD 0: INPUT
    x0, w0 = 0.010, 0.148
    box(ax, x0, Y0, w0, H, fc="#F8FAFC", ec="#94A3B8", lw=1.5, rad=0.014)
    stage_header(ax, x0, Y_TOP, w0, "Input", "0", C_IN)

    box(ax, x0 + 0.010, 0.718, w0 - 0.020, 0.078, fc="#E2E8F0", ec="#64748B", lw=1.0, rad=0.010, z=3)
    ax.text(x0 + w0 / 2, 0.770, "Any GCD Host", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(x0 + w0 / 2, 0.738, "BaCon / SimGCD /\nSelEx / Frozen ViT", ha="center", va="center", fontsize=7.9, color="#334155", linespacing=1.15, zorder=4)
    arrow(ax, x0 + w0 / 2, 0.712, x0 + w0 / 2, 0.668, color="#475569", lw=1.5, ms=10)

    box(ax, x0 + 0.010, 0.390, w0 - 0.020, 0.270, fc="white", ec="#CBD5E1", lw=1.0, rad=0.010, z=3)
    rng = np.random.default_rng(7)
    hx = x0 + 0.056 + rng.normal(0, 0.014, 24)
    hy = 0.568 + rng.normal(0, 0.026, 24)
    ax.scatter(hx[:10], hy[:10], s=26, marker="D", color=C_K, edgecolors="white", linewidths=0.4, zorder=4)
    ax.scatter(hx[10:], hy[10:], s=22, marker="o", color="#64748B", alpha=0.8, zorder=4)
    ax.text(x0 + 0.058, 0.635, "Head Known", ha="center", va="center", fontsize=7.9, fontweight="bold", color=C_K, zorder=5)
    nx = x0 + 0.114 + rng.normal(0, 0.011, 16)
    ny = 0.502 + rng.normal(0, 0.022, 16)
    ax.scatter(nx, ny, s=22, marker="o", color="#64748B", alpha=0.8, zorder=4)
    ax.text(x0 + 0.114, 0.560, "Head\nNovel", ha="center", va="center", fontsize=7.6, color="#334155", zorder=5)
    tx = x0 + 0.052 + rng.normal(0, 0.005, 5)
    ty = 0.440 + rng.normal(0, 0.009, 5)
    ax.scatter(tx, ty, s=24, marker="o", color="#DC2626", alpha=0.88, zorder=4)
    ax.text(x0 + 0.056, 0.408, "Rare Tail", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#B91C1C", zorder=5)

    ax.text(x0 + w0 / 2, 0.340, r"$\ell_2$-normed features:", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(x0 + w0 / 2, 0.278, r"$\bullet\;(X_L,Y_L)$: $K$ Known" + "\n" + r"$\bullet\;X_U$: $N$ unlabelled" + "\n" + r"$\bullet\;$Classes $C$", ha="center", va="center", fontsize=8.2, color="#334155", linespacing=1.42, zorder=4)
    box(ax, x0 + 0.010, 0.155, w0 - 0.020, 0.056, fc="#FEF2F2", ec="#FCA5A5", lw=1.0, rad=0.008, z=3)
    ax.text(x0 + w0 / 2, 0.183, "Never reads $Y_U, Y_{\\mathrm{test}}$", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#991B1B", zorder=4)

    # CARD 1: MULTI-PROTOTYPE (M)
    x1, w1 = 0.176, 0.174
    box(ax, x1, Y0, w1, H, fc="#F0F9FF", ec=C_M, lw=1.6, rad=0.014)
    stage_header(ax, x1, Y_TOP, w1, "Multi-Proto (M)", "1", C_M)

    box(ax, x1 + 0.010, 0.440, w1 - 0.020, 0.355, fc="white", ec="#BAE6FD", lw=1.0, rad=0.010, z=3)
    ax.text(x1 + w1 / 2, 0.770, "$5C$ micros + $K$ anchors", ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_M, zorder=4)

    for cx, cy, r, lbl in [(x1 + 0.048, 0.690, 0.036, "m1"), (x1 + 0.086, 0.706, 0.036, "m2"), (x1 + 0.072, 0.625, 0.035, "m3")]:
        node_circle(cx, cy, r, "#DBEAFE", C_M, lw=1.3, z=4)
        ax.text(cx, cy, lbl, ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_M, zorder=5)
    ax.scatter([x1 + 0.036], [0.610], s=165, marker="D", color=C_K, edgecolors="#065F46", linewidths=1.2, zorder=5)
    ax.text(x1 + 0.036, 0.610, "$A_0$", ha="center", va="center", fontsize=7.2, fontweight="bold", color="white", zorder=6)
    for cx, cy, r, lbl in [(x1 + 0.130, 0.678, 0.035, "m4"), (x1 + 0.144, 0.605, 0.034, "m5")]:
        node_circle(cx, cy, r, "#DBEAFE", C_M, lw=1.3, z=4)
        ax.text(cx, cy, lbl, ha="center", va="center", fontsize=7.8, fontweight="bold", color=C_M, zorder=5)

    node_circle(x1 + 0.046, 0.490, 0.031, "#FEE2E2", "#DC2626", lw=1.5, z=4)
    ax.text(x1 + 0.046, 0.490, "m6", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#991B1B", zorder=5)
    ax.text(x1 + 0.114, 0.490, "Tail keeps pure\nmicro-prototype", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#B91C1C", zorder=4)

    ax.text(
        x1 + w1 / 2, 0.335,
        "• Greedy $k$-means on $X_U$\n  with $\\min(N, 5C)$ centres.\n"
        "• $D_L$ forms $K$ anchors.\n"
        "• Nodes: $M = K + 5C$.",
        ha="center", va="center", fontsize=8.3, color="#1E293B", linespacing=1.42, zorder=4,
    )
    box(ax, x1 + 0.010, 0.155, w1 - 0.020, 0.072, fc="#E0F2FE", ec=C_M, lw=1.0, rad=0.008, z=3)
    ax.text(x1 + w1 / 2, 0.191, "Avoids $k$-means uniform\neffect swallowing tails", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#075985", zorder=4)

    # CARD 2: MUTUAL-kNN GRAPH + INTERNAL VOLUME
    x2, w2 = 0.368, 0.184
    box(ax, x2, Y0, w2, H, fc="#F8FAFC", ec=C_G, lw=1.5, rad=0.014)
    stage_header(ax, x2, Y_TOP, w2, "Mutual-kNN Graph", "2", C_G)

    box(ax, x2 + 0.010, 0.490, w2 - 0.020, 0.305, fc="white", ec="#CBD5E1", lw=1.0, rad=0.010, z=3)
    ax.text(x2 + w2 / 2, 0.770, "Mutual links on $[X_L; X_U]$", ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_G, zorder=4)

    pts = {
        "A0": (x2 + 0.042, 0.665), "m1": (x2 + 0.080, 0.712), "m2": (x2 + 0.118, 0.668),
        "m3": (x2 + 0.080, 0.618), "m4": (x2 + 0.150, 0.580), "m5": (x2 + 0.136, 0.520), "m6": (x2 + 0.046, 0.530),
    }
    for u, v, lw, col in [("A0", "m1", 2.5, C_K), ("A0", "m3", 2.2, C_K), ("m1", "m2", 2.6, C_M), ("m2", "m3", 2.0, C_M), ("m1", "m3", 1.8, C_M), ("m4", "m5", 2.4, C_M)]:
        ax.plot([pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]], color=col, linewidth=lw, alpha=0.85, zorder=3)
    ax.plot([pts["m2"][0], pts["m4"][0]], [pts["m2"][1], pts["m4"][1]], color="#94A3B8", linewidth=1.1, linestyle=":", zorder=3)
    for name, (px, py) in pts.items():
        if name == "A0":
            ax.scatter([px], [py], s=155, marker="D", color=C_K, edgecolors="#065F46", linewidths=1.1, zorder=5)
            ax.text(px, py, "$A_0$", ha="center", va="center", fontsize=7.0, fontweight="bold", color="white", zorder=6)
        elif name == "m6":
            node_circle(px, py, 0.029, "#FEE2E2", "#DC2626", lw=1.4, z=5)
            ax.text(px, py, name, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#991B1B", zorder=6)
        else:
            node_circle(px, py, 0.030, "#DBEAFE", C_M, lw=1.3, z=5)
            ax.text(px, py, name, ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_M, zorder=6)

    box(ax, x2 + 0.010, 0.252, w2 - 0.020, 0.222, fc="#F1F5F9", ec="#94A3B8", lw=1.0, rad=0.008, z=3)
    ax.text(x2 + w2 / 2, 0.445, r"$k = \max(4,\, \mathrm{round}(2.5\sqrt{N/C}))$", ha="center", va="center", fontsize=8.0, color="#0F172A", zorder=4)
    ax.text(x2 + w2 / 2, 0.398, r"$M_{\mathrm{mut}} = A \odot A^\top$  (Jaccard $w_{ij}$)", ha="center", va="center", fontsize=8.0, color="#0F172A", zorder=4)
    ax.text(x2 + w2 / 2, 0.340, r"$W_{ab} = \sum_{i\in a,\, j\in b} w_{ij}$", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(x2 + w2 / 2, 0.282, r"$\mathrm{vol}(a) = \sum_{b} W_{ab}$  (incl. $W_{aa}$!)", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#B45309", zorder=4)

    box(ax, x2 + 0.010, 0.155, w2 - 0.020, 0.082, fc="#ECFDF5", ec=C_K, lw=0.9, rad=0.008, z=3)
    ax.text(x2 + w2 / 2, 0.196, "Data-estimated ratio $\\hat{r}$ from\n$D_L$ mutual links (no 50/50!)", ha="center", va="center", fontsize=7.9, fontweight="bold", color="#065F46", zorder=4)

    # CARD 3: VOLUME-NORMALIZED MERGE (T) + K/N GATE (K)
    x3, w3 = 0.570, 0.246
    box(ax, x3, Y0, w3, H, fc="#FFFDF7", ec=C_T, lw=1.8, rad=0.014)
    stage_header(ax, x3, Y_TOP, w3, "Vol-Norm (T) + K/N (K)", "3", C_T)

    # 3A: Volume-Normalized Affinity
    box(ax, x3 + 0.010, 0.558, w3 - 0.020, 0.238, fc=C_T_FILL, ec=C_T, lw=1.2, rad=0.010, z=3)
    ax.text(x3 + w3 / 2, 0.772, "Volume-Normalized Affinity (T)", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#92400E", zorder=4)
    box(ax, x3 + 0.022, 0.660, w3 - 0.044, 0.088, fc="white", ec="#F59E0B", lw=1.2, rad=0.008, z=4)
    ax.text(x3 + w3 / 2, 0.704, r"$s(a, b) = \frac{W_{ab}}{\min(\mathrm{vol}(a),\; \mathrm{vol}(b))}$", ha="center", va="center", fontsize=11.4, fontweight="bold", color="#78350F", zorder=5)
    ax.text(
        x3 + w3 / 2, 0.606,
        "• Accumulate $\\mathrm{vol}(a) \\leftarrow \\mathrm{vol}(a) + \\mathrm{vol}(b)$.\n"
        "• Internal links $W_{aa}$ keep tight tails intact.",
        ha="center", va="center", fontsize=8.0, color="#451A03", linespacing=1.35, zorder=4,
    )

    # 3B: Pseudo K/N Gate
    box(ax, x3 + 0.010, 0.268, w3 - 0.020, 0.270, fc=C_K_FILL, ec=C_K, lw=1.3, rad=0.010, z=3)
    ax.text(x3 + w3 / 2, 0.514, "Anchored K/N Gate (K)", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#065F46", zorder=4)
    ax.text(
        x3 + 0.018, 0.448,
        "1. Anchor Lock: $A_i$ ↮ $A_j$ (shared w/ Cap-Ward)\n"
        "2. Anchor Room: $a{<}K$ accepts $b$ only if:",
        ha="left", va="center", fontsize=7.9, color="#064E3B", linespacing=1.42, zorder=4,
    )
    box(ax, x3 + 0.020, 0.340, w3 - 0.040, 0.068, fc="white", ec=C_K, lw=1.1, rad=0.008, z=4)
    ax.text(x3 + w3 / 2, 0.374, r"$\mathrm{size}(a)+\mathrm{size}(b)-n_{L,a} \leq R_a = 1.5\,e_a + 5$", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#065F46", zorder=5)
    ax.text(
        x3 + w3 / 2, 0.300,
        "MNG-est: $e_a = \\hat{r}\\,n_{L,a}$  |  MNG$^-$: $R_a = +\\infty$",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#047857", zorder=4,
    )

    box(ax, x3 + 0.010, 0.155, w3 - 0.020, 0.095, fc="#FEF3C7", ec="#D97706", lw=1.0, rad=0.008, z=3)
    ax.text(
        x3 + w3 / 2, 0.202,
        "Omitting internal links $W_{aa}$ from $\\mathrm{vol}(a)$\n"
        "causes MNG to drop sharply (see Ablation).",
        ha="center", va="center", fontsize=7.9, fontweight="bold", color="#78350F", linespacing=1.35, zorder=4,
    )

    # CARD 4: CUT & ASSIGN
    x4, w4 = 0.834, 0.156
    box(ax, x4, Y0, w4, H, fc="#FAF5FF", ec=C_OUT, lw=1.5, rad=0.014)
    stage_header(ax, x4, Y_TOP, w4, "Cut & Assign", "4", C_OUT)

    box(ax, x4 + 0.010, 0.505, w4 - 0.020, 0.290, fc="white", ec="#DDD6FE", lw=1.0, rad=0.010, z=3)
    ax.text(x4 + w4 / 2, 0.770, "Cut at $C{-}K$ Free", ha="center", va="center", fontsize=8.4, fontweight="bold", color=C_OUT, zorder=4)
    bx = [x4 + 0.026, x4 + 0.052, x4 + 0.078, x4 + 0.104, x4 + 0.130]
    y_bot = 0.550
    ax.plot([bx[0], bx[0], bx[1], bx[1]], [y_bot, 0.625, 0.625, y_bot], color=C_K, lw=1.8, zorder=4)
    ax.plot([(bx[0] + bx[1]) / 2, (bx[0] + bx[1]) / 2], [0.625, 0.708], color=C_K, lw=2.0, zorder=4)
    ax.plot([bx[2], bx[2], bx[3], bx[3]], [y_bot, 0.615, 0.615, y_bot], color=C_M, lw=1.8, zorder=4)
    ax.plot([(bx[2] + bx[3]) / 2, (bx[2] + bx[3]) / 2], [0.615, 0.708], color=C_M, lw=2.0, zorder=4)
    ax.plot([bx[4], bx[4]], [y_bot, 0.708], color="#DC2626", lw=2.0, zorder=4)
    ax.plot([x4 + 0.015, x4 + w4 - 0.015], [0.665, 0.665], color=C_OUT, lw=1.7, ls="--", zorder=5)
    ax.text(x4 + 0.018, 0.674, "cut", ha="left", va="bottom", fontsize=8.0, fontweight="bold", color=C_OUT, zorder=6)
    ax.text((bx[0] + bx[1]) / 2, 0.524, "Known", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_K, zorder=5)
    ax.text((bx[2] + bx[3]) / 2, 0.524, "Novel", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C_M, zorder=5)
    ax.text(bx[4], 0.524, "Tail", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#B91C1C", zorder=5)

    ax.text(
        x4 + w4 / 2, 0.432,
        "Last step w/ $\\geq C{-}K$\nfree groups ($\\geq m_{\\min}$),\n$m_{\\min}=\\max(3,k/4)$.",
        ha="center", va="center", fontsize=8.0, color="#1E293B", linespacing=1.35, zorder=4,
    )
    box(ax, x4 + 0.010, 0.308, w4 - 0.020, 0.068, fc="#F3E8FF", ec=C_OUT, lw=1.0, rad=0.008, z=3)
    ax.text(x4 + w4 / 2, 0.342, r"$\hat{y}_i = \arg\max_g \langle x_i, P_g \rangle$", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#4C1D95", zorder=4)

    box(ax, x4 + 0.010, 0.228, w4 - 0.020, 0.062, fc="white", ec="#A78BFA", lw=1.0, rad=0.008, z=3)
    ax.text(x4 + w4 / 2, 0.259, "Inductive (Test):\nfreeze $P$ from $D_U$", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#3B0764", linespacing=1.22, zorder=4)

    box(ax, x4 + 0.010, 0.155, w4 - 0.020, 0.058, fc="white", ec="#A78BFA", lw=1.0, rad=0.008, z=3)
    ax.text(x4 + w4 / 2, 0.184, "Transductive ($D_U$):\nMNG-est / MNG$^-$", ha="center", va="center", fontsize=7.7, color="#3B0764", linespacing=1.22, zorder=4)

    # Arrows
    y_mid = 0.56
    arrow(ax, x0 + w0 + 0.003, y_mid, x1 - 0.003, y_mid, color="#334155")
    arrow(ax, x1 + w1 + 0.003, y_mid, x2 - 0.003, y_mid, color=C_M)
    arrow(ax, x2 + w2 + 0.003, y_mid, x3 - 0.003, y_mid, color=C_G)
    arrow(ax, x3 + w3 + 0.003, y_mid, x4 - 0.003, y_mid, color=C_T)

    # Bottom Legend
    box(ax, 0.010, 0.024, 0.980, 0.082, fc="#F8FAFC", ec="#CBD5E1", lw=1.0, rad=0.010, z=2)
    legend_items = [
        (0.028, C_M, "Multi-Prototype (5C)", "Over-clusters $X_U$ to separate heads & tails"),
        (0.358, C_T, "Volume-Normalized Ratio", r"$W_{ab}/\min(\mathrm{vol}(a),\mathrm{vol}(b))$ incl. $W_{aa}$"),
        (0.676, C_K, "Anchored K/N Gate", r"Locked anchors + data-estimated room $R_a$"),
    ]
    for lx, lcol, ltitle, lsub in legend_items:
        ax.add_patch(Rectangle((lx, 0.046), 0.014, 0.038, facecolor=lcol, edgecolor="none", zorder=4))
        ax.text(lx + 0.020, 0.075, ltitle, ha="left", va="center", fontsize=8.8, fontweight="bold", color="#0F172A", zorder=4)
        ax.text(lx + 0.020, 0.046, lsub, ha="left", va="center", fontsize=7.9, color="#475569", zorder=4)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig0_mng_architecture.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[DONE] Wrote revised fig0_mng_architecture to {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v2")
    a = ap.parse_args()
    draw_architecture(Path(a.out).resolve())


if __name__ == "__main__":
    main()
