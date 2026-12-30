"""Generate publication-ready, print-legible vector architecture diagram for Two-Pass MNG (v3).

Fixes all review items on Figure 2:
  - Removes redundant in-figure title/subtitle (already in LaTeX caption) -> +14% vertical space!
  - Substantially larger fonts (10-12.5pt) readable when printed across 2 columns in IJCAI-27
  - Accurately shows unified Two-Pass MNG (Pass 1 MNG- -> median anchor ratio r_hat -> Pass 2 gated merge)
  - Explicitly highlights vol(a) = sum_b W_{ab} (incl. W_{aa})
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Rectangle
import numpy as np


def box(ax, x, y, w, h, fc="#ffffff", ec="#cbd5e1", lw=1.6, rad=0.015, z=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.004,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=2.2, z=5, ms=15):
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
    hh = 0.082
    box(ax, x + 0.006, y - hh - 0.006, w - 0.012, hh, fc=color, ec="none", lw=0, rad=0.010, z=3)
    ax.text(x + 0.014, y - hh / 2 - 0.006, badge, color="white", fontsize=11.5, fontweight="bold", va="center", ha="left", zorder=4)
    ax.text(x + w - 0.012, y - hh / 2 - 0.006, title, color="white", fontsize=11.2, fontweight="bold", va="center", ha="right", zorder=4)


def draw_architecture(out_dir: Path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    W_IN, H_IN = 14.8, 5.2
    ASPECT = W_IN / H_IN
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=300)
    ax = fig.add_axes([0.004, 0.01, 0.992, 0.98])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def node_circle(cx, cy, r_y, fc, ec, lw=1.5, z=4):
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

    Y0, H = 0.035, 0.930
    Y_TOP = Y0 + H

    # CARD 0: INPUT
    x0, w0 = 0.008, 0.150
    box(ax, x0, Y0, w0, H, fc="#F8FAFC", ec="#94A3B8", lw=1.6, rad=0.014)
    stage_header(ax, x0, Y_TOP, w0, "Input", "0", C_IN)

    box(ax, x0 + 0.009, 0.745, w0 - 0.018, 0.115, fc="#E2E8F0", ec="#64748B", lw=1.1, rad=0.010, z=3)
    ax.text(x0 + w0 / 2, 0.822, "Any GCD Host", ha="center", va="center", fontsize=10.8, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(x0 + w0 / 2, 0.775, "BaCon / SimGCD /\nSelEx / RLCD / ViT", ha="center", va="center", fontsize=9.2, color="#334155", linespacing=1.15, zorder=4)
    arrow(ax, x0 + w0 / 2, 0.738, x0 + w0 / 2, 0.688, color="#475569", lw=1.6, ms=11)

    box(ax, x0 + 0.009, 0.360, w0 - 0.018, 0.320, fc="white", ec="#CBD5E1", lw=1.1, rad=0.010, z=3)
    rng = np.random.default_rng(7)
    hx = x0 + 0.056 + rng.normal(0, 0.014, 24)
    hy = 0.568 + rng.normal(0, 0.032, 24)
    ax.scatter(hx[:10], hy[:10], s=32, marker="D", color=C_K, edgecolors="white", linewidths=0.4, zorder=4)
    ax.scatter(hx[10:], hy[10:], s=26, marker="o", color="#64748B", alpha=0.8, zorder=4)
    ax.text(x0 + 0.058, 0.648, "Head Known", ha="center", va="center", fontsize=9.5, fontweight="bold", color=C_K, zorder=5)
    nx = x0 + 0.116 + rng.normal(0, 0.010, 16)
    ny = 0.492 + rng.normal(0, 0.026, 16)
    ax.scatter(nx, ny, s=26, marker="o", color="#64748B", alpha=0.8, zorder=4)
    ax.text(x0 + 0.116, 0.562, "Head\nNovel", ha="center", va="center", fontsize=9.2, color="#334155", zorder=5)
    tx = x0 + 0.050 + rng.normal(0, 0.005, 5)
    ty = 0.422 + rng.normal(0, 0.012, 5)
    ax.scatter(tx, ty, s=28, marker="o", color="#DC2626", alpha=0.9, zorder=4)
    ax.text(x0 + 0.056, 0.382, "Rare Tail", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#B91C1C", zorder=5)

    ax.text(x0 + w0 / 2, 0.315, r"$\ell_2$-normed features:", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(x0 + w0 / 2, 0.225, r"$\bullet\;(X_L,Y_L)$: $K$ Known" + "\n" + r"$\bullet\;X_U$: $N$ unlabelled" + "\n" + r"$\bullet\;$Total classes $C$", ha="center", va="center", fontsize=9.4, color="#334155", linespacing=1.42, zorder=4)
    box(ax, x0 + 0.009, 0.058, w0 - 0.018, 0.080, fc="#FEF2F2", ec="#FCA5A5", lw=1.1, rad=0.008, z=3)
    ax.text(x0 + w0 / 2, 0.098, "Never reads $Y_U, Y_{\\mathrm{test}}$", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#991B1B", zorder=4)

    # CARD 1: MULTI-PROTOTYPE (M)
    x1, w1 = 0.176, 0.176
    box(ax, x1, Y0, w1, H, fc="#F0F9FF", ec=C_M, lw=1.7, rad=0.014)
    stage_header(ax, x1, Y_TOP, w1, "Multi-Proto (M)", "1", C_M)

    box(ax, x1 + 0.009, 0.425, w1 - 0.018, 0.435, fc="white", ec="#BAE6FD", lw=1.1, rad=0.010, z=3)
    ax.text(x1 + w1 / 2, 0.830, "$5C$ micros + $K$ anchors", ha="center", va="center", fontsize=10.2, fontweight="bold", color=C_M, zorder=4)

    for cx, cy, r, lbl in [(x1 + 0.048, 0.725, 0.044, "m1"), (x1 + 0.088, 0.745, 0.044, "m2"), (x1 + 0.074, 0.642, 0.043, "m3")]:
        node_circle(cx, cy, r, "#DBEAFE", C_M, lw=1.4, z=4)
        ax.text(cx, cy, lbl, ha="center", va="center", fontsize=9.4, fontweight="bold", color=C_M, zorder=5)
    ax.scatter([x1 + 0.036], [0.625], s=210, marker="D", color=C_K, edgecolors="#065F46", linewidths=1.3, zorder=5)
    ax.text(x1 + 0.036, 0.625, "$A_0$", ha="center", va="center", fontsize=8.8, fontweight="bold", color="white", zorder=6)
    for cx, cy, r, lbl in [(x1 + 0.132, 0.715, 0.043, "m4"), (x1 + 0.146, 0.620, 0.042, "m5")]:
        node_circle(cx, cy, r, "#DBEAFE", C_M, lw=1.4, z=4)
        ax.text(cx, cy, lbl, ha="center", va="center", fontsize=9.4, fontweight="bold", color=C_M, zorder=5)

    node_circle(x1 + 0.044, 0.488, 0.038, "#FEE2E2", "#DC2626", lw=1.6, z=4)
    ax.text(x1 + 0.044, 0.488, "m6", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#991B1B", zorder=5)
    ax.text(x1 + 0.116, 0.488, "Tail keeps pure\nmicro-prototype", ha="center", va="center", fontsize=9.4, fontweight="bold", color="#B91C1C", zorder=4)

    ax.text(
        x1 + w1 / 2, 0.295,
        "• Greedy $k$-means on $X_U$\n  with $\\min(N, 5C)$ centres\n"
        "• $D_L$ forms $K$ anchors\n"
        "• Total nodes $M = K + 5C$",
        ha="center", va="center", fontsize=9.6, color="#1E293B", linespacing=1.42, zorder=4,
    )
    box(ax, x1 + 0.009, 0.058, w1 - 0.018, 0.112, fc="#E0F2FE", ec=C_M, lw=1.1, rad=0.008, z=3)
    ax.text(x1 + w1 / 2, 0.114, "Avoids $k$-means uniform\neffect swallowing tails", ha="center", va="center", fontsize=9.6, fontweight="bold", color="#075985", zorder=4)

    # CARD 2: MUTUAL-kNN GRAPH + INTERNAL VOLUME
    x2, w2 = 0.370, 0.184
    box(ax, x2, Y0, w2, H, fc="#F8FAFC", ec=C_G, lw=1.6, rad=0.014)
    stage_header(ax, x2, Y_TOP, w2, "Mutual-kNN Graph", "2", C_G)

    box(ax, x2 + 0.009, 0.478, w2 - 0.018, 0.382, fc="white", ec="#CBD5E1", lw=1.1, rad=0.010, z=3)
    ax.text(x2 + w2 / 2, 0.830, "Mutual links on $[X_L; X_U]$", ha="center", va="center", fontsize=10.0, fontweight="bold", color=C_G, zorder=4)

    pts = {
        "A0": (x2 + 0.042, 0.695), "m1": (x2 + 0.082, 0.755), "m2": (x2 + 0.120, 0.700),
        "m3": (x2 + 0.082, 0.635), "m4": (x2 + 0.150, 0.595), "m5": (x2 + 0.136, 0.520), "m6": (x2 + 0.046, 0.532),
    }
    for u, v, lw, col in [("A0", "m1", 2.8, C_K), ("A0", "m3", 2.4, C_K), ("m1", "m2", 2.8, C_M), ("m2", "m3", 2.2, C_M), ("m1", "m3", 2.0, C_M), ("m4", "m5", 2.6, C_M)]:
        ax.plot([pts[u][0], pts[v][0]], [pts[u][1], pts[v][1]], color=col, linewidth=lw, alpha=0.85, zorder=3)
    ax.plot([pts["m2"][0], pts["m4"][0]], [pts["m2"][1], pts["m4"][1]], color="#94A3B8", linewidth=1.3, linestyle=":", zorder=3)
    for name, (px, py) in pts.items():
        if name == "A0":
            ax.scatter([px], [py], s=200, marker="D", color=C_K, edgecolors="#065F46", linewidths=1.2, zorder=5)
            ax.text(px, py, "$A_0$", ha="center", va="center", fontsize=8.6, fontweight="bold", color="white", zorder=6)
        elif name == "m6":
            node_circle(px, py, 0.036, "#FEE2E2", "#DC2626", lw=1.5, z=5)
            ax.text(px, py, name, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#991B1B", zorder=6)
        else:
            node_circle(px, py, 0.037, "#DBEAFE", C_M, lw=1.4, z=5)
            ax.text(px, py, name, ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_M, zorder=6)

    box(ax, x2 + 0.009, 0.195, w2 - 0.018, 0.265, fc="#F1F5F9", ec="#94A3B8", lw=1.1, rad=0.008, z=3)
    ax.text(x2 + w2 / 2, 0.422, r"$k = \max(4,\, 2.5\sqrt{N/C})$", ha="center", va="center", fontsize=9.6, color="#0F172A", zorder=4)
    ax.text(x2 + w2 / 2, 0.362, r"$M_{\mathrm{mut}} = A \odot A^\top$ (Jaccard $w_{ij}$)", ha="center", va="center", fontsize=9.4, color="#0F172A", zorder=4)
    ax.text(x2 + w2 / 2, 0.298, r"$W_{ab} = \sum_{i\in a,\, j\in b} w_{ij}$", ha="center", va="center", fontsize=10.0, fontweight="bold", color="#0F172A", zorder=4)
    ax.text(x2 + w2 / 2, 0.232, r"$\mathrm{vol}(a) = \sum_b W_{ab}$ (incl. $W_{aa}$)", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#B45309", zorder=4)

    box(ax, x2 + 0.009, 0.058, w2 - 0.018, 0.118, fc="#ECFDF5", ec=C_K, lw=1.1, rad=0.008, z=3)
    ax.text(x2 + w2 / 2, 0.117, "Built ONCE and reused\nacross both merge passes", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#065F46", zorder=4)

    # CARD 3: VOLUME-NORMALIZED MERGE (T) + TWO-PASS K/N GATE (K)
    x3, w3 = 0.572, 0.246
    box(ax, x3, Y0, w3, H, fc="#FFFDF7", ec=C_T, lw=1.9, rad=0.014)
    stage_header(ax, x3, Y_TOP, w3, "Vol-Norm (T) + 2-Pass (K)", "3", C_T)

    # 3A: Volume-Normalized Affinity
    box(ax, x3 + 0.009, 0.562, w3 - 0.018, 0.298, fc=C_T_FILL, ec=C_T, lw=1.3, rad=0.010, z=3)
    ax.text(x3 + w3 / 2, 0.830, "Volume-Normalized Affinity (T)", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#92400E", zorder=4)
    box(ax, x3 + 0.018, 0.692, w3 - 0.036, 0.105, fc="white", ec="#F59E0B", lw=1.3, rad=0.008, z=4)
    ax.text(x3 + w3 / 2, 0.744, r"$s(a, b) = \frac{W_{ab}}{\min(\mathrm{vol}(a),\; \mathrm{vol}(b))}$", ha="center", va="center", fontsize=13.0, fontweight="bold", color="#78350F", zorder=5)
    ax.text(
        x3 + w3 / 2, 0.624,
        "• Accumulate $\\mathrm{vol}(a) \\leftarrow \\mathrm{vol}(a) + \\mathrm{vol}(b)$\n"
        "• Internal $W_{aa}$ protects tight tails",
        ha="center", va="center", fontsize=9.6, color="#451A03", linespacing=1.38, zorder=4,
    )

    # 3B: Two-Pass Anchored K/N Gate
    box(ax, x3 + 0.009, 0.195, w3 - 0.018, 0.348, fc=C_K_FILL, ec=C_K, lw=1.4, rad=0.010, z=3)
    ax.text(x3 + w3 / 2, 0.512, "Two-Pass Anchored K/N Gate (K)", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#065F46", zorder=4)
    ax.text(
        x3 + 0.016, 0.435,
        "Pass 1 ($R_a{=}+\\infty$): run MNG$^-$; count\n"
        "  assigned $n_{U,a}^{(1)}$ per anchor ($n_{L,a}\\geq 3$)",
        ha="left", va="center", fontsize=9.2, color="#064E3B", linespacing=1.36, zorder=4,
    )
    box(ax, x3 + 0.018, 0.312, w3 - 0.036, 0.082, fc="white", ec=C_K, lw=1.2, rad=0.008, z=4)
    ax.text(x3 + w3 / 2, 0.353, r"$\hat{r} = \mathrm{median}_a\,(n_{U,a}^{(1)} / n_{L,a})$", ha="center", va="center", fontsize=10.8, fontweight="bold", color="#065F46", zorder=5)
    ax.text(
        x3 + w3 / 2, 0.248,
        "Pass 2: lock $A_i$ ↮ $A_j$, enforce room\n"
        "$\\mathrm{size}(a)+\\mathrm{size}(b)-n_{L,a} \\leq 1.5\\hat{r}n_{L,a}+5$",
        ha="center", va="center", fontsize=9.3, fontweight="bold", color="#047857", linespacing=1.35, zorder=4,
    )

    box(ax, x3 + 0.009, 0.058, w3 - 0.018, 0.118, fc="#FEF3C7", ec="#D97706", lw=1.1, rad=0.008, z=3)
    ax.text(
        x3 + w3 / 2, 0.117,
        "No 50/50 split assumption!\nPass 2 adds < 0.1s (reuses graph $W$)",
        ha="center", va="center", fontsize=9.4, fontweight="bold", color="#78350F", linespacing=1.35, zorder=4,
    )

    # CARD 4: CUT & ASSIGN
    x4, w4 = 0.836, 0.156
    box(ax, x4, Y0, w4, H, fc="#FAF5FF", ec=C_OUT, lw=1.6, rad=0.014)
    stage_header(ax, x4, Y_TOP, w4, "Cut & Assign", "4", C_OUT)

    box(ax, x4 + 0.009, 0.495, w4 - 0.018, 0.365, fc="white", ec="#DDD6FE", lw=1.1, rad=0.010, z=3)
    ax.text(x4 + w4 / 2, 0.830, "Cut at $C{-}K$ Free", ha="center", va="center", fontsize=10.0, fontweight="bold", color=C_OUT, zorder=4)
    bx = [x4 + 0.025, x4 + 0.051, x4 + 0.077, x4 + 0.103, x4 + 0.129]
    y_bot = 0.560
    ax.plot([bx[0], bx[0], bx[1], bx[1]], [y_bot, 0.655, 0.655, y_bot], color=C_K, lw=2.0, zorder=4)
    ax.plot([(bx[0] + bx[1]) / 2, (bx[0] + bx[1]) / 2], [0.655, 0.755], color=C_K, lw=2.2, zorder=4)
    ax.plot([bx[2], bx[2], bx[3], bx[3]], [y_bot, 0.642, 0.642, y_bot], color=C_M, lw=2.0, zorder=4)
    ax.plot([(bx[2] + bx[3]) / 2, (bx[2] + bx[3]) / 2], [0.642, 0.755], color=C_M, lw=2.2, zorder=4)
    ax.plot([bx[4], bx[4]], [y_bot, 0.755], color="#DC2626", lw=2.2, zorder=4)
    ax.plot([x4 + 0.014, x4 + w4 - 0.014], [0.702, 0.702], color=C_OUT, lw=1.9, ls="--", zorder=5)
    ax.text(x4 + 0.017, 0.712, "cut", ha="left", va="bottom", fontsize=9.6, fontweight="bold", color=C_OUT, zorder=6)
    ax.text((bx[0] + bx[1]) / 2, 0.525, "Known", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_K, zorder=5)
    ax.text((bx[2] + bx[3]) / 2, 0.525, "Novel", ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_M, zorder=5)
    ax.text(bx[4], 0.525, "Tail", ha="center", va="center", fontsize=8.8, fontweight="bold", color="#B91C1C", zorder=5)

    ax.text(
        x4 + w4 / 2, 0.402,
        "Last step w/ $\\geq C{-}K$\nfree groups ($\\geq m_{\\min}$),\n$m_{\\min}=\\max(3,k/4)$",
        ha="center", va="center", fontsize=9.4, color="#1E293B", linespacing=1.35, zorder=4,
    )
    box(ax, x4 + 0.009, 0.245, w4 - 0.018, 0.088, fc="#F3E8FF", ec=C_OUT, lw=1.1, rad=0.008, z=3)
    ax.text(x4 + w4 / 2, 0.289, r"$\hat{y}_i = \arg\max_g \langle x_i, P_g \rangle$", ha="center", va="center", fontsize=10.6, fontweight="bold", color="#4C1D95", zorder=4)

    box(ax, x4 + 0.009, 0.148, w4 - 0.018, 0.080, fc="white", ec="#A78BFA", lw=1.1, rad=0.008, z=3)
    ax.text(x4 + w4 / 2, 0.188, "Inductive Test:\nfreeze $P$ from $D_U$", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#3B0764", linespacing=1.22, zorder=4)

    box(ax, x4 + 0.009, 0.058, w4 - 0.018, 0.078, fc="white", ec="#A78BFA", lw=1.1, rad=0.008, z=3)
    ax.text(x4 + w4 / 2, 0.097, "Transductive $D_U$:\nunified 2-pass MNG", ha="center", va="center", fontsize=9.0, color="#3B0764", linespacing=1.22, zorder=4)

    # Arrows between stages
    y_mid = 0.54
    arrow(ax, x0 + w0 + 0.002, y_mid, x1 - 0.002, y_mid, color="#334155")
    arrow(ax, x1 + w1 + 0.002, y_mid, x2 - 0.002, y_mid, color=C_M)
    arrow(ax, x2 + w2 + 0.002, y_mid, x3 - 0.002, y_mid, color=C_G)
    arrow(ax, x3 + w3 + 0.002, y_mid, x4 - 0.002, y_mid, color=C_T)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig0_mng_architecture.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[DONE] Wrote print-legible v3 fig0_mng_architecture to {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v2")
    a = ap.parse_args()
    draw_architecture(Path(a.out).resolve())


if __name__ == "__main__":
    main()
