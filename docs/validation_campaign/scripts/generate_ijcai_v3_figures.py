"""Generate IJCAI-27 compliant 9pt vector PDF figures (ZERO PNGs, grayscale-safe, strokes >= 0.5pt).

Main paper figures (exact print width = 7.0 in = 506pt, 9pt font):
  1. fig1_method_architecture.pdf : Clean vector diagram of dispersion-adaptive Two-Pass MNG (MNG-2p-s)
  2. fig2_ir_and_ratio_stress.pdf : Two-panel figure:
       (a) Controlled imbalance sweep (IR 1..200, mean of 4 pools)
       (b) Split-ratio stress test (log mean true_r 0.33..17.6, mean of 4 full settings)

Supplementary vector PDF figures (exact print width = 7.0 in, 9pt font):
  3. figS1_per_pool_ir_and_ratio.pdf : Per-pool IR sweeps (4) + per-setting ratio sweeps (4) + CUB (7.4x, 10.2x)
  4. figS2_volume_mechanism.pdf      : Internal-volume (W_aa) candidate edge scores & ablation (vector PDF)
  5. figS3_training_trajectories.pdf : Fine-tuning trajectory observations (vector PDF, no internal labels)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

P3 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v3")
CAMP_DATA = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\mng_validation_campaign\data")
OUT_FIG = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ijcai27_mng_paper\figures")
OUT_FIG.mkdir(parents=True, exist_ok=True)

# Strict IJCAI-27 9pt styling at exact print dimensions (no post-scaling!)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.titlesize": 9.0,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 9.0,
    "axes.linewidth": 0.75,
    "lines.linewidth": 1.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Grayscale-safe palette + distinct linestyles + distinct markers
STYLES = {
    "MNG-2p-s":            dict(color="#111111", ls="-",                  marker="o", ms=5.0, lw=1.7, zorder=6, label="MNG-2p-s"),
    "MNG-":                dict(color="#1b6ca8", ls="--",                 marker="s", ms=4.6, lw=1.35, zorder=5, label=r"MNG$^-$"),
    "MNG-2p-orig":         dict(color="#c0392b", ls="-.",                 marker="^", ms=4.8, lw=1.35, zorder=4, label="MNG-2p (1.5x)"),
    "GANC-5C":             dict(color="#2e7d32", ls=":",                  marker="D", ms=4.4, lw=1.45, zorder=4, label="GANC-5C"),
    "AvgLink-5C-s":        dict(color="#7b2cbf", ls=(0, (5, 2, 1, 2)),    marker="v", ms=4.8, lw=1.35, zorder=3, label="AvgLink-5C-s"),
    "AvgLink-5C-s (fair)": dict(color="#7b2cbf", ls=(0, (5, 2, 1, 2)),    marker="v", ms=4.8, lw=1.35, zorder=3, label="AvgLink-5C-s"),
    "MNG (50/50)":         dict(color="#b36b00", ls=(0, (2, 1.5)),        marker="x", ms=5.2, lw=1.3, zorder=3, label="MNG (50/50)"),
}


def make_fig1_architecture():
    """Exact 7.0 in wide x 2.25 in tall vector diagram at 9pt (readable in B&W)."""
    fig, ax = plt.subplots(figsize=(7.0, 2.25))
    ax.set_xlim(0, 7.0)
    ax.set_ylim(0, 2.25)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#f7f7f7", ec="#222222", lw=0.95, ls="-"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.06",
                           facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.11, title, ha="center", va="top",
                fontsize=9.0, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + (h - 0.24) / 2, body, ha="center", va="center",
                fontsize=9.0, color="#111111", linespacing=1.25)

    def arrow(x1, y1, x2, y2, ls="-"):
        arr = FancyArrowPatch((x1, y1), (x2, y2),
                              arrowstyle="-|>,head_length=5,head_width=3",
                              linewidth=0.95, linestyle=ls, color="#222222")
        ax.add_patch(arr)

    # Top row: Stage 1 -> Stage 2 -> Stage 3 -> Stage 4
    box(0.05, 1.24, 1.32, 0.94, "1. Init Nodes", "$K$ anchors ($D_L$)\n$+5C$ micros ($X_U$)", fc="#f2f2f2")
    box(1.57, 1.24, 1.62, 0.94, "2. Mutual $k$-NN", "Jaccard graph $W$\n$\\mathrm{vol}(a){=}\\sum_b W_{ab}$\n(retains $W_{aa}$)", fc="#eaf2f8")
    box(3.39, 1.24, 1.68, 0.94, "3. Pass 1 / Pass 2", "Heap merge on $W$\n$W_{ab}/\\min(\\mathrm{vol}_a,\\mathrm{vol}_b)$", fc="#e8f5e9", lw=1.15)
    box(5.27, 1.24, 1.68, 0.94, "4. Cut & Assign", "Cut at $C{-}K$ free\nInductive / trans.\ncosine argmax", fc="#f2f2f2")

    arrow(1.40, 1.71, 1.54, 1.71)
    arrow(3.22, 1.71, 3.36, 1.71)
    arrow(5.10, 1.71, 5.24, 1.71)

    # Bottom row: Plug-in badge (left) + Room Gate (wide center) + Anchor Lock (right)
    box(0.05, 0.06, 1.22, 0.88, "Plug-in Gate", "Works with\n6 merge rules\n(Table 2)", fc="#fafafa", ls=":")
    box(1.45, 0.06, 4.10, 0.88,
        "Dispersion-Adaptive Anchor Room Gate (from Pass 1 $\\hat{y}^{(1)}$)",
        "$r_a{=}\\max(n^{(1)}_{U,a},0.5)/n_{L,a},\\;\\hat{r}{=}\\max(0.1,\\mathrm{med}\\,r_a),\\;s{=}1.4826\\,\\mathrm{MAD}(\\log r_a)$\n"
        "$R_a{=}\\hat{r}\\,n_{L,a}\\max(1.5,e^{2s}){+}5$   (if $|A_{\\mathrm{val}}|{<}5$: return Pass 1 $\\mathrm{MNG}^-$)",
        fc="#fff8e1", ec="#222222", lw=0.95, ls="--")
    box(5.73, 0.06, 1.22, 0.88, "Anchor Lock", "Never merge\ntwo anchors\n($a{<}K, b{<}K$)", fc="#fafafa", ls=":")

    # Feedback arrows between Stage 3 and Room Gate
    arrow(4.60, 1.21, 4.60, 0.97, ls="--")
    arrow(3.88, 0.97, 3.88, 1.21, ls="-")
    ax.text(4.67, 1.09, "Pass 1", ha="left", va="center", fontsize=9.0)
    ax.text(3.81, 1.09, "$R_a$", ha="right", va="center", fontsize=9.0)

    arrow(1.30, 0.50, 1.42, 0.50, ls=":")
    arrow(5.70, 0.50, 5.58, 0.50, ls=":")

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    out = OUT_FIG / "fig1_method_architecture.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2_ir_and_ratio_stress():
    """Exact 7.0 in wide x 2.75 in tall two-panel figure at 9pt (readable in B&W)."""
    s3 = pd.read_csv(P3 / "suite3_e3_fair_ir_sweep.csv")
    s4 = pd.read_csv(P3 / "suite4_stress_033_to_18x.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))

    # --- Panel (a): IR 1..200 mean across 4 pools ---
    p3 = s3.groupby(["pool", "target_ir", "method"])["All"].mean().unstack("method")
    m3 = p3.groupby("target_ir").mean()
    irs = [1, 10, 50, 100, 200]
    x1 = np.arange(len(irs))
    for meth in ["MNG-2p-s", "MNG-", "MNG-2p-orig", "GANC-5C", "AvgLink-5C-s (fair)"]:
        y = [m3.loc[ir, meth] for ir in irs]
        ax1.plot(x1, y, **STYLES[meth])
    ax1.set_xticks(x1)
    ax1.set_xticklabels([str(ir) for ir in irs])
    ax1.set_xlabel("Unlabelled imbalance ratio (IR)")
    ax1.set_ylabel("Class-average All (%)")
    ax1.set_title("(a) Skewed $D_U$ / balanced $D_L$ (mean of 4 pools)")
    ax1.set_ylim(64.5, 83.5)
    ax1.grid(True, ls=":", lw=0.6, color="#bbbbbb")

    # --- Panel (b): True split ratio 0.33..17.6 (log x-axis), mean of 4 full settings ---
    s4_full = s4[s4["dataset"] != "cub"].copy()
    p4 = s4_full.groupby(["dataset", "host", "ratio", "method"])["All"].mean().unstack("method")
    m4 = p4.groupby("ratio").mean()
    tr4 = s4_full[s4_full["method"] == "MNG-2p-s"].groupby("ratio")["true_r"].mean()
    ratios = sorted(m4.index)
    xs = [float(tr4.loc[r]) for r in ratios]
    for meth in ["MNG-2p-s", "MNG-", "MNG-2p-orig", "GANC-5C", "AvgLink-5C-s", "MNG (50/50)"]:
        y = [m4.loc[r, meth] for r in ratios]
        ax2.plot(xs, y, **STYLES[meth])
    ax2.set_xscale("log")
    tick_x = [0.33, 1.0, 3.0, 9.0, xs[-1]]
    tick_lbl = ["0.33", "1.0", "3.0", "9.0", f"{xs[-1]+1e-6:.1f}"]
    ax2.set_xticks(tick_x)
    ax2.set_xticklabels(tick_lbl)
    ax2.minorticks_off()
    ax2.set_xlabel("Mean true ratio $r = |D_U^{\\mathrm{kn}}|/|D_L|$ (log scale)")
    ax2.set_ylabel("Class-average All (%)")
    ax2.set_title("(b) Split-ratio stress (mean of 4 settings)")
    ax2.set_ylim(53.0, 76.5)
    ax2.grid(True, ls=":", lw=0.6, color="#bbbbbb")

    # Single shared legend at top (exact 9pt!)
    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01),
               ncol=3, frameon=False, handlelength=2.2, columnspacing=1.2)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.77, bottom=0.18, wspace=0.26)
    out = OUT_FIG / "fig2_ir_and_ratio_stress.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {out}")


def make_figS1_per_pool_ir_and_ratio():
    """Supplementary vector PDF: 4 per-pool IR curves + 4 per-setting ratio curves + CUB (7.4x, 10.2x)."""
    s3 = pd.read_csv(P3 / "suite3_e3_fair_ir_sweep.csv")
    s4 = pd.read_csv(P3 / "suite4_stress_033_to_18x.csv")

    fig, axes = plt.subplots(3, 3, figsize=(7.0, 6.2))
    irs = [1, 10, 50, 100, 200]
    x1 = np.arange(len(irs))
    pools = [
        ("c100_bacon_ckpt", "C100 BaCon"),
        ("c100_frozen", "C100 Frozen"),
        ("in100_bacon_ckpt", "IN100 BaCon"),
        ("in100_frozen", "IN100 Frozen"),
    ]
    p3 = s3.groupby(["pool", "target_ir", "method"])["All"].mean().unstack("method")
    for idx, (pool, title) in enumerate(pools):
        ax = axes[idx // 2, idx % 2]
        for meth in ["MNG-2p-s", "MNG-", "MNG-2p-orig", "GANC-5C", "AvgLink-5C-s (fair)"]:
            st = dict(STYLES[meth]); st["ms"] = 3.8; st["lw"] = 1.15
            ax.plot(x1, [p3.loc[(pool, ir), meth] for ir in irs], **st)
        ax.set_xticks(x1)
        ax.set_xticklabels([str(ir) for ir in irs])
        ax.set_title(f"IR: {title}")
        ax.grid(True, ls=":", lw=0.5, color="#cccccc")
        if idx % 2 == 0:
            ax.set_ylabel("All (%)")

    # Right column top 2 + bottom row: 4 full ratio settings + CUB
    full_sets = [
        ("c100ir100", "BaCon", "Ratio: C100 BaCon", axes[0, 2]),
        ("c100ir100", "SimGCD", "Ratio: C100 SimGCD", axes[1, 2]),
        ("in100", "BaCon", "Ratio: IN100 BaCon", axes[2, 0]),
        ("in100", "SelEx", "Ratio: IN100 SelEx", axes[2, 1]),
    ]
    p4 = s4.groupby(["dataset", "host", "ratio", "method"])["All"].mean().unstack("method")
    tr4 = s4[s4["method"] == "MNG-2p-s"].groupby(["dataset", "host", "ratio"])["true_r"].mean()
    for ds, host, title, ax in full_sets:
        sub = p4.loc[(ds, host)]
        ratios = sorted(sub.index)
        xs = [float(tr4.loc[(ds, host, r)]) for r in ratios]
        for meth in ["MNG-2p-s", "MNG-", "MNG-2p-orig", "GANC-5C", "AvgLink-5C-s", "MNG (50/50)"]:
            st = dict(STYLES[meth]); st["ms"] = 3.6; st["lw"] = 1.1
            ax.plot(xs, [sub.loc[r, meth] for r in ratios], **st)
        ax.set_xscale("log")
        ax.set_xticks([0.33, 1.0, 3.0, 17.5])
        ax.set_xticklabels(["0.3", "1", "3", f"{xs[-1]:.1f}"])
        ax.minorticks_off()
        ax.set_title(title)
        ax.grid(True, ls=":", lw=0.5, color="#cccccc")
    axes[2, 0].set_ylabel("All (%)")

    # Bottom-right panel: CUB 7.4x and 10.2x
    axc = axes[2, 2]
    cub = p4.loc[("cub", "BaCon")]
    x_c = np.arange(2)
    meths_c = ["MNG-2p-s", "GANC-5C", "AvgLink-5C-s", "MNG (50/50)"]
    hatches = ["", "//", "..", "xx"]
    cols_c = ["#333333", "#2e7d32", "#7b2cbf", "#b36b00"]
    w = 0.19
    for i, m in enumerate(meths_c):
        vals = [cub.loc[9.0, m], cub.loc[18.0, m]]
        axc.bar(x_c + (i - 1.5) * w, vals, width=w, color=cols_c[i], hatch=hatches[i],
                edgecolor="#111111", linewidth=0.6, alpha=0.85)
    axc.set_xticks(x_c)
    axc.set_xticklabels(["7.4x\n(n=6)", "10.2x\n(n=0, fb)"])
    axc.set_ylim(55, 68)
    axc.set_title("CUB BaCon (true $r$)")
    axc.grid(axis="y", ls=":", lw=0.5, color="#cccccc")

    handles, labels = axes[2, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.00),
               ncol=3, frameon=False, handlelength=2.0, columnspacing=1.0)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.07, wspace=0.28, hspace=0.42)
    out = OUT_FIG / "figS1_per_pool_ir_and_ratio.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {out}")


def make_figS2_volume_mechanism():
    """Vector PDF version of internal-volume (W_aa) mechanism at 9pt (no internal E4 labels)."""
    edges = pd.read_csv(CAMP_DATA / "e4_candidate_edge_scores.csv")
    ab = pd.read_csv(CAMP_DATA / "e4_volume_ablation.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55))

    g_lbls = ["Head\n(same)", "Med\n(same)", "Tail\n(same)", "Cross\n(false)"]
    x = np.arange(4)
    w = 0.25
    specs = [
        ("raw_w", "#888888", "", "Raw $W_{ab}$"),
        ("sc_ext", "#c0392b", "//", "Ext-only (no $W_{aa}$)"),
        ("sc_full", "#1b6ca8", "", "Full ($+W_{aa}$)"),
    ]
    for i, (col, c, h, lbl) in enumerate(specs):
        ref = edges.loc[(edges["group"] == "head") & (edges["same_class"] == True), col].median()
        ref = ref if ref > 1e-12 else 1.0
        vals = [
            edges.loc[(edges["group"] == "head") & (edges["same_class"] == True), col].median() / ref,
            edges.loc[(edges["group"] == "med") & (edges["same_class"] == True), col].median() / ref,
            edges.loc[(edges["group"] == "tail") & (edges["same_class"] == True), col].median() / ref,
            edges.loc[edges["same_class"] == False, col].median() / ref,
        ]
        ax1.bar(x + (i - 1) * w, vals, width=w, color=c, hatch=h, edgecolor="#111111", lw=0.6, label=lbl, alpha=0.88)
    ax1.set_xticks(x)
    ax1.set_xticklabels(g_lbls)
    ax1.axhline(1.0, color="#444444", ls="--", lw=0.7)
    ax1.set_ylabel("Median score / Head-same")
    ax1.set_title("(a) Candidate edge scores")
    ax1.grid(axis="y", ls=":", lw=0.5, color="#cccccc")
    ax1.legend(frameon=False, loc="upper left", fontsize=8.5)

    modes = ["raw", "external", "full"]
    mlbl = ["Raw", "Ext-only", "Full ($+W_{aa}$)"]
    x2 = np.arange(3)
    for met, c, mk, lbl in [("All", "#111111", "o", "All"), ("Tail", "#2e7d32", "s", "Tail"), ("uFew", "#7b2cbf", "^", "uFew")]:
        off_m = [ab[(ab["vol_mode"] == m) & (ab["room"] == "off")][met].mean() for m in modes]
        on_m = [ab[(ab["vol_mode"] == m) & (ab["room"] == "on")][met].mean() for m in modes]
        ax2.plot(x2 - 0.06, off_m, ls="--", marker=mk, color=c, lw=1.2, ms=4.2, label=f"{lbl} (noR)")
        ax2.plot(x2 + 0.06, on_m, ls="-", marker=mk, color=c, lw=1.5, ms=4.6, label=f"{lbl} (+R)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(mlbl)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("(b) Volume normalization ablation (18 cells)")
    ax2.set_ylim(25, 72)
    ax2.grid(axis="y", ls=":", lw=0.5, color="#cccccc")
    ax2.legend(frameon=False, ncol=3, loc="lower center", fontsize=8.0, handlelength=1.6, columnspacing=0.6)

    fig.subplots_adjust(left=0.08, right=0.985, top=0.88, bottom=0.18, wspace=0.26)
    out = OUT_FIG / "figS2_volume_mechanism.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {out}")


def make_figS3_trajectories():
    """Vector PDF version of fine-tuning trajectory diagnostic (observational, no internal labels)."""
    df = pd.read_csv(CAMP_DATA / "e6b_trajectory_scores.csv")
    pairs = [
        ("in100", "bacon", "IN100 BaCon"),
        ("c100", "bacon", "C100 BaCon"),
        ("cub", "bacon", "CUB BaCon"),
        ("cars", "bacon", "Cars BaCon"),
        ("herb", "bacon", "Herb BaCon"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(7.0, 2.15), sharey=False)
    for ax, (ds, host, title) in zip(axes, pairs):
        sub = df[(df["dataset"] == ds) & (df["host"] == host)]
        g = sub.groupby("epoch")[["mng2p_all", "km_all", "knn_pur_new"]].mean()
        ep = g.index.values
        ax.plot(ep, g["mng2p_all"], color="#111111", ls="-", marker="o", ms=3.2, lw=1.25, label="MNG-2p (1.5x)")
        ax.plot(ep, g["km_all"], color="#7b2cbf", ls="--", marker="s", ms=3.0, lw=1.15, label="$k$-means")
        ax.plot(ep, g["knn_pur_new"], color="#c0392b", ls=":", marker="^", ms=3.0, lw=1.15, label="Novel $k$-NN pur.")
        ax.set_title(title, fontsize=9.0)
        ax.set_xlabel("Epoch", fontsize=9.0)
        ax.grid(True, ls=":", lw=0.5, color="#cccccc")
    axes[0].set_ylabel("Accuracy / Purity (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=False)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.76, bottom=0.22, wspace=0.38)
    out = OUT_FIG / "figS3_training_trajectories.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_ir_and_ratio_stress()
    make_figS1_per_pool_ir_and_ratio()
    make_figS2_volume_mechanism()
    make_figS3_trajectories()
