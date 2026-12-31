"""Generate IJCAI-27 compliant 9pt vector PDF figures (Phase 5 — ZERO PNGs, grayscale-safe, >=0.5pt strokes).

Reader-facing naming convention enforced EVERYWHERE:
  - Plain name (GANC, AvgLink) = no room; "+R" (GANC+R, AvgLink+R) = with MNG-2p-s room R_a
  - MNG-2p = old fixed-1.5x two-pass; MNG-2p-s = locked default; MNG^- = Pass 1 (no room)

Main paper figures (exact print width = 7.0 in, 9pt font):
  1. fig1_method_architecture.pdf : Clean vector diagram (Box 2 fixed: inline sum, zero overlap)
  2. fig2_ir_and_ratio_stress.pdf : Two-panel (a) IR 1..200 & (b) log mean true_r 0.33..17.5

Supplementary vector PDF figures (exact print width = 7.0 in, 9pt font):
  3. figS1_per_pool_ir_and_ratio.pdf : Per-pool IR (4) + per-setting ratio (4) + CUB (7.4x, 10.2x)
  4. figS2_volume_mechanism.pdf      : Internal-volume (W_aa) mechanism (legend placed cleanly outside!)
  5. figS3_sensitivity_and_chat.pdf  : Suite 11 sensitivity (6 params) + C_hat/C sweep (0.8..1.2C)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

P3 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v3")
CAMP_DATA = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\mng_validation_campaign\data")
OUT_FIG = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ijcai27_mng_paper\figures")
OUT_FIG.mkdir(parents=True, exist_ok=True)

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

# Strict Phase 5 reader-facing names (NO -s / -noR / -5C-s / (1.5x)!)
STYLES = {
    "MNG-2p-s":            dict(color="#111111", ls="-",                  marker="o", ms=5.0, lw=1.7, zorder=6, label="MNG-2p-s"),
    "MNG-":                dict(color="#1b6ca8", ls="--",                 marker="s", ms=4.6, lw=1.35, zorder=5, label=r"MNG$^-$"),
    "MNG-2p-orig":         dict(color="#c0392b", ls="-.",                 marker="^", ms=4.8, lw=1.35, zorder=4, label="MNG-2p"),
    "GANC-5C":             dict(color="#2e7d32", ls=":",                  marker="D", ms=4.4, lw=1.45, zorder=4, label="GANC+R"),
    "GANC+R":              dict(color="#2e7d32", ls=":",                  marker="D", ms=4.4, lw=1.45, zorder=4, label="GANC+R"),
    "GANC":                dict(color="#2e7d32", ls="--",                 marker="d", ms=4.4, lw=1.25, zorder=3, label="GANC"),
    "AvgLink-5C-s":        dict(color="#7b2cbf", ls=(0, (5, 2, 1, 2)),    marker="v", ms=4.8, lw=1.35, zorder=3, label="AvgLink+R"),
    "AvgLink-5C-s (fair)": dict(color="#7b2cbf", ls=(0, (5, 2, 1, 2)),    marker="v", ms=4.8, lw=1.35, zorder=3, label="AvgLink+R"),
    "MNG (50/50)":         dict(color="#b36b00", ls=(0, (2, 1.5)),        marker="x", ms=5.2, lw=1.3, zorder=3, label="MNG (50/50)"),
    "CW-5C":               dict(color="#8c564b", ls=(0, (4, 2)),          marker="P", ms=4.6, lw=1.25, zorder=3, label="CW-5C"),
    "SSKM":                dict(color="#555555", ls=(0, (1, 1.5)),        marker="*", ms=5.4, lw=1.15, zorder=2, label="SSKM"),
    "k-means":             dict(color="#999999", ls=(0, (3, 1, 1, 1, 1, 1)), marker="x", ms=4.6, lw=1.1, zorder=2, label="$k$-means"),
}


def make_fig1_architecture():
    """Exact 7.0 in wide x 2.30 in tall vector diagram at 9pt (Box 2 cleanly spaced, zero overlap)."""
    fig, ax = plt.subplots(figsize=(7.0, 2.30))
    ax.set_xlim(0, 7.0)
    ax.set_ylim(0, 2.30)
    ax.axis("off")

    def box(x, y, w, h, title, lines_list, fc="#f7f7f7", ec="#222222", lw=0.95, ls="-"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.06",
                           facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.11, title, ha="center", va="top",
                fontsize=9.0, fontweight="bold", color="#111111")
        # Place body lines at explicit y positions to guarantee zero vertical overlap!
        n = len(lines_list)
        top_y = y + h - 0.36
        bot_y = y + 0.13
        ys = [0.5 * (top_y + bot_y)] if n == 1 else np.linspace(top_y, bot_y, n)
        for yy, txt in zip(ys, lines_list):
            ax.text(x + w / 2, yy, txt, ha="center", va="center", fontsize=9.0, color="#111111")

    def arrow(x1, y1, x2, y2, ls="-"):
        arr = FancyArrowPatch((x1, y1), (x2, y2),
                              arrowstyle="-|>,head_length=5,head_width=3",
                              linewidth=0.95, linestyle=ls, color="#222222")
        ax.add_patch(arr)

    # Top row
    box(0.05, 1.26, 1.32, 0.96, "1. Init Nodes",
        ["$K$ anchors ($D_L$)", "$+5C$ micros ($X_U$)"], fc="#f2f2f2")
    box(1.57, 1.26, 1.62, 0.96, "2. Mutual $k$-NN",
        ["Jaccard graph $W$", r"$\mathrm{vol}(a) = \Sigma_b W_{ab}$", r"(retains $W_{aa}$)"], fc="#eaf2f8")
    box(3.39, 1.26, 1.68, 0.96, "3. Pass 1 / Pass 2",
        ["Heap merge on $W$", r"$W_{ab}/\min(\mathrm{vol}_a,\mathrm{vol}_b)$"], fc="#e8f5e9", lw=1.15)
    box(5.27, 1.26, 1.68, 0.96, "4. Cut & Assign",
        ["Cut at $C{-}K$ free", "Inductive / trans.", "cosine argmax"], fc="#f2f2f2")

    arrow(1.40, 1.74, 1.54, 1.74)
    arrow(3.22, 1.74, 3.36, 1.74)
    arrow(5.10, 1.74, 5.24, 1.74)

    # Bottom row
    box(0.05, 0.06, 1.22, 0.90, "Plug-in Gate",
        ["Works with", "6 merge rules", "(Table 2)"], fc="#fafafa", ls=":")
    box(1.45, 0.06, 4.10, 0.90,
        "Dispersion-Adaptive Anchor Room Gate (from Pass 1 $\\hat{y}^{(1)}$)",
        [
            r"$r_a{=}\max(n^{(1)}_{U,a},0.5)/n_{L,a},\;\hat{r}{=}\max(0.1,\mathrm{med}\,r_a),\;s{=}1.4826\,\mathrm{MAD}(\log r_a)$",
            r"$R_a{=}\hat{r}\,n_{L,a}\max(1.5,e^{2s}){+}5$   (if $|A_{\mathrm{val}}|{<}5$: return Pass 1 $\mathrm{MNG}^-$)",
        ],
        fc="#fff8e1", ec="#222222", lw=0.95, ls="--")
    box(5.73, 0.06, 1.22, 0.90, "Anchor Lock",
        ["Never merge", "two anchors", "($a{<}K, b{<}K$)"], fc="#fafafa", ls=":")

    arrow(4.60, 1.23, 4.60, 0.99, ls="--")
    arrow(3.88, 0.99, 3.88, 1.23, ls="-")
    ax.text(4.67, 1.11, "Pass 1", ha="left", va="center", fontsize=9.0)
    ax.text(3.81, 1.11, "$R_a$", ha="right", va="center", fontsize=9.0)

    arrow(1.30, 0.51, 1.42, 0.51, ls=":")
    arrow(5.70, 0.51, 5.58, 0.51, ls=":")

    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    out = OUT_FIG / "fig1_method_architecture.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig2_ir_and_ratio_stress():
    """Exact 7.0 in wide x 2.75 in tall two-panel figure at 9pt (clean +R naming)."""
    s3 = pd.read_csv(P3 / "suite3_e3_fair_ir_sweep.csv")
    s4 = pd.read_csv(P3 / "suite4_stress_033_to_18x.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75))

    p3 = s3.groupby(["pool", "target_ir", "method"])["All"].mean().unstack("method")
    m3 = p3.groupby("target_ir").mean()
    irs = [1, 10, 50, 100, 200]
    x1 = np.arange(len(irs))
    for meth in ["MNG-2p-s", "MNG-", "MNG-2p-orig", "GANC-5C", "AvgLink-5C-s (fair)"]:
        ax1.plot(x1, [m3.loc[ir, meth] for ir in irs], **STYLES[meth])
    ax1.set_xticks(x1)
    ax1.set_xticklabels([str(ir) for ir in irs])
    ax1.set_xlabel("Unlabelled imbalance ratio (IR)")
    ax1.set_ylabel("Class-average All (%)")
    ax1.set_title("(a) Skewed $D_U$ / balanced $D_L$ (mean of 4 pools)")
    ax1.set_ylim(64.5, 83.5)
    ax1.grid(True, ls=":", lw=0.6, color="#bbbbbb")

    s4_full = s4[s4["dataset"] != "cub"].copy()
    p4 = s4_full.groupby(["dataset", "host", "ratio", "method"])["All"].mean().unstack("method")
    m4 = p4.groupby("ratio").mean()
    tr4 = s4_full[s4_full["method"] == "MNG-2p-s"].groupby("ratio")["true_r"].mean()
    ratios = sorted(m4.index)
    xs = [float(tr4.loc[r]) for r in ratios]
    for meth in ["MNG-2p-s", "MNG-", "MNG-2p-orig", "GANC-5C", "AvgLink-5C-s", "MNG (50/50)"]:
        ax2.plot(xs, [m4.loc[r, meth] for r in ratios], **STYLES[meth])
    ax2.set_xscale("log")
    tick_x = [0.33, 1.0, 3.0, 9.0, xs[-1]]
    tick_lbl = ["0.33", "1.0", "3.0", "9.0", f"{xs[-1]:.1f}"]
    ax2.set_xticks(tick_x)
    ax2.set_xticklabels(tick_lbl)
    ax2.minorticks_off()
    ax2.set_xlabel("Mean true ratio $r = |D_U^{\\mathrm{kn}}|/|D_L|$ (log scale)")
    ax2.set_ylabel("Class-average All (%)")
    ax2.set_title("(b) Split-ratio stress (mean of 4 settings)")
    ax2.set_ylim(53.0, 76.5)
    ax2.grid(True, ls=":", lw=0.6, color="#bbbbbb")

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01),
               ncol=3, frameon=False, handlelength=2.2, columnspacing=1.2)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.77, bottom=0.18, wspace=0.26)
    out = OUT_FIG / "fig2_ir_and_ratio_stress.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {out}")


def make_figS1_per_pool_ir_and_ratio():
    s3 = pd.read_csv(P3 / "suite3_e3_fair_ir_sweep.csv")
    s4 = pd.read_csv(P3 / "suite4_stress_033_to_18x.csv")

    fig, axes = plt.subplots(3, 3, figsize=(7.0, 6.2))
    irs = [1, 10, 50, 100, 200]
    x1 = np.arange(len(irs))
    pools = [("c100_bacon_ckpt", "C100 BaCon"), ("c100_frozen", "C100 Frozen"),
             ("in100_bacon_ckpt", "IN100 BaCon"), ("in100_frozen", "IN100 Frozen")]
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

    full_sets = [("c100ir100", "BaCon", "Ratio: C100 BaCon", axes[0, 2]),
                 ("c100ir100", "SimGCD", "Ratio: C100 SimGCD", axes[1, 2]),
                 ("in100", "BaCon", "Ratio: IN100 BaCon", axes[2, 0]),
                 ("in100", "SelEx", "Ratio: IN100 SelEx", axes[2, 1])]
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
        ax.set_xticks([0.33, 1.0, 3.0, xs[-1]])
        ax.set_xticklabels(["0.3", "1", "3", f"{xs[-1]:.1f}"])
        ax.minorticks_off()
        ax.set_title(title)
        ax.grid(True, ls=":", lw=0.5, color="#cccccc")
    axes[2, 0].set_ylabel("All (%)")

    axc = axes[2, 2]
    cub = p4.loc[("cub", "BaCon")]
    x_c = np.arange(2)
    meths_c = ["MNG-2p-s", "GANC-5C", "AvgLink-5C-s", "MNG (50/50)"]
    hatches = ["", "//", "..", "xx"]
    cols_c = ["#333333", "#2e7d32", "#7b2cbf", "#b36b00"]
    w = 0.19
    for i, m in enumerate(meths_c):
        axc.bar(x_c + (i - 1.5) * w, [cub.loc[9.0, m], cub.loc[18.0, m]], width=w, color=cols_c[i],
                hatch=hatches[i], edgecolor="#111111", linewidth=0.6, alpha=0.85)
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
    """Vector PDF of W_aa mechanism at 9pt — legend placed cleanly OUTSIDE below panel (b) (zero overlap!)."""
    edges = pd.read_csv(CAMP_DATA / "e4_candidate_edge_scores.csv")
    ab = pd.read_csv(CAMP_DATA / "e4_volume_ablation.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.95))

    g_lbls = ["Head\n(same)", "Med\n(same)", "Tail\n(same)", "Cross\n(false)"]
    x = np.arange(4)
    w = 0.25
    specs = [("raw_w", "#888888", "", "Raw $W_{ab}$"),
             ("sc_ext", "#c0392b", "//", "Ext-only (no $W_{aa}$)"),
             ("sc_full", "#1b6ca8", "", "Full ($+W_{aa}$)")]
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
    ax1.legend(frameon=False, loc="upper left", fontsize=9.0)

    modes = ["raw", "external", "full"]
    mlbl = ["Raw", "Ext-only", "Full ($+W_{aa}$)"]
    x2 = np.arange(3)
    for met, c, mk, lbl in [("All", "#111111", "o", "All"), ("Tail", "#2e7d32", "s", "Tail"), ("uFew", "#7b2cbf", "^", "uFew")]:
        off_m = [ab[(ab["vol_mode"] == m) & (ab["room"] == "off")][met].mean() for m in modes]
        on_m = [ab[(ab["vol_mode"] == m) & (ab["room"] == "on")][met].mean() for m in modes]
        ax2.plot(x2 - 0.06, off_m, ls="--", marker=mk, color=c, lw=1.2, ms=4.2, label=f"{lbl} (no room)")
        ax2.plot(x2 + 0.06, on_m, ls="-", marker=mk, color=c, lw=1.5, ms=4.6, label=f"{lbl} (+R)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(mlbl)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("(b) Volume normalization ablation (18 cells)")
    ax2.set_ylim(28, 72)
    ax2.grid(axis="y", ls=":", lw=0.5, color="#cccccc")
    # Place legend cleanly BELOW ax2 outside axes so it NEVER touches any line!
    ax2.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.48, -0.22),
               fontsize=8.5, handlelength=1.7, columnspacing=0.8)

    fig.subplots_adjust(left=0.08, right=0.985, top=0.90, bottom=0.28, wspace=0.26)
    out = OUT_FIG / "figS2_volume_mechanism.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {out}")


def make_figS3_sensitivity_and_chat():
    """Suite 11 vector PDF: 6 sensitivity subplots (top 2x3) + C_hat/C curves D_U & Test_ind (bottom 1x2)."""
    f11a = P3 / "suite11a_sensitivity.csv"
    f11b = P3 / "suite11b_chat_sweep.csv"
    if not (f11a.is_file() and f11b.is_file()):
        print("Skipping figS3_sensitivity_and_chat.pdf (Suite 11 CSVs not ready yet)")
        return
    s11a = pd.read_csv(f11a)
    s11b = pd.read_csv(f11b)

    # Figure S3a: Sensitivity (2x3 grid, 7.0 in x 4.2 in, 9pt)
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.1))
    specs = [
        ("MICRO", "Micro multiplier", 5),
        ("k_factor", "$k$ scale factor", 2.5),
        ("m_div", "$m_{\\min}$ divisor", 4.0),
        ("floor", "Room floor", 1.5),
        ("s_coef", "$s$ exponent coef.", 2.0),
        ("offset", "Room offset", 5.0),
    ]
    for ax, (pname, title, defv) in zip(axes.ravel(), specs):
        sub = s11a[s11a["param"] == pname]
        du = sub[sub["split"] == "D_U"].groupby(["value", "set"])["All"].mean().groupby("value").mean()
        te = sub[sub["split"] == "Test_ind"].groupby(["value", "set"])["All"].mean().groupby("value").mean()
        xs = sorted(du.index)
        xi = np.arange(len(xs))
        ax.plot(xi, [du.loc[v] for v in xs], color="#111111", ls="-", marker="o", ms=4.5, lw=1.4, label="$D_U$ (mean 3 sets)")
        ax.plot(xi, [te.loc[v] for v in xs], color="#1b6ca8", ls="--", marker="s", ms=4.2, lw=1.35, label="Ind. Test (mean 3 sets)")
        def_i = [i for i, v in enumerate(xs) if abs(v - defv) < 1e-9][0]
        ax.axvline(def_i, color="#888888", ls=":", lw=0.9)
        ax.set_xticks(xi)
        ax.set_xticklabels([f"{v:g}" for v in xs])
        ax.set_title(title)
        ax.grid(axis="y", ls=":", lw=0.5, color="#cccccc")
    axes[0, 0].set_ylabel("All (%)")
    axes[1, 0].set_ylabel("All (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.87, bottom=0.09, wspace=0.28, hspace=0.42)
    out_a = OUT_FIG / "figS3_sensitivity.pdf"
    fig.savefig(out_a, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {out_a}")

    # Figure S4: C_hat/C sweep (1x2 grid, 7.0 in x 2.85 in, 9pt)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.85))
    ratios = [0.8, 0.9, 1.0, 1.1, 1.2]
    xc = np.arange(len(ratios))
    meths = ["MNG-2p-s", "MNG-", "GANC+R", "GANC", "CW-5C", "SSKM", "k-means"]
    for ax, sp, title in ((ax1, "D_U", "(a) $D_U$ (mean of IN100, C100, CUB)"),
                          (ax2, "Test_ind", "(b) Inductive Test (mean of 3 sets)")):
        sub = s11b[s11b["split"] == sp].groupby(["c_ratio", "method", "set"])["All"].mean().groupby(["c_ratio", "method"]).mean().unstack("c_ratio")
        for m in meths:
            ax.plot(xc, [sub.loc[m, r] for r in ratios], **STYLES[m])
        ax.set_xticks(xc)
        ax.set_xticklabels([f"{r:g}$C$" for r in ratios])
        ax.set_xlabel("Assumed class count $\\hat{C}$")
        ax.set_ylabel("Class-average All (%)")
        ax.set_title(title)
        ax.grid(True, ls=":", lw=0.5, color="#cccccc")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
               ncol=4, frameon=False, handlelength=2.0, columnspacing=0.9)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.76, bottom=0.18, wspace=0.26)
    out_b = OUT_FIG / "figS4_chat_sweep.pdf"
    fig.savefig(out_b, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {out_b}")


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_ir_and_ratio_stress()
    make_figS1_per_pool_ir_and_ratio()
    make_figS2_volume_mechanism()
    make_figS3_sensitivity_and_chat()
