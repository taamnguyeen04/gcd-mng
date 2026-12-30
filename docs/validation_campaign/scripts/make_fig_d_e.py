"""Generate publication-quality Fig D (E4 Volume Mechanism) and Fig E (E5B/E5C Sensitivity & Stress)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

CAMP = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\mng_validation_campaign")
DATA = CAMP / "data"
FIG = CAMP / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})


def make_fig_d():
    edges = pd.read_csv(DATA / "e4_candidate_edge_scores.csv")
    ab = pd.read_csv(DATA / "e4_volume_ablation.csv")

    fig = plt.figure(figsize=(11.2, 3.85))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.05, 1.1], wspace=0.30)

    # Panel (a): Candidate edge score ratio (same-class vs cross-class) across head/med/tail
    ax = fig.add_subplot(gs[0])
    groups = ["head", "med", "tail"]
    g_lbls = ["Head\n(same)", "Med\n(same)", "Tail\n(same)", "Cross\n(false)"]
    x = np.arange(4)
    w = 0.25
    colors = {"raw_w": "#7f8c8d", "sc_ext": "#d62728", "sc_full": "#1f77b4"}
    labels = {"raw_w": "Raw $w_{ab}$", "sc_ext": "External-only", "sc_full": "Full ($+W_{aa}$)"}
    for i, col in enumerate(["raw_w", "sc_ext", "sc_full"]):
        ref = edges.loc[(edges["group"] == "head") & (edges["same_class"] == True), col].median()
        ref = ref if ref > 1e-12 else 1.0
        vals = [
            edges.loc[(edges["group"] == "head") & (edges["same_class"] == True), col].median() / ref,
            edges.loc[(edges["group"] == "med") & (edges["same_class"] == True), col].median() / ref,
            edges.loc[(edges["group"] == "tail") & (edges["same_class"] == True), col].median() / ref,
            edges.loc[edges["same_class"] == False, col].median() / ref,
        ]
        ax.bar(x + (i - 1) * w, vals, width=w, color=colors[col], label=labels[col], alpha=0.92, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(g_lbls)
    ax.axhline(1.0, color="#aaa", ls="--", lw=0.7)
    ax.set_ylabel("Median Score (norm. to Head same = 1)")
    ax.set_title("(a) Candidate Edge Scores (same vs cross)")
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.legend(frameon=False, loc="upper left", fontsize=7.2)

    # Panel (b): 3x2 Ablation All / Tail / uFew (Room Off & Room On)
    ax = fig.add_subplot(gs[1])
    modes = ["raw", "external", "full"]
    mode_lbl = ["Raw", "Ext-only\n(no $W_{aa}$)", "Full\n($+W_{aa}$)"]
    x = np.arange(len(modes))
    w = 0.25
    for i, (metric, col, lbl) in enumerate([("All", "#1f77b4", "All"), ("Tail", "#2ca02c", "Tail"), ("uFew", "#9467bd", "uFew")]):
        off_m = [ab[(ab["vol_mode"] == m) & (ab["room"] == "off")][metric].mean() for m in modes]
        on_m = [ab[(ab["vol_mode"] == m) & (ab["room"] == "on")][metric].mean() for m in modes]
        ax.plot(x - 0.08, off_m, "o--", color=col, alpha=0.75, lw=1.4, markersize=5, label=f"{lbl} (Off)")
        ax.plot(x + 0.08, on_m, "s-", color=col, lw=1.8, markersize=5.5, label=f"{lbl} (On)")
    ax.set_xticks(x)
    ax.set_xticklabels(mode_lbl)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(b) 3×2 Volume Ablation (18 cells)")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.set_ylim(25, 72)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7.0)

    # Panel (c): Tail->Head error & N->K error across 3 modes
    ax = fig.add_subplot(gs[2])
    x = np.arange(len(modes))
    w = 0.19
    series = [
        ("t2h_macro", "off", "#d62728", "T→H (Off)"),
        ("t2h_macro", "on", "#ff9896", "T→H (On)"),
        ("N->K", "off", "#ff7f0e", "N→K (Off)"),
        ("N->K", "on", "#ffbb78", "N→K (On)"),
    ]
    for i, (met, rm, col, lbl) in enumerate(series):
        vals = [ab[(ab["vol_mode"] == m) & (ab["room"] == rm)][met].mean() for m in modes]
        ax.bar(x + (i - 1.5) * w, vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(mode_lbl)
    ax.set_ylabel("Error Rate (%) ↓")
    ax.set_title("(c) Tail→Head & N→K Error Rates")
    ax.set_ylim(0, 28)
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7.2)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.87, bottom=0.26)
    out = FIG / "figD_e4_volume_mechanism.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_e():
    e5b = pd.read_csv(DATA / "e5b_room_sensitivity.csv")
    e5c = pd.read_csv(DATA / "e5c_stress_all_hosts.csv")

    fig = plt.figure(figsize=(11.6, 3.85))
    gs = gridspec.GridSpec(1, 3, width_ratios=[0.95, 1.15, 1.15], wspace=0.30)

    # Panel (a): E5B Heatmap (held-out 4 sets)
    ax = fig.add_subplot(gs[0])
    ho = e5b[e5b["is_dev_set"] == False].copy() if "is_dev_set" in e5b.columns else e5b.copy()
    ho["beta_str"] = ho["beta"].astype(str)
    betas = ["1.0", "1.25", "1.5", "2.0", "3.0"]
    deltas = sorted(ho["delta"].unique())
    mat = np.zeros((len(betas), len(deltas)))
    for i, b in enumerate(betas):
        for j, d in enumerate(deltas):
            sub = ho[(ho["beta_str"] == b) & (ho["delta"] == d)]
            mat[i, j] = sub["All"].mean() if len(sub) else np.nan
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=65.2, vmax=67.3)
    for i in range(len(betas)):
        for j in range(len(deltas)):
            v = mat[i, j]
            if np.isfinite(v):
                txt_col = "white" if v > 66.65 else "#222"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.8, color=txt_col, fontweight="bold" if v >= 67.0 else "normal")
    inf_val = ho[ho["beta_str"] == "inf"]["All"].mean()
    ax.set_xticks(range(len(deltas)))
    ax.set_xticklabels([f"δ={int(d)}" for d in deltas])
    ax.set_yticks(range(len(betas)))
    ax.set_yticklabels([f"β={b}" for b in betas])
    ax.set_title(f"(a) E5B Held-Out Grid (β=∞: {inf_val:.2f}%)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)

    # Panels (b) & (c): E5C Eq. 8 Failure Hosts (SimGCD C100 & SelEx IN100)
    def plot_stress(ax, ds, host, title):
        sub = e5c[(e5c["dataset"] == ds) & (e5c["host"] == host)]
        ratios = sorted(sub["target_ratio"].unique())
        r_lbl = [f"{r:g}×" for r in ratios]
        x = np.arange(len(ratios))
        avail = list(sub["method"].unique())
        specs = [
            ("Oracle_room_ONLY", "#111111", ":", "o", 1.5, "Oracle*"),
            ("MNG-2p", "#1f77b4", "-", "s", 2.0, "MNG-2p"),
            ("MNG-50/50", "#ff7f0e", "--", "^", 1.5, "MNG-50/50"),
            ("MNG-link", "#d62728", "-.", "v", 1.6, "Eq.8 link"),
            ("MNG-", "#2ca02c", ":", "d", 1.4, "MNG⁻"),
            ("CW-5C", "#9467bd", "--", "", 1.2, "CW-5C"),
        ]
        for m, col, ls, mk, lw, lbl in specs:
            key = m if m in avail else next((a for a in avail if a.lower() == m.lower()), None)
            if key is None:
                continue
            ys = [sub[(sub["method"] == key) & (sub["target_ratio"] == r)]["All"].mean() for r in ratios]
            ax.plot(x, ys, ls=ls, color=col, marker=mk if mk else None, lw=lw, markersize=4.5, label=lbl)
        ax.set_xticks(x)
        ax.set_xticklabels(r_lbl, rotation=25)
        ax.set_xlabel("Known:Novel Split Ratio")
        ax.set_ylabel("All Accuracy (%)")
        ax.set_title(title)
        ax.grid(axis="y", ls=":", alpha=0.45)

    ax_b = fig.add_subplot(gs[1])
    plot_stress(ax_b, "c100ir100", "SimGCD", "(b) E5C Failure Host: C100 SimGCD")
    ax_c = fig.add_subplot(gs[2])
    plot_stress(ax_c, "in100", "SelEx", "(c) E5C Failure Host: IN100 SelEx")
    handles, labels = ax_b.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=6, loc="lower center", bbox_to_anchor=(0.66, 0.015), fontsize=7.5)

    fig.subplots_adjust(left=0.055, right=0.985, top=0.87, bottom=0.22)
    out = FIG / "figE_e5bc_sensitivity_stress.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_fig_d()
    make_fig_e()
