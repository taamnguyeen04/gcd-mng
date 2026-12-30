"""Zero-training paper analyses & publication-ready figures for MNG.

Does NOT modify mng_group.py. Runs directly on saved final_features.npz (RTX 4050 GPU or CPU):
  1. Teaser Figure (Rank-Size Distribution): Ground Truth vs k-means vs Cap-Ward vs MNG on IN100-LT & Herbarium 19.
  2. Hyperparameter Sensitivity (4 panels): MICRO (2..10), K_FACTOR (1.5..4.0), ROOM_scale (1.2..inf), M_DIV (2..6)
     across IN100-LT, C100-LT IR100, CUB (BaCon 3 seeds, D_U & Test).
  3. Unknown Number of Classes (C_hat / C in {0.8, 0.9, 1.0, 1.1, 1.2}): k-means, SSKM, Cap-Ward, MNG-, MNG
     across IN100-LT, C100-LT IR100, CUB (BaCon 3 seeds, D_U & Test).
  4. Breaking the 50/50 Room Assumption (n_du_known / n_lab in {0.33, 0.5, 0.75, 1.0, 1.5, 2.0}):
     k-means, SSKM, Cap-Ward, MNG-, MNG on IN100-LT & C100-LT IR100 (BaCon 3 seeds, D_U).
  5. Error Mechanism Breakdown (from all_scores.csv: Few, uFew, N->K, N->N', starved) + Wall-clock Runtime Benchmark
     (k-means, SSKM, Cap-Ward, MNG on IN100-LT, C100-LT IR100, CUB, Herbarium 19).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
WORK = HERE / "worktree_v8"
sys.path.insert(0, str(WORK))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mng_group as g  # noqa: E402

# Colorblind-safe palette
PALETTE = {
    "GT": "#111111",
    "k-means": "#D55E00",
    "RAW+KM": "#D55E00",
    "SSKM": "#CC79A7",
    "Cap-Ward": "#E69F00",
    "RAW+CW": "#E69F00",
    "MNG-": "#56B4E9",
    "MNG": "#0072B2",
}


def mng_custom(xl, yl, x, num_known, num_classes, micro, balanced=False, size_check=True,
               k_factor=g.K_FACTOR, m_div=g.M_DIV, m_min_floor=g.M_MIN, room_scale=g.ROOM[0], room_bias=g.ROOM[1],
               device="cuda"):
    """Calls g._nearest, g._micro_links, g._merge with custom hyperparameters (mng_group.py itself untouched)."""
    k_known, c = int(num_known), int(num_classes)
    xl, x, yl = g._l2(np.asarray(xl, np.float32)), g._l2(np.asarray(x, np.float32)), np.asarray(yl, np.int64)
    n = len(x)
    k = max(4, int(round(k_factor * np.sqrt(n / max(c, 1)))))
    m_min = max(m_min_floor, int(round(k / m_div)))
    micro = np.unique(micro, return_inverse=True)[1].reshape(-1)
    lab = np.concatenate([yl, k_known + micro])
    m = k_known + int(micro.max()) + 1
    xa = np.vstack([xl, x])
    w = g._micro_links(g._nearest(xa, k, device), lab, m)
    size, total = np.bincount(lab, minlength=m), np.zeros((m, x.shape[1]))
    np.add.at(total, lab, xa)
    n_lab = np.bincount(yl, minlength=k_known).astype(np.float64)
    expected = np.full(k_known, n / max(c, 1)) if balanced else n_lab
    room = (room_scale * expected + room_bias) if (size_check and np.isfinite(room_scale)) else None
    n_free = max(1, c - k_known)
    _, keep, total = g._merge(w, size, total, k_known, n_free, m_min, n_lab, room)
    centres = g._l2(total[keep])
    pred = (x @ centres.T).argmax(1).astype(np.int64)
    return pred


def load_npz(path: Path):
    with np.load(path) as z:
        d = {n: z[n] for n in z.files if not n.startswith("logits")}
    yl, yu = d["y_lab"].astype(np.int64), d["y_du"].astype(np.int64)
    k = int(d["num_known"])
    c = int(d["num_classes"])
    xl = g._l2(d["x_lab"].astype(np.float32))
    xu = g._l2(d["x_du"].astype(np.float32))
    counts = np.bincount(np.concatenate([yl, yu]), minlength=c)
    has_test = "x_test" in d and not (d["x_test"].shape == d["x_du"].shape and np.array_equal(d["y_test"], d["y_du"]))
    xt = g._l2(d["x_test"].astype(np.float32)) if has_test else None
    yt = d["y_test"].astype(np.int64) if has_test else None
    return xl, yl, xu, yu, xt, yt, k, c, counts


def find_run_paths():
    import score_mng
    roots = [Path(r"D:\gcd-hosts\Ke_hoach_y_tuong_1_2"), Path(r"D:\gcd-hosts\research_redesign\evidence")]
    hit = score_mng.find(roots, score_mng.registry())
    # Map (set, host, seed) -> path
    return {k: v[1] for k, v in hit.items() if v}


def eval_all_acc(metrics, y, p, k, c, counts):
    from report_v8 import score
    return float(score(metrics, y, np.asarray(p, np.int64), k, c, counts)["All"])


# =====================================================================
# EXP 1: Teaser — Rank-Size Distribution (Predicted vs Ground Truth)
# =====================================================================
def run_exp1_rank_size(paths, ev, ebp, dev, out_dir: Path):
    print("\n=== EXP 1: Rank-Size Distribution (Teaser) ===", flush=True)
    targets = [
        ("IN100-LT (IR 213, BaCon)", paths[("in100", "BaCon", 0)]),
        ("Herbarium 19 (IR 46, BaCon 200ep)", paths[("herb", "BaCon, 200 epochs", 0)]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3))
    csv_rows = []
    for ax, (title, pth) in zip(axes, targets):
        xl, yl, xu, yu, _, _, k, c, _ = load_npz(pth)
        gt_sizes = np.sort(np.bincount(yu, minlength=c))[::-1]
        p_km = ev.run_greedy_kmeans_gpu(xu, c, seed=0)
        p_cw = ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=ev.run_greedy_kmeans_gpu(xu, min(len(xu), 2 * c), seed=0), mode="cap_ward")["pred"]
        micro = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c), seed=0)
        p_mng = g.mng_groups(xl, yl, xu, k, c, micro, balanced=False, size_check=True, device=dev)["pred"]

        def sorted_sizes(pred):
            cnt = np.bincount(np.asarray(pred, np.int64), minlength=c)
            if len(cnt) < c:
                cnt = np.pad(cnt, (0, c - len(cnt)))
            return np.sort(cnt)[::-1][:c]

        s_km, s_cw, s_mng = sorted_sizes(p_km), sorted_sizes(p_cw), sorted_sizes(p_mng)
        ranks = np.arange(1, c + 1)

        # Compute L1 log-size error vs GT (lower = closer to true long-tail distribution)
        log_err = lambda s: float(np.mean(np.abs(np.log10(np.maximum(s, 1)) - np.log10(np.maximum(gt_sizes, 1)))))
        e_km, e_cw, e_mng = log_err(s_km), log_err(s_cw), log_err(s_mng)
        print(f"  {title}: log10-MAE | k-means={e_km:.3f}, Cap-Ward={e_cw:.3f}, MNG={e_mng:.3f}", flush=True)
        for mname, sarr, err in (("GT", gt_sizes, 0.0), ("k-means", s_km, e_km), ("Cap-Ward", s_cw, e_cw), ("MNG", s_mng, e_mng)):
            csv_rows.append({"dataset": title, "method": mname, "log10_mae": round(err, 4), "max_size": int(sarr[0]), "median_size": int(np.median(sarr)), "min_size": int(sarr[-1]), "zero_clusters": int((sarr == 0).sum())})

        ax.plot(ranks, np.maximum(gt_sizes, 0.8), color=PALETTE["GT"], linewidth=2.3, linestyle="--", label="Ground Truth", zorder=5)
        ax.plot(ranks, np.maximum(s_km, 0.8), color=PALETTE["k-means"], linewidth=1.8, alpha=0.9, label=f"k-means (log-MAE {e_km:.2f})")
        ax.plot(ranks, np.maximum(s_cw, 0.8), color=PALETTE["Cap-Ward"], linewidth=1.8, alpha=0.9, label=f"Cap-Ward (log-MAE {e_cw:.2f})")
        ax.plot(ranks, np.maximum(s_mng, 0.8), color=PALETTE["MNG"], linewidth=2.2, alpha=0.95, label=f"MNG (log-MAE {e_mng:.2f})", zorder=4)
        # Reference line N/C
        ax.axhline(len(xu) / c, color="#777777", linestyle=":", linewidth=1.0, label=f"Mean N/C = {len(xu)/c:.0f}")
        ax.set_yscale("log")
        ax.set_xlabel("Class / Cluster Rank (largest → smallest)", fontsize=9.5)
        ax.set_ylabel("Images per Cluster (log scale)", fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.2, loc="lower left")

    fig.suptitle("Predicted Cluster Size Distribution vs Ground Truth on Long-Tail D_U", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig1_rank_size_teaser.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    with open(out_dir / "exp1_rank_size.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)


# =====================================================================
# EXP 2: Hyperparameter Sensitivity (4 panels)
# =====================================================================
def run_exp2_sensitivity(paths, ev, metrics, dev, out_dir: Path):
    print("\n=== EXP 2: Hyperparameter Sensitivity (4 panels) ===", flush=True)
    datasets = [("in100", "IN100-LT (IR 213)"), ("c100ir100", "C100-LT (IR 100)"), ("cub", "CUB (IR 10)")]
    sweeps = [
        ("MICRO", "Micro-prototypes (×C)", [2, 3, 5, 7, 10], 5),
        ("K_FACTOR", "k-NN factor (α in α√(N/C))", [1.5, 2.0, 2.5, 3.0, 4.0], 2.5),
        ("ROOM", "Anchor room scale (β)", [1.2, 1.5, 2.0, 3.0, float("inf")], 1.5),
        ("M_DIV", "Min-group divisor (k / d)", [2, 3, 4, 6], 4),
    ]
    rows = []
    for ds_key, ds_name in datasets:
        for seed in (0, 1, 2):
            xl, yl, xu, yu, xt, yt, k, c, counts = load_npz(paths[(ds_key, "BaCon", seed)])
            for sp, x, y, bal in (("D_U", xu, yu, False), ("Test", xt, yt, True)):
                # Cache micro_5 for the 3 non-MICRO sweeps (seed=0 clustering for speed & clean trend; average over 3 train seeds!)
                micro_cache = {5: ev.run_greedy_kmeans_gpu(x, min(len(x), 5 * c), seed=0)}
                for pname, _, vals, _ in sweeps:
                    for val in vals:
                        if pname == "MICRO":
                            if val not in micro_cache:
                                micro_cache[val] = ev.run_greedy_kmeans_gpu(x, min(len(x), int(val) * c), seed=0)
                            pred = mng_custom(xl, yl, x, k, c, micro_cache[val], balanced=bal, device=dev)
                        elif pname == "K_FACTOR":
                            pred = mng_custom(xl, yl, x, k, c, micro_cache[5], balanced=bal, k_factor=float(val), device=dev)
                        elif pname == "ROOM":
                            pred = mng_custom(xl, yl, x, k, c, micro_cache[5], balanced=bal, size_check=np.isfinite(val), room_scale=float(val), device=dev)
                        else:
                            pred = mng_custom(xl, yl, x, k, c, micro_cache[5], balanced=bal, m_div=float(val), device=dev)
                        acc = eval_all_acc(metrics, y, pred, k, c, counts)
                        rows.append({"dataset": ds_key, "ds_name": ds_name, "seed": seed, "split": sp, "param": pname, "value": "∞ (MNG-)" if not np.isfinite(val) else str(val), "All": round(acc, 3)})
        print(f"  done sensitivity for {ds_name}", flush=True)

    with open(out_dir / "exp2_sensitivity.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Plot 4-panel figure (solid = D_U, dashed = Test)
    ds_colors = {"in100": "#0072B2", "c100ir100": "#E69F00", "cub": "#009E73"}
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.8))
    for ax, (pname, xlabel, vals, default) in zip(axes, sweeps):
        xlabels = ["∞\n(MNG-)" if not np.isfinite(v) else str(v) for v in vals]
        xidx = np.arange(len(vals))
        def_idx = vals.index(default)
        ax.axvline(def_idx, color="#888888", linestyle=":", linewidth=1.2, zorder=1)
        for ds_key, ds_name in datasets:
            for sp, ls, mk in (("D_U", "-", "o"), ("Test", "--", "s")):
                ys = []
                for v in vals:
                    vstr = "∞ (MNG-)" if not np.isfinite(v) else str(v)
                    sub = [r["All"] for r in rows if r["dataset"] == ds_key and r["split"] == sp and r["param"] == pname and r["value"] == vstr]
                    ys.append(float(np.mean(sub)))
                lbl = f"{ds_name} ({sp})" if pname == "MICRO" else None
                ax.plot(xidx, ys, color=ds_colors[ds_key], linestyle=ls, marker=mk, markersize=4.5, linewidth=1.8, label=lbl)
        ax.set_xticks(xidx)
        ax.set_xticklabels(xlabels, fontsize=8.5)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title(pname, fontsize=10, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Class-Average All Accuracy (%)", fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=8.5)
    fig.suptitle("Hyperparameter Sensitivity of MNG (BaCon, 3 seeds; dotted line = default setting)", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.11, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig2_hyperparam_sensitivity.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# EXP 3: Unknown Number of Classes (C_hat / C in {0.8, 0.9, 1.0, 1.1, 1.2})
# =====================================================================
def run_exp3_unknown_c(paths, ev, ebp, metrics, dev, out_dir: Path):
    print("\n=== EXP 3: Unknown Number of Classes (C_hat) ===", flush=True)
    datasets = [("in100", "IN100-LT (IR 213)"), ("c100ir100", "C100-LT (IR 100)"), ("cub", "CUB (IR 10)")]
    ratios = [0.8, 0.9, 1.0, 1.1, 1.2]
    methods = ("k-means", "SSKM", "Cap-Ward", "MNG-", "MNG")
    rows = []
    for ds_key, ds_name in datasets:
        for seed in (0, 1, 2):
            xl, yl, xu, yu, xt, yt, k, c, counts = load_npz(paths[(ds_key, "BaCon", seed)])
            for sp, x, y, bal in (("D_U", xu, yu, False), ("Test", xt, yt, True)):
                for rat in ratios:
                    c_hat = max(k + 1, int(round(c * rat)))
                    p_km = ev.run_greedy_kmeans_gpu(x, c_hat, seed=0)
                    p_ss = ev.run_sskm_gpu(x, xl, yl, c_hat, k, seed=0)
                    p_cw = ebp.eb_ward_merge(x, c_hat, xl=xl, yl=yl, fine_labels=ev.run_greedy_kmeans_gpu(x, min(len(x), 2 * c_hat), seed=0), mode="cap_ward")["pred"]
                    micro = ev.run_greedy_kmeans_gpu(x, min(len(x), g.MICRO * c_hat), seed=0)
                    p_mng_m = g.mng_groups(xl, yl, x, k, c_hat, micro, balanced=bal, size_check=False, device=dev)["pred"]
                    p_mng = g.mng_groups(xl, yl, x, k, c_hat, micro, balanced=bal, size_check=True, device=dev)["pred"]
                    for mname, pred in (("k-means", p_km), ("SSKM", p_ss), ("Cap-Ward", p_cw), ("MNG-", p_mng_m), ("MNG", p_mng)):
                        acc = eval_all_acc(metrics, y, pred, k, c, counts)
                        rows.append({"dataset": ds_key, "ds_name": ds_name, "seed": seed, "split": sp, "ratio": rat, "c_hat": c_hat, "method": mname, "All": round(acc, 3)})
        print(f"  done unknown-C for {ds_name}", flush=True)

    with open(out_dir / "exp3_unknown_c.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.6), sharex=True)
    for ri, sp in enumerate(("D_U", "Test")):
        for ci, (ds_key, ds_name) in enumerate(datasets):
            ax = axes[ri, ci]
            ax.axvline(1.0, color="#888888", linestyle=":", linewidth=1.1)
            for mname in methods:
                ys = [float(np.mean([r["All"] for r in rows if r["dataset"] == ds_key and r["split"] == sp and r["ratio"] == rat and r["method"] == mname])) for rat in ratios]
                lw = 2.3 if mname == "MNG" else 1.7
                ls = "--" if mname == "MNG-" else "-"
                ax.plot(ratios, ys, color=PALETTE[mname], linewidth=lw, linestyle=ls, marker="o", markersize=4.5, label=mname if (ri == 0 and ci == 0) else None)
            if ri == 0:
                ax.set_title(ds_name, fontsize=10.5, fontweight="bold")
            if ci == 0:
                ax.set_ylabel(f"{sp} All Accuracy (%)", fontsize=9.5, fontweight="bold")
            if ri == 1:
                ax.set_xlabel("Estimated class ratio (Ĉ / C)", fontsize=9)
            ax.set_xticks(ratios)
            ax.grid(True, linestyle="--", alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.0), frameon=True, fontsize=9)
    fig.suptitle("Robustness to Estimated Number of Classes Ĉ (BaCon, 3 seeds)", fontsize=12.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig3_unknown_c.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# EXP 4: Breaking the 50/50 Room Assumption (n_du_known / n_lab != 1.0)
# =====================================================================
def run_exp4_break_room(paths, ev, ebp, metrics, dev, out_dir: Path):
    print("\n=== EXP 4: Breaking the 50/50 Room Assumption ===", flush=True)
    datasets = [("in100", "IN100-LT (IR 213)"), ("c100ir100", "C100-LT (IR 100)")]
    # Ratio r = expected (n_du_known / n_lab):
    # r < 1.0: subsample Known images inside D_U to fraction r (keep all Novel in D_U and all D_L)
    # r > 1.0: subsample D_L to fraction 1/r (keep all D_U)
    ratios = [0.33, 0.5, 0.75, 1.0, 1.5, 2.0]
    methods = ("k-means", "SSKM", "Cap-Ward", "MNG-", "MNG")
    rows = []
    for ds_key, ds_name in datasets:
        for seed in (0, 1, 2):
            xl0, yl0, xu0, yu0, _, _, k, c, _ = load_npz(paths[(ds_key, "BaCon", seed)])
            rng = np.random.default_rng(100 + seed)
            for rat in ratios:
                if rat < 1.0:
                    xl, yl = xl0, yl0
                    keep_idx = []
                    for cls in range(c):
                        idx = np.where(yu0 == cls)[0]
                        if cls < k and len(idx) > 1:
                            m_keep = max(1, int(round(len(idx) * rat)))
                            idx = rng.choice(idx, size=m_keep, replace=False)
                        keep_idx.append(idx)
                    keep_idx = np.sort(np.concatenate(keep_idx))
                    xu, yu = xu0[keep_idx], yu0[keep_idx]
                elif rat > 1.0:
                    xu, yu = xu0, yu0
                    keep_l = []
                    for cls in range(k):
                        idx = np.where(yl0 == cls)[0]
                        m_keep = max(1, int(round(len(idx) / rat)))
                        keep_l.append(rng.choice(idx, size=m_keep, replace=False))
                    keep_l = np.sort(np.concatenate(keep_l))
                    xl, yl = xl0[keep_l], yl0[keep_l]
                else:
                    xl, yl, xu, yu = xl0, yl0, xu0, yu0

                counts = np.bincount(np.concatenate([yl, yu]), minlength=c)
                p_km = ev.run_greedy_kmeans_gpu(xu, c, seed=0)
                p_ss = ev.run_sskm_gpu(xu, xl, yl, c, k, seed=0)
                p_cw = ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=ev.run_greedy_kmeans_gpu(xu, min(len(xu), 2 * c), seed=0), mode="cap_ward")["pred"]
                micro = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c), seed=0)
                p_mng_m = g.mng_groups(xl, yl, xu, k, c, micro, balanced=False, size_check=False, device=dev)["pred"]
                p_mng = g.mng_groups(xl, yl, xu, k, c, micro, balanced=False, size_check=True, device=dev)["pred"]
                for mname, pred in (("k-means", p_km), ("SSKM", p_ss), ("Cap-Ward", p_cw), ("MNG-", p_mng_m), ("MNG", p_mng)):
                    acc = eval_all_acc(metrics, yu, pred, k, c, counts)
                    rows.append({"dataset": ds_key, "ds_name": ds_name, "seed": seed, "ratio": rat, "method": mname, "All": round(acc, 3)})
        print(f"  done break-50/50 for {ds_name}", flush=True)

    with open(out_dir / "exp4_break_room.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    xidx = np.arange(len(ratios))
    xlabels = [f"{r:g}×" for r in ratios]
    for ax, (ds_key, ds_name) in zip(axes, datasets):
        ax.axvline(ratios.index(1.0), color="#888888", linestyle=":", linewidth=1.2)
        for mname in methods:
            ys = [float(np.mean([r["All"] for r in rows if r["dataset"] == ds_key and r["ratio"] == rat and r["method"] == mname])) for rat in ratios]
            lw = 2.3 if mname == "MNG" else 1.8
            ls = "--" if mname == "MNG-" else "-"
            ax.plot(xidx, ys, color=PALETTE[mname], linewidth=lw, linestyle=ls, marker="o", markersize=4.8, label=mname if ds_key == "in100" else None)
        ax.set_xticks(xidx)
        ax.set_xticklabels(xlabels, fontsize=9)
        ax.set_xlabel("True Known ratio in D_U vs D_L  (n_unlab_known / n_lab)", fontsize=9)
        ax.set_ylabel("D_U Class-Average All (%)", fontsize=9.5)
        ax.set_title(ds_name, fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.01), frameon=True, fontsize=9)
    fig.suptitle("Stress-Testing the 50/50 Room Assumption on D_U (BaCon, 3 seeds; 1× = standard protocol)", fontsize=11.8, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0.09, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig4_room_stress_test.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# EXP 5: Error Mechanism Breakdown (from all_scores.csv) + Runtime Benchmark
# =====================================================================
def run_exp5_errors_and_runtime(paths, ev, ebp, dev, out_dir: Path):
    print("\n=== EXP 5A: Error Mechanism Breakdown (from all_scores.csv) ===", flush=True)
    all_csv = Path(r"D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v14\report_mng\all_scores.csv")
    data = defaultdict(list)
    with open(all_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            host = r.get("features of") or r.get("arm")
            if host in ("BaCon", "SimGCD", "SelEx") and r["scorer"] in ("RAW+KM", "SSKM", "RAW+CW", "MNG-", "MNG"):
                data[(r["split"], r["set"], host, r["scorer"])].append(r)

    scorers = ("RAW+KM", "SSKM", "RAW+CW", "MNG-", "MNG")
    sc_label = {"RAW+KM": "k-means", "SSKM": "SSKM", "RAW+CW": "Cap-Ward", "MNG-": "MNG-", "MNG": "MNG"}
    metrics_cfg = [
        ("Few", "Tail All (Few ↑)", True),
        ("uFew", "Rare Novel (uFew ↑)", True),
        ("N->K", "Novel→Known (N→K ↓)", False),
        ("N->N'", "Novel Confuse (N→N' ↓)", False),
        ("starved", "Starved Classes (% ↓)", False),
    ]
    groups = [
        ("High-IR (D_U)", "D_U", ("in100", "c100ir100", "herb")),
        ("Fine-Grained (D_U)", "D_U", ("air", "cars", "cub")),
        ("High-IR (Test)", "Test", ("in100", "c100ir100")),
        ("Fine-Grained (Test)", "Test", ("air", "cars", "cub")),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(15.5, 3.8))
    x = np.arange(len(groups))
    w = 0.155
    err_rows = []
    for mi, (col, title, higher_better) in enumerate(metrics_cfg):
        ax = axes[mi]
        for si, sc in enumerate(scorers):
            vals = []
            for gname, sp, dss in groups:
                cell_means = []
                for ds in dss:
                    for h in ("BaCon", "SimGCD", "SelEx"):
                        rs = data.get((sp, ds, h, sc), [])
                        if rs:
                            cell_means.append(float(np.mean([float(r[col]) for r in rs])))
                v = float(np.mean(cell_means)) if cell_means else 0.0
                vals.append(v)
                err_rows.append({"group": gname, "metric": col, "method": sc_label[sc], "value": round(v, 2)})
            ax.bar(x + (si - 2) * w, vals, width=w, color=PALETTE[sc], edgecolor="white", linewidth=0.4, label=sc_label[sc] if mi == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels(["High-IR\n(D_U)", "FG\n(D_U)", "High-IR\n(Test)", "FG\n(Test)"], fontsize=7.8)
        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Percentage (%)", fontsize=9.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=9)
    fig.suptitle("Diagnostic Error & Tail Breakdown across 3 Plain Hosts (BaCon, SimGCD, SelEx)", fontsize=12, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0.09, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig5_error_mechanism.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    with open(out_dir / "exp5_error_mechanism.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=["group", "metric", "method", "value"])
        wr.writeheader()
        wr.writerows(err_rows)

    print("\n=== EXP 5B: Runtime Benchmark (wall-clock seconds, 1 clustering seed) ===", flush=True)
    rt_targets = [
        ("CUB (IR 10)", paths[("cub", "BaCon", 0)]),
        ("C100-LT (IR 100)", paths[("c100ir100", "BaCon", 0)]),
        ("IN100-LT (IR 213)", paths[("in100", "BaCon", 0)]),
        ("Herbarium 19 (IR 46)", paths[("herb", "BaCon, 200 epochs", 0)]),
    ]
    rt_rows = []
    for ds_name, pth in rt_targets:
        xl, yl, xu, yu, _, _, k, c, _ = load_npz(pth)
        # Warmup once on first dataset
        t0 = time.perf_counter()
        _ = ev.run_greedy_kmeans_gpu(xu, c, seed=0)
        t_km = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = ev.run_sskm_gpu(xu, xl, yl, c, k, seed=0)
        t_ss = time.perf_counter() - t0

        t0 = time.perf_counter()
        f2 = ev.run_greedy_kmeans_gpu(xu, min(len(xu), 2 * c), seed=0)
        _ = ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=f2, mode="cap_ward")
        t_cw = time.perf_counter() - t0

        t0 = time.perf_counter()
        f5 = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c), seed=0)
        t_micro = time.perf_counter() - t0
        t1 = time.perf_counter()
        _ = g.mng_groups(xl, yl, xu, k, c, f5, balanced=False, size_check=True, device=dev)
        t_graph = time.perf_counter() - t1
        t_mng = t_micro + t_graph

        print(f"  {ds_name:22s} (N={len(xu):5d}, C={c:3d}) | km={t_km:.2f}s | sskm={t_ss:.2f}s | cw={t_cw:.2f}s | mng={t_mng:.2f}s (5C-km={t_micro:.2f}s + graph={t_graph:.2f}s)", flush=True)
        rt_rows.append({
            "dataset": ds_name,
            "N_du": len(xu),
            "N_dl": len(xl),
            "C": c,
            "K": k,
            "kmeans_s": round(t_km, 3),
            "sskm_s": round(t_ss, 3),
            "cap_ward_s": round(t_cw, 3),
            "mng_total_s": round(t_mng, 3),
            "mng_5c_kmeans_s": round(t_micro, 3),
            "mng_graph_merge_s": round(t_graph, 3),
        })
    with open(out_dir / "exp5_runtime.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rt_rows[0].keys()))
        wr.writeheader()
        wr.writerows(rt_rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    ap.add_argument("--only-exp5", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": True})

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    import torch
    from sowf_a6000 import eval_suite as ev, ebward_plugin as ebp, metrics
    if a.device != "cpu":
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        if visible is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible
    dev = "cuda" if (a.device != "cpu" and torch.cuda.is_available()) else "cpu"
    print(f"Using device: {dev}", flush=True)

    paths = find_run_paths()
    t_all = time.time()
    if not a.only_exp5:
        run_exp1_rank_size(paths, ev, ebp, dev, out_dir)
        run_exp2_sensitivity(paths, ev, metrics, dev, out_dir)
        run_exp3_unknown_c(paths, ev, ebp, metrics, dev, out_dir)
        run_exp4_break_room(paths, ev, ebp, metrics, dev, out_dir)
    run_exp5_errors_and_runtime(paths, ev, ebp, dev, out_dir)
    print(f"\n[ALL 5 EXPERIMENTS DONE in {(time.time() - t_all)/60:.1f} min] -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
