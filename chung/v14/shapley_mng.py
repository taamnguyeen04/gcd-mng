"""Exact Shapley attribution over the 3 core modules of MNG (2^3 = 8 coalitions).

Uses the exact same switches as ablate_mng.py (zero changes to mng_group.py or ablate_mng.py):
  M (Multi-Prototype) : micro = 5C centres (1) vs C centres (0)
  T (Tail-Aware ratio): rule  = "ratio" (1)    vs "links" (0)
  K (Pseudo K/N)      : anchors=True, limit=True (1) vs anchors=False, limit=False (0)

Coalition mapping vs ablate_mng.py:
  000 = empty       (C centres, links, no anchors)  [raw k-means also logged for sanity check]
  100 = {M}         (5C centres, links, no anchors)
  010 = {T}         (C centres, ratio, no anchors)
  001 = {K}         (C centres, links, anchors+room)
  110 = {M,T}       (= +multi in ablate_mng.py)
  101 = {M,K}       (= -ratio in ablate_mng.py)
  011 = {T,K}       (= -multi in ablate_mng.py)
  111 = {M,T,K}     (= +tail / Full MNG in ablate_mng.py)

Shapley formula for |N| = 3:
  phi_i = (1/3) [v({i}) - v(empty)]
        + (1/6) [v({i,j}) - v({j})]
        + (1/6) [v({i,k}) - v({k})]
        + (1/3) [v({i,j,k}) - v({j,k})]
Efficiency identity: phi_M + phi_T + phi_K == v(111) - v(000).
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

# Keep matplotlib headless and clean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import mng_group as g  # noqa: E402
import ablate_mng as am  # noqa: E402

COALITIONS = [
    ("000", 0, 0, 0),
    ("100", 1, 0, 0),
    ("010", 0, 1, 0),
    ("001", 0, 0, 1),
    ("110", 1, 1, 0),
    ("101", 1, 0, 1),
    ("011", 0, 1, 1),
    ("111", 1, 1, 1),
]
COLS = am.COLS  # ["All", "Old", "New", "Few", "uFew", "N->K", "N->N'", "starved", "micro All"]
PLAIN_HOSTS = ("BaCon", "SimGCD", "SelEx", "BaCon, 200 epochs", "SimGCD, 200 epochs")
DATASET_ORDER = ("in100", "c100ir100", "c100", "herb", "cars", "air", "cub")
SHARED_6 = ("in100", "c100ir100", "herb", "air", "cars", "cub")
SHARED_5_TEST = ("in100", "c100ir100", "air", "cars", "cub")
HIGH_IR = ("in100", "c100ir100", "herb")
FINE_GRAINED = ("air", "cars", "cub")
DS_LABEL = {
    "in100": "IN100-LT (IR 213)",
    "c100ir100": "C100-LT (IR 100)",
    "c100": "C100-LT (IR 50)*",
    "herb": "Herbarium 19 (IR 46)",
    "cars": "Cars (IR 10)",
    "air": "Aircraft (IR 10)",
    "cub": "CUB (IR 10)",
}
HOST_LABEL = {
    "BaCon": "BaCon",
    "SimGCD": "SimGCD",
    "SelEx": "SelEx",
    "BaCon, 200 epochs": "BaCon (200ep)",
    "SimGCD, 200 epochs": "SimGCD (200ep)",
}
# Colorblind-safe Okabe-Ito inspired palette
COLORS = {
    "M": "#0072B2",  # Multi-Prototype (blue)
    "T": "#E69F00",  # Tail-Aware ratio (amber/orange)
    "K": "#009E73",  # Pseudo Known/Novel (teal/green)
}
MOD_NAMES = {
    "M": "Multi-Prototype (5C)",
    "T": "Tail-Aware (ratio)",
    "K": "Pseudo K/N (anchors+room)",
}


def find_runs(abl_csv: Path, roots: list[Path]):
    """Match all plain-host runs from the 102-run ablation CSV to their final_features.npz."""
    import score_mng

    abl = {}
    with open(abl_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["features of"] in PLAIN_HOSTS:
                abl[r["run"]] = (r["set"], r["features of"], int(r["seed"]))

    hit = score_mng.find(roots, score_mng.registry())
    found = {v[0]: v[1] for v in hit.values() if v}

    missing = set(abl) - set(found)
    if missing:
        for root in roots:
            if not root.exists():
                continue
            for p in root.rglob("final_features.npz"):
                rn = p.parent.name
                if rn in missing:
                    found[rn] = p
                    missing.discard(rn)

    jobs = []
    for rn, (t, h, s) in abl.items():
        if rn in found:
            jobs.append((t, h, s, rn, found[rn]))
    host_rank = {h: i for i, h in enumerate(PLAIN_HOSTS)}
    jobs.sort(key=lambda j: (j[0] == "herb", DATASET_ORDER.index(j[0]), host_rank[j[1]], j[2]))
    return jobs, sorted(missing)


def compute_run(job, work: str, device: str, visible: str | None, threads: int):
    t, host, seed, name, path = job
    import torch

    torch.set_num_threads(threads)
    sys.path.insert(0, work)
    from report_v8 import score
    from score_mng import tiers
    from sowf_a6000 import eval_suite as ev, metrics

    if device != "cpu":
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        if visible is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = visible
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("No CUDA device visible")
    dev = str(ev._device())
    t0 = time.time()
    with np.load(path) as z:
        d = {n: z[n] for n in z.files if not n.startswith("logits")}
    yl, yu = d["y_lab"].astype(np.int64), d["y_du"].astype(np.int64)
    k, c = int(d["num_known"]), int(d["num_classes"])
    xl = g._l2(d["x_lab"].astype(np.float32))
    counts = np.bincount(np.concatenate([yl, yu]), minlength=c)
    todo = [("D_U", d["x_du"], yu)]
    if "x_test" in d and not (d["x_test"].shape == d["x_du"].shape and np.array_equal(d["y_test"], d["y_du"])):
        todo.append(("Test", d["x_test"], d["y_test"].astype(np.int64)))

    rows = []
    for split, x, y in todo:
        x = g._l2(x.astype(np.float32))
        bal = split == "Test"
        kk = max(4, int(round(g.K_FACTOR * np.sqrt(len(x) / c))))
        both = g._nearest(np.vstack([xl, x]), kk, dev)
        alone = g._nearest(x, kk, dev)
        got = defaultdict(list)
        for s in (0, 1, 2):
            one = ev.run_greedy_kmeans_gpu(x, c, seed=s)
            five = ev.run_greedy_kmeans_gpu(x, min(len(x), g.MICRO * c), seed=s)
            # Raw k-means sanity baseline
            p_km = np.asarray(one, np.int64)
            got["k-means"].append({**score(metrics, y, p_km, k, c, counts), **tiers(metrics, y, p_km, k, c, counts)})
            for code, m_on, t_on, k_on in COALITIONS:
                micro = five if m_on else one
                near = both if k_on else alone
                rule = "ratio" if t_on else "links"
                p = am.group(xl, yl, x, k, c, micro, near, bal, anchors=bool(k_on), limit=bool(k_on), rule=rule, shared=True)
                p = np.asarray(p, np.int64)
                got[code].append({**score(metrics, y, p, k, c, counts), **tiers(metrics, y, p, k, c, counts)})
        for code, vs in got.items():
            rows.append([t, host, seed, name, split, code] + [round(float(np.mean([v[q] for v in vs])), 4) for q in COLS])
    dt = time.time() - t0
    du_map = {r[5]: r[6] for r in rows if r[4] == "D_U"}
    print(
        f"[{dt:5.1f}s | {dev}] {t:9s} {host:18s} s{seed} ({name}) | "
        f"km={du_map['k-means']:.2f} 000={du_map['000']:.2f} 111={du_map['111']:.2f} "
        f"(d={du_map['111']-du_map['000']:+.2f})",
        flush=True,
    )
    return rows


def shapley_3(v: dict[str, float]) -> tuple[float, float, float]:
    """Exact Shapley values (phi_M, phi_T, phi_K) from dict mapping '000'..'111' -> float."""
    phi_m = (
        (v["100"] - v["000"]) / 3.0
        + (v["110"] - v["010"]) / 6.0
        + (v["101"] - v["001"]) / 6.0
        + (v["111"] - v["011"]) / 3.0
    )
    phi_t = (
        (v["010"] - v["000"]) / 3.0
        + (v["110"] - v["100"]) / 6.0
        + (v["011"] - v["001"]) / 6.0
        + (v["111"] - v["101"]) / 3.0
    )
    phi_k = (
        (v["001"] - v["000"]) / 3.0
        + (v["101"] - v["100"]) / 6.0
        + (v["011"] - v["010"]) / 6.0
        + (v["111"] - v["110"]) / 3.0
    )
    return phi_m, phi_t, phi_k


def draw_diverging_bars(ax, labels, vals_m, vals_t, vals_k, totals=None, title="", show_legend=False, xlabel="Shapley contribution to All accuracy (pp)"):
    """Draw clean horizontal diverging stacked bars around 0."""
    y = np.arange(len(labels))
    h = 0.62
    for i in range(len(labels)):
        pos_x, neg_x = 0.0, 0.0
        for key, arr in (("M", vals_m), ("T", vals_t), ("K", vals_k)):
            v = float(arr[i])
            if v >= 0:
                ax.barh(y[i], v, left=pos_x, height=h, color=COLORS[key], edgecolor="white", linewidth=0.6)
                pos_x += v
            else:
                ax.barh(y[i], v, left=neg_x, height=h, color=COLORS[key], edgecolor="white", linewidth=0.6)
                neg_x += v
        tot = float(vals_m[i] + vals_t[i] + vals_k[i]) if totals is None else float(totals[i])
        # Annotate total gain clearly on the right edge of positive side (or slightly past 0)
        x_txt = max(pos_x, 0.0)
        ax.text(x_txt + 0.25, y[i], f"{tot:+.1f}", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#222222")
        # Also mark net total diamond when negative pieces exist
        if neg_x < -0.05:
            ax.plot(tot, y[i], marker="D", markersize=4.5, color="#111111", zorder=5)

    ax.axvline(0, color="#333333", linewidth=1.0, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#888888")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
    # Add headroom on the right for text annotations
    xlim = ax.get_xlim()
    span = max(xlim[1] - xlim[0], 4.0)
    ax.set_xlim(xlim[0] - span * 0.04, xlim[1] + span * 0.16)
    if show_legend:
        handles = [Patch(facecolor=COLORS[k], edgecolor="white", label=MOD_NAMES[k]) for k in ("M", "T", "K")]
        handles.append(plt.Line2D([0], [0], marker="D", color="none", markerfacecolor="#111111", markersize=5, label="Net total Δ (if neg. part)"))
        ax.legend(handles=handles, frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.2, loc="lower right")


def figure_legend(fig, y_pos=0.01):
    handles = [Patch(facecolor=COLORS[k], edgecolor="white", label=MOD_NAMES[k]) for k in ("M", "T", "K")]
    handles.append(plt.Line2D([0], [0], marker="D", color="none", markerfacecolor="#111111", markersize=5.5, label="Net total Δ (when a module < 0)"))
    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(0.5, y_pos), frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.8)


def plot_all(shap_rows: list[dict], coal_rows: list[list], out_dir: Path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": True})

    # Index shap_rows by (split, set, host)
    by_sh = defaultdict(list)
    for r in shap_rows:
        by_sh[(r["split"], r["set"], r["host"])].append(r)

    def mean_sh(split, ds, host):
        vs = by_sh.get((split, ds, host), [])
        if not vs:
            return None
        return tuple(float(np.mean([x[k] for x in vs])) for k in ("phi_M", "phi_T", "phi_K", "delta", "v_000", "v_111"))

    # 1) Main 2-panel figures: D_U and Test
    for sp, sp_title in (("D_U", "D_U (Unlabelled Train Split)"), ("Test", "Test (Balanced Evaluation Split)")):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1.35, 1.0]})

        # Panel A: By Dataset (average over plain hosts; separate Herb 200ep on D_U)
        ds_entries = []
        for ds in ("in100", "c100ir100", "c100", "herb", "cars", "air", "cub"):
            hosts = ("BaCon", "SimGCD", "SelEx")
            ms = [mean_sh(sp, ds, h) for h in hosts]
            ms = [m for m in ms if m is not None]
            if ms:
                arr = np.mean([m[:3] for m in ms], axis=0)
                tag = f"{DS_LABEL[ds]}  [{len(ms)}h]"
                ds_entries.append((tag, arr[0], arr[1], arr[2]))
            if ds == "herb" and sp == "D_U":
                ms2 = [mean_sh(sp, ds, h) for h in ("BaCon, 200 epochs", "SimGCD, 200 epochs")]
                ms2 = [m for m in ms2 if m is not None]
                if ms2:
                    arr2 = np.mean([m[:3] for m in ms2], axis=0)
                    ds_entries.append(("Herbarium 19 (200ep)  [2h]", arr2[0], arr2[1], arr2[2]))

        draw_diverging_bars(
            ax1,
            [e[0] for e in ds_entries],
            [e[1] for e in ds_entries],
            [e[2] for e in ds_entries],
            [e[3] for e in ds_entries],
            title=f"(A) By Dataset — mean across plain hosts\n[{sp_title}]",
            show_legend=False,
        )
        # Subtle divider between High-IR and Fine-Grained
        n_high = sum(1 for e in ds_entries if any(k in e[0] for k in ("IN100", "C100", "Herbarium")))
        if 0 < n_high < len(ds_entries):
            ax1.axhline(n_high - 0.5, color="#555555", linestyle=":", linewidth=1.0)

        # Panel B: By Host (equal-weight mean over shared datasets where all 3 hosts exist!)
        shared_ds = SHARED_6 if sp == "D_U" else SHARED_5_TEST
        h_entries = []
        for h in ("BaCon", "SimGCD", "SelEx"):
            ms = [mean_sh(sp, ds, h) for ds in shared_ds]
            ms = [m for m in ms if m is not None]
            if ms:
                arr = np.mean([m[:3] for m in ms], axis=0)
                h_entries.append((f"{HOST_LABEL[h]}\n({len(ms)} shared sets)", arr[0], arr[1], arr[2]))
        if sp == "D_U":
            # Also show BaCon/SimGCD 200ep note on Herb? Keep Panel B apples-to-apples over 3 hosts!
            pass

        draw_diverging_bars(
            ax2,
            [e[0] for e in h_entries],
            [e[1] for e in h_entries],
            [e[2] for e in h_entries],
            [e[3] for e in h_entries],
            title=f"(B) By Host — mean over {len(shared_ds)} shared datasets\n[{sp_title}]",
            show_legend=False,
        )

        fig.suptitle(
            f"Exact Shapley Attribution of MNG Modules across all 2³ = 8 Coalitions — {sp}",
            fontsize=12.5,
            fontweight="bold",
            y=0.985,
        )
        figure_legend(fig, y_pos=0.055)
        fig.text(
            0.5,
            0.01,
            "Exact Shapley efficiency holds on every run: φ_M + φ_T + φ_K = v(MNG) − v(∅). "
            "*C100-LT (IR 50): BaCon (3 seeds) + SelEx (1 seed), no SimGCD; [Nh] = hosts averaged. "
            "Net Δ shown at bar end (diamond = net value when a module < 0).",
            ha="center",
            fontsize=7.9,
            color="#555555",
        )
        fig.tight_layout(rect=[0, 0.115, 1, 0.94])
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"shapley_mng_main_{sp}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # 2) Compact summary: High-IR vs Fine-Grained (D_U and Test side by side)
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.45), sharey=False)
    for ax, sp, sp_name in ((axes[0], "D_U", "D_U"), (axes[1], "Test", "Test")):
        entries = []
        groups = [("High-IR", ("in100", "c100ir100", "herb") if sp == "D_U" else ("in100", "c100ir100")),
                  ("Fine-Grained", ("air", "cars", "cub"))]
        for gname, dss in groups:
            for h in ("BaCon", "SimGCD", "SelEx"):
                ms = [mean_sh(sp, ds, h) for ds in dss]
                ms = [m for m in ms if m is not None]
                if ms:
                    arr = np.mean([m[:3] for m in ms], axis=0)
                    entries.append((f"{gname} | {h}", arr[0], arr[1], arr[2]))
        draw_diverging_bars(
            ax,
            [e[0] for e in entries],
            [e[1] for e in entries],
            [e[2] for e in entries],
            [e[3] for e in entries],
            title=f"{sp_name}: High-IR vs Fine-Grained",
            show_legend=False,
        )
        ax.axhline(2.5, color="#555555", linestyle=":", linewidth=1.0)
    figure_legend(fig, y_pos=0.015)
    fig.suptitle("MNG Module Shapley Attribution: High-Imbalance vs Fine-Grained (Class-Avg All)", fontsize=12, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0.085, 1, 0.935])
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"shapley_mng_highir_vs_fg.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3) Appendix grid: full Dataset x Host matrix for D_U and Test
    for sp in ("D_U", "Test"):
        dss = [ds for ds in ("in100", "c100ir100", "c100", "herb", "cars", "air", "cub") if not (sp == "Test" and ds == "herb")]
        hosts = ["BaCon", "SimGCD", "SelEx"] + (["BaCon, 200 epochs", "SimGCD, 200 epochs"] if sp == "D_U" else [])
        fig, axes = plt.subplots(len(dss), len(hosts), figsize=(3.1 * len(hosts), 1.9 * len(dss)), sharex=True)
        # Global x-limit for fair visual comparison across all cells
        all_pos, all_neg = [0.0], [0.0]
        for ds in dss:
            for h in hosts:
                m = mean_sh(sp, ds, h)
                if m is not None:
                    pos = sum(max(0.0, v) for v in m[:3])
                    neg = sum(min(0.0, v) for v in m[:3])
                    all_pos.append(pos)
                    all_neg.append(neg)
        xmin = min(all_neg) - 1.0
        xmax = max(all_pos) + 4.5

        for ri, ds in enumerate(dss):
            for ci, h in enumerate(hosts):
                ax = axes[ri, ci]
                m = mean_sh(sp, ds, h)
                if m is None:
                    ax.axis("off")
                    if ri == 0:
                        ax.set_title(HOST_LABEL[h], fontsize=9.5, fontweight="bold")
                    continue
                pos_x, neg_x = 0.0, 0.0
                for key, val in zip(("M", "T", "K"), m[:3]):
                    if val >= 0:
                        ax.barh(0, val, left=pos_x, height=0.55, color=COLORS[key], edgecolor="white", linewidth=0.5)
                        pos_x += val
                    else:
                        ax.barh(0, val, left=neg_x, height=0.55, color=COLORS[key], edgecolor="white", linewidth=0.5)
                        neg_x += val
                ax.axvline(0, color="#333333", linewidth=0.8)
                ax.text(max(pos_x, 0.0) + 0.35, 0, f"{m[3]:+.1f}", va="center", ha="left", fontsize=8, fontweight="bold")
                ax.text(
                    0.5,
                    0.06,
                    f"M:{m[0]:+.1f}  T:{m[1]:+.1f}  K:{m[2]:+.1f}",
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    color="#444444",
                )
                ax.set_xlim(xmin, xmax)
                ax.set_ylim(-0.65, 0.6)
                ax.set_yticks([])
                ax.grid(axis="x", linestyle="--", alpha=0.3)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                if ri == 0:
                    ax.set_title(HOST_LABEL[h], fontsize=9.5, fontweight="bold", pad=6)
                if ci == 0:
                    ax.set_ylabel(DS_LABEL[ds], fontsize=8.5, fontweight="bold", rotation=0, ha="right", va="center", labelpad=8)
                if ri == len(dss) - 1:
                    ax.tick_params(axis="x", labelsize=7.5)
        handles = [Patch(facecolor=COLORS[k], edgecolor="white", label=MOD_NAMES[k]) for k in ("M", "T", "K")]
        fig.legend(handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.995), frameon=True, fontsize=9)
        fig.suptitle(f"Appendix — Per-(Dataset × Host) Exact Shapley Attribution ({sp}, Class-Avg All, pp)", fontsize=12, fontweight="bold", y=1.03)
        fig.tight_layout(rect=[0, 0, 1, 0.965])
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"shapley_mng_grid_{sp}.{ext}", dpi=260, bbox_inches="tight")
        plt.close(fig)

    # 4) Coalition gain heatmap (v(S) - v(000)) averaged over 6 shared datasets (D_U) and 5 shared (Test)
    coal_map = defaultdict(list)
    for r in coal_rows:
        # r = [set, host, seed, run, split, code, All, ...]
        if r[1] in ("BaCon", "SimGCD", "SelEx"):
            coal_map[(r[4], r[0], r[1], int(r[2]), r[5])] = float(r[6])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    c_labels = {
        "000": "∅ (0,0,0)",
        "100": "{M} (1,0,0)",
        "010": "{T} (0,1,0)",
        "001": "{K} (0,0,1)",
        "110": "{M,T} (+multi)",
        "101": "{M,K} (-ratio)",
        "011": "{T,K} (-multi)",
        "111": "{M,T,K} (MNG)",
    }
    codes = [c[0] for c in COALITIONS]
    for ax, sp, dss in ((axes[0], "D_U", SHARED_6), (axes[1], "Test", SHARED_5_TEST)):
        mat = np.zeros((3, len(codes)))
        for hi, h in enumerate(("BaCon", "SimGCD", "SelEx")):
            for ci, code in enumerate(codes):
                ds_gains = []
                for ds in dss:
                    gains = []
                    for s in range(6):
                        if (sp, ds, h, s, code) in coal_map and (sp, ds, h, s, "000") in coal_map:
                            gains.append(coal_map[(sp, ds, h, s, code)] - coal_map[(sp, ds, h, s, "000")])
                    if gains:
                        ds_gains.append(float(np.mean(gains)))
                mat[hi, ci] = float(np.mean(ds_gains)) if ds_gains else np.nan
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-2.0, vmax=14.0, aspect="auto")
        ax.set_xticks(np.arange(len(codes)))
        ax.set_xticklabels([c_labels[c] for c in codes], rotation=35, ha="right", fontsize=8)
        ax.set_yticks(np.arange(3))
        ax.set_yticklabels(["BaCon", "SimGCD", "SelEx"], fontsize=9, fontweight="bold")
        for hi in range(3):
            for ci in range(len(codes)):
                val = mat[hi, ci]
                if not np.isnan(val):
                    ax.text(ci, hi, f"{val:+.1f}", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#111111")
        ax.set_title(f"{sp}: mean v(S) − v(∅) across {len(dss)} shared sets", fontsize=10, fontweight="bold")
    cax = fig.add_axes([0.905, 0.24, 0.018, 0.62])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Gain vs ∅ (pp, All)", fontsize=9)
    fig.suptitle("All 2³ = 8 MNG Coalitions: Gain Over Empty Coalition ∅ (Plain Hosts)", fontsize=11.8, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.075, right=0.885, bottom=0.24, top=0.86, wspace=0.18)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"shapley_mng_coalitions_heatmap.{ext}", dpi=260, bbox_inches="tight")
    plt.close(fig)


def write_summary_md(shap_rows: list[dict], coal_rows: list[list], out_dir: Path, max_eff_err: float, max_km_diff: float, missing: list[str]):
    by_sh = defaultdict(list)
    for r in shap_rows:
        by_sh[(r["split"], r["set"], r["host"])].append(r)

    def mrow(split, ds, host):
        vs = by_sh.get((split, ds, host), [])
        if not vs:
            return None
        return len(vs), *[float(np.mean([x[k] for x in vs])) for k in ("v_000", "v_111", "delta", "phi_M", "phi_T", "phi_K")]

    lines = [
        "# Phân tích Shapley Attribution cho 3 module cốt lõi của MNG (đủ 2³ = 8 tổ hợp)",
        "",
        "Chạy trực tiếp trên đặc trưng `final_features.npz` đã lưu (không train lại), dùng đúng `ablate_mng.group()` và `mng_group.py` (không sửa thuật toán), trung bình 3 clustering seed (`0, 1, 2`).",
        "",
        "## Định nghĩa 3 module (`(M, T, K)`)",
        "- **`M` — Multi-Prototype:** `5C` micro-prototypes (`1`) vs `C` prototypes (`0`).",
        "- **`T` — Tail-Aware (ratio):** ghép theo `link(a,b) / min(vol(a), vol(b))` (`1`) vs số liên kết thô `links` (`0`).",
        "- **`K` — Pseudo Known/Novel (anchors + room):** giữ neo nhãn `D_L` + giới hạn phòng `1.5×expected+5` (`1`) vs không dùng neo (`0`).",
        "",
        f"- **Kiểm tra hiệu quả Shapley (`max |φ_M + φ_T + φ_K - (v(111)-v(000))|`):** `{max_eff_err:.6f}` (chính xác tuyệt đối).",
        f"- **So sánh `v(000)` với `k-means` gốc (`max |v(000) - k-means|`):** `{max_km_diff:.4f}` pp.",
    ]
    if missing:
        lines.append(f"- **Lượt thiếu `.npz` cục bộ (bỏ qua):** `{', '.join(missing)}`.")
    lines.append("")

    for sp, dss in (("D_U", SHARED_6), ("Test", SHARED_5_TEST)):
        lines += [f"## Tóm tắt theo Host — `{sp}` (TB đều qua {len(dss)} tập chung có đủ 3 host)", "", "| Host | Tập | φ_M (Multi) | φ_T (Tail) | φ_K (K/N) | Tổng Δ = MNG−∅ |", "|---|---:|---:|---:|---:|---:|"]
        for h in ("BaCon", "SimGCD", "SelEx"):
            ms = [mrow(sp, ds, h) for ds in dss]
            ms = [m for m in ms if m is not None]
            if ms:
                d = np.mean([m[3:] for m in ms], axis=0)
                lines.append(f"| {h} | {len(ms)} | {d[1]:+.2f} | {d[2]:+.2f} | {d[3]:+.2f} | {d[0]:+.2f} |")
        lines.append("")

    for sp in ("D_U", "Test"):
        lines += [f"## Chi tiết từng (Dataset × Host) — `{sp}`", "", "| Dataset | Host | Runs | ∅ | MNG | Δ | φ_M | φ_T | φ_K |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for ds in DATASET_ORDER:
            for h in PLAIN_HOSTS:
                m = mrow(sp, ds, h)
                if m is None:
                    continue
                n, v0, v1, dl, pm, pt, pk = m
                lines.append(f"| {DS_LABEL[ds]} | {HOST_LABEL[h]} | {n} | {v0:.2f} | {v1:.2f} | {dl:+.2f} | {pm:+.2f} | {pt:+.2f} | {pk:+.2f} |")
        lines.append("")

    lines += [
        "## Danh sách hình ảnh đã xuất",
        "- `shapley_mng_main_DU.png` / `.pdf`: Hình chính `D_U` (2 panel: theo Dataset & theo Host).",
        "- `shapley_mng_main_Test.png` / `.pdf`: Hình chính `Test` (2 panel: theo Dataset & theo Host).",
        "- `shapley_mng_highir_vs_fg.png` / `.pdf`: So sánh gọn High-IR vs Fine-Grained (`D_U` & `Test`).",
        "- `shapley_mng_grid_DU.png` / `.pdf`: Phụ lục đầy đủ mọi cặp Dataset × Host (`D_U`).",
        "- `shapley_mng_grid_Test.png` / `.pdf`: Phụ lục đầy đủ mọi cặp Dataset × Host (`Test`).",
        "- `shapley_mng_coalitions_heatmap.png` / `.pdf`: Heatmap mức tăng `v(S) - v(∅)` của cả 8 tổ hợp.",
    ]
    (out_dir / "SHAPLEY_SUMMARY_VI.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", default=r"D:\gcd-hosts\Ke_hoach_y_tuong_1_2;D:\gcd-hosts\research_redesign\evidence")
    p.add_argument("--abl-csv", default=r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\report_ablation2_full_3host\ablation_scores.csv")
    p.add_argument("--work", default=str(HERE / "worktree_v8"))
    p.add_argument("--out", default=r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\shapley")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--only", default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    a = p.parse_args()

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    coal_csv = out_dir / "coalitions_8_scores.csv"
    header = ["set", "features of", "seed", "run", "split", "code"] + COLS

    coal_rows = []
    if (a.resume or a.plot_only) and coal_csv.is_file():
        with open(coal_csv, newline="", encoding="utf-8-sig") as f:
            coal_rows = list(csv.reader(f))[1:]

    missing = []
    if not a.plot_only:
        roots = [Path(r.strip()) for r in a.roots.split(";") if r.strip()]
        jobs, missing = find_runs(Path(a.abl_csv), roots)
        done = {r[3] for r in coal_rows}
        todo = [j for j in jobs if j[3] not in done and a.only in j[3]]
        print(f"Found {len(jobs)} plain-host runs ({len(todo)} to run, missing={len(missing)}: {missing})", flush=True)
        threads = max(1, (os.cpu_count() or 4))
        for j in todo:
            new = compute_run(j, str(Path(a.work).resolve()), a.device, visible, threads)
            coal_rows.extend([[str(v) for v in r] for r in new])
            with open(coal_csv, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerows([header] + coal_rows)

    # Compute exact Shapley values per (run, split)
    grouped = defaultdict(dict)
    km_map = {}
    for r in coal_rows:
        key = (r[0], r[1], int(r[2]), r[3], r[4])
        if r[5] == "k-means":
            km_map[key] = float(r[6])
        else:
            grouped[key][r[5]] = float(r[6])

    shap_rows = []
    max_eff_err = 0.0
    max_km_diff = 0.0
    for (ds, host, seed, run, split), v in sorted(grouped.items()):
        if not all(c[0] in v for c in COALITIONS):
            continue
        pm, pt, pk = shapley_3(v)
        delta = v["111"] - v["000"]
        eff_err = abs((pm + pt + pk) - delta)
        max_eff_err = max(max_eff_err, eff_err)
        km = km_map.get((ds, host, seed, run, split), v["000"])
        max_km_diff = max(max_km_diff, abs(v["000"] - km))
        shap_rows.append(
            {
                "set": ds,
                "host": host,
                "seed": seed,
                "run": run,
                "split": split,
                "k_means": round(km, 4),
                "v_000": round(v["000"], 4),
                "v_111": round(v["111"], 4),
                "delta": round(delta, 4),
                "phi_M": round(pm, 4),
                "phi_T": round(pt, 4),
                "phi_K": round(pk, 4),
                "eff_err": round(eff_err, 8),
            }
        )

    shap_csv = out_dir / "shapley_runs.csv"
    if shap_rows:
        with open(shap_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(shap_rows[0].keys()))
            w.writeheader()
            w.writerows(shap_rows)

    # Summary CSV per (split, set, host)
    by_sh = defaultdict(list)
    for r in shap_rows:
        by_sh[(r["split"], r["set"], r["host"])].append(r)
    sum_rows = []
    for (sp, ds, h), vs in sorted(by_sh.items()):
        sum_rows.append(
            {
                "split": sp,
                "set": ds,
                "host": h,
                "n_runs": len(vs),
                "k_means_mean": round(float(np.mean([x["k_means"] for x in vs])), 3),
                "v_000_mean": round(float(np.mean([x["v_000"] for x in vs])), 3),
                "v_111_mean": round(float(np.mean([x["v_111"] for x in vs])), 3),
                "delta_mean": round(float(np.mean([x["delta"] for x in vs])), 3),
                "phi_M_mean": round(float(np.mean([x["phi_M"] for x in vs])), 3),
                "phi_T_mean": round(float(np.mean([x["phi_T"] for x in vs])), 3),
                "phi_K_mean": round(float(np.mean([x["phi_K"] for x in vs])), 3),
            }
        )
    if sum_rows:
        with open(out_dir / "shapley_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
            w.writeheader()
            w.writerows(sum_rows)

    # Compare 4 overlapping coalitions vs ablation_scores.csv
    if Path(a.abl_csv).is_file():
        old = {}
        with open(a.abl_csv, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                old[(r["run"], r["split"], r["way"])] = float(r["All"])
        cmap = {"110": "+multi", "101": "-ratio", "011": "-multi", "111": "+tail"}
        gaps = []
        for (ds, host, seed, run, split), v in grouped.items():
            for code, wname in cmap.items():
                if code in v and (run, split, wname) in old:
                    gaps.append((abs(v[code] - old[(run, split, wname)]), run, split, code, wname))
        if gaps:
            mx = max(gaps)
            print(f"[CHECK vs ablation_scores.csv] n={len(gaps)} matched | mean_diff={np.mean([x[0] for x in gaps]):.4f} | max_diff={mx[0]:.4f} ({mx[1]}, {mx[2]}, {mx[3]}/{mx[4]})", flush=True)

    print(f"[CHECK] runs_scored={len(shap_rows)} | max_eff_err={max_eff_err:.8f} | max_|v000-km|={max_km_diff:.4f}", flush=True)
    plot_all(shap_rows, coal_rows, out_dir)
    write_summary_md(shap_rows, coal_rows, out_dir, max_eff_err, max_km_diff, missing)
    print(f"[DONE] wrote CSVs, figures (PNG+PDF), and SHAPLEY_SUMMARY_VI.md to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
