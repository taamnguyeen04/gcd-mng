"""Score all downloaded E6B trajectory snapshots (ep 0, 1, 5, 10, 20, 50, 100)
with k-means, SSKM, CW-5C, AvgLink-5C, MNG-, MNG-2p, MNG-50/50 AND E6C geometry diagnostics
at EVERY single epoch, producing Table F2 and publication-ready trajectory figures!
"""
from __future__ import annotations

import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

CAMP_DIR = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\mng_validation_campaign")
RUNS_DIR = CAMP_DIR / "e6b_runs"
V14_DIR = Path(r"D:\gcd-hosts\gcd-mng\chung\v14")
WT_DIR = V14_DIR / "worktree_v8"
sys.path.insert(0, str(V14_DIR))
sys.path.insert(0, str(WT_DIR))
sys.path.insert(0, str(WT_DIR / "sowf_a6000"))
sys.path.insert(0, str(CAMP_DIR / "scripts"))

import mng_group as g
import run_part_b_revision as pb
import run_e1_e2_e4_e5_e6ac as camp
from sowf_a6000 import ebward_plugin as ebp, eval_suite as ev


def parse_run_dir(name: str):
    m = re.match(r"e6b_([a-z0-9]+)_s(\d+)_(bacon|simgcd)", name)
    return (m.group(1), m.group(3), int(m.group(2))) if m else None


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if not RUNS_DIR.is_dir():
        print(f"No {RUNS_DIR} yet.")
        return

    rows = []
    for rdir in sorted(RUNS_DIR.iterdir()):
        if not rdir.is_dir():
            continue
        parsed = parse_run_dir(rdir.name)
        if not parsed:
            continue
        ds, host, seed = parsed
        ep_files = []
        for f in sorted(rdir.glob("ep*_features.npz")):
            m = re.match(r"ep(\d+)_features\.npz", f.name)
            if m:
                ep_files.append((int(m.group(1)), f))
        fin_p = rdir / "final_features.npz"
        if fin_p.is_file():
            max_ep = 50 if ds == "herb" else 100
            if all(ep != max_ep for ep, _ in ep_files):
                ep_files.append((max_ep, fin_p))

        for ep, fp in sorted(ep_files):
            xl, yl, xu, yu, k, c, counts, xt, yt, lu, _ = camp.load_run_npz(fp)
            n = len(xu)
            kk = max(4, int(round(g.K_FACTOR * np.sqrt(n / c))))
            m_min = max(g.M_MIN, int(round(kk / g.M_DIV)))
            n_lab = np.bincount(yl, minlength=k).astype(np.float64)
            xa = np.vstack([xl, xu])

            p_km = ev.run_greedy_kmeans_gpu(xu, c, seed=0)
            p_ss = ev.run_sskm_gpu(xu, xl, yl, c, k, seed=0)
            micro = ev.run_greedy_kmeans_gpu(xu, min(n, g.MICRO * c), seed=0)
            p_cw5 = ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=micro, mode="cap_ward")["pred"]
            p_avg5, c_avg5 = pb.anchored_avg_linkage(xl, yl, xu, k, c, micro, g.ROOM[0] * n_lab + g.ROOM[1], m_min)

            mic = np.unique(micro, return_inverse=True)[1].reshape(-1)
            lab = np.concatenate([yl, k + mic])
            m = k + int(mic.max()) + 1
            sz0 = np.bincount(lab, minlength=m)
            tt0 = np.zeros((m, xu.shape[1]), np.float64); np.add.at(tt0, lab, xa)
            w, _, _ = camp.build_graph_w(xa, lab, m, kk, dev, "mutual", "jaccard")

            c_mngm, _, _, _ = camp.controlled_merge(w, sz0, tt0, k, c - k, m_min, n_lab, None, "full", True)
            p_mngm = (xu @ c_mngm.T).argmax(1)
            ratios = [int((p_mngm == a).sum()) / float(n_lab[a]) for a in range(k) if n_lab[a] >= 3]
            r_2p = float(np.clip(np.median(ratios) if ratios else 1.0, 0.1, 10.0))
            c_2p, _, _, _ = camp.controlled_merge(w, sz0, tt0, k, c - k, m_min, n_lab, g.ROOM[0] * r_2p * n_lab + g.ROOM[1], "full", True)
            p_2p = (xu @ c_2p.T).argmax(1)
            c_50, _, _, _ = camp.controlled_merge(w, sz0, tt0, k, c - k, m_min, n_lab, g.ROOM[0] * n_lab + g.ROOM[1], "full", True)
            p_50 = (xu @ c_50.T).argmax(1)

            m_head = camp.rich_eval(yu, lu.argmax(1), k, c, counts)["All"] if (lu is not None and ep > 0) else float("nan")
            m_km = camp.rich_eval(yu, p_km, k, c, counts)
            m_ss = camp.rich_eval(yu, p_ss, k, c, counts)
            m_cw5 = camp.rich_eval(yu, p_cw5, k, c, counts)
            m_avg5 = camp.rich_eval(yu, p_avg5, k, c, counts)
            m_mngm = camp.rich_eval(yu, p_mngm, k, c, counts)
            m_2p = camp.rich_eval(yu, p_2p, k, c, counts)
            m_50 = camp.rich_eval(yu, p_50, k, c, counts)
            m_2p_ind = camp.rich_eval(yt, (xt @ c_2p.T).argmax(1), k, c, np.ones(c, np.int64))["All"] if xt is not None else float("nan")
            geom = camp.geometry_diagnostics(xl, yl, xu, yu, k, c, counts, dev, k_nn=15)

            rows.append({
                "dataset": ds, "host": host, "seed": seed, "epoch": ep, "r_2p": round(r_2p, 3),
                "head_all": round(m_head, 2) if np.isfinite(m_head) else "",
                "km_all": round(m_km["All"], 2), "sskm_all": round(m_ss["All"], 2),
                "cw5_all": round(m_cw5["All"], 2), "avg5_all": round(m_avg5["All"], 2),
                "mngm_all": round(m_mngm["All"], 2), "mng50_all": round(m_50["All"], 2),
                "mng2p_all": round(m_2p["All"], 2), "mng2p_old": round(m_2p["Old"], 2),
                "mng2p_new": round(m_2p["New"], 2), "mng2p_ufew": round(m_2p["uFew"], 2),
                "mng2p_n2k": round(m_2p["N->K"], 2), "mng2p_frag": round(m_2p["head_frag"], 3),
                "mng2p_t2h": round(m_2p["t2h_macro"], 2),
                "mng2p_ind": round(m_2p_ind, 2) if np.isfinite(m_2p_ind) else "",
                **geom,
            })
            print(f"  [E6B] {ds:5s} {host:6s} s{seed} ep={ep:3d} | km={m_km['All']:.1f} avg5={m_avg5['All']:.1f} mng2p={m_2p['All']:.1f} kNN_new={geom['knn_pur_new']:.1f} compR={geom['DL_DU_comp_ratio']:.3f}", flush=True)

    camp.write_csv(CAMP_DIR / "data" / "e6b_trajectory_scores.csv", rows)

    # Plot trajectory figures if rows exist
    if rows:
        pairs = sorted({(r["dataset"], r["host"]) for r in rows})
        ncol = min(4, len(pairs)); nrow = (len(pairs) + ncol - 1) // ncol
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.1 * ncol, 3.2 * nrow), squeeze=False)
        for i, (ds, host) in enumerate(pairs):
            ax = axes[i // ncol][i % ncol]
            sub = [r for r in rows if r["dataset"] == ds and r["host"] == host]
            eps = sorted({int(r["epoch"]) for r in sub})
            for key, lbl, col, ls in [
                ("km_all", "k-means", "#D55E00", "--"),
                ("cw5_all", "CW-5C", "#E69F00", ":"),
                ("avg5_all", "AvgLink-5C", "#56B4E9", "-."),
                ("mngm_all", "MNG⁻", "#0072B2", "--"),
                ("mng2p_all", "MNG (Two-Pass)", "#009E73", "-"),
            ]:
                ys = [np.mean([float(x[key]) for x in sub if int(x["epoch"]) == ep]) for ep in eps]
                ax.plot(range(len(eps)), ys, color=col, linestyle=ls, marker="o", linewidth=1.8, markersize=4.5, label=lbl)
            ax.set_xticks(range(len(eps))); ax.set_xticklabels([str(e) for e in eps], fontsize=8.5)
            ax.set_title(f"{ds} / {host}", fontsize=10, fontweight="bold")
            ax.set_xlabel("Epoch", fontsize=9); ax.set_ylabel("D_U All (%)", fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.25)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        for j in range(len(pairs), nrow * ncol):
            axes[j // ncol][j % ncol].axis("off")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=9)
        fig.tight_layout(rect=[0, 0.08, 1, 1.0])
        fig.savefig(CAMP_DIR / "figures" / "figF2_e6b_trajectories.png", dpi=240, bbox_inches="tight", facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
