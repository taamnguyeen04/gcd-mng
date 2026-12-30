"""Generate complete tables.md, figures/, and claim_evidence_matrix.md strictly from REAL executed CSV outputs
in mng_validation_campaign/data/ (never fabricates or interpolates TBD values!).
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CAMP_DIR = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\mng_validation_campaign")
DATA_DIR = CAMP_DIR / "data"
FIG_DIR = CAMP_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(name: str) -> list[dict]:
    p = DATA_DIR / name
    if not p.is_file():
        return []
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def mean_std(vals):
    arr = [float(v) for v in vals if v not in ("", None) and np.isfinite(float(v))]
    if not arr:
        return None, None, 0
    return float(np.mean(arr)), (float(np.std(arr, ddof=1)) if len(arr) > 1 else None), len(arr)


def fmt_ms(vals, dec=1):
    m, sd, n = mean_std(vals)
    if m is None:
        return "—"
    return f"{m:.{dec}f}±{sd:.{dec}f}" if sd is not None else f"{m:.{dec}f}"


def build_all():
    md = ["# MNG Controlled Validation Campaign — Complete Tables (Auto-Generated from Raw Outputs)\n"]

    # =========================================================================
    # TABLE A: E1 Uniform Effect Diagnosis
    # =========================================================================
    e1 = load_csv("e1_uniform_effect.csv")
    if e1:
        md.append("## Table A — E1 Direct Uniform Effect Failure-Mode Diagnosis\n")
        by_dh = defaultdict(lambda: defaultdict(list))
        for r in e1:
            by_dh[(r["dataset"], r["host"])][r["method"]].append(r)
        methods = ["k-means", "SSKM", "CW-5C", "AvgLink-5C", "MNG-", "MNG-50/50", "MNG-2p"]
        for (ds, host) in sorted(by_dh.keys()):
            md.append(f"### {ds} / {host}\n")
            md.append("| Method | Log-MAE ↓ | Head Frag ↓ | c90 ↓ | Tail→Head (mac) ↓ | Tail→Head (mic) ↓ | Macro Pur ↑ | Head Acc ↑ | Tail Acc ↑ | uFew ↑ | N→K ↓ | All ↑ |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for m in methods:
                rs = by_dh[(ds, host)].get(m, [])
                if not rs:
                    continue
                md.append(
                    f"| {m} | {fmt_ms([x['log_mae'] for x in rs], 3)} | {fmt_ms([x['head_frag'] for x in rs], 3)} | "
                    f"{fmt_ms([x['head_c90'] for x in rs], 2)} | {fmt_ms([x['t2h_macro'] for x in rs])} | "
                    f"{fmt_ms([x['t2h_micro'] for x in rs])} | {fmt_ms([x['purity_macro'] for x in rs])} | "
                    f"{fmt_ms([x['Head'] for x in rs])} | {fmt_ms([x['Tail'] for x in rs])} | "
                    f"{fmt_ms([x['uFew'] for x in rs])} | {fmt_ms([x['N->K'] for x in rs])} | {fmt_ms([x['All'] for x in rs])} |"
                )
            md.append("")

        # Fig A: Sorted cluster size distribution on IN100/C100/Herb s0 BaCon
        preds_avail = [
            ("IN100-LT (IR 213, BaCon s0)", CAMP_DIR / "predictions" / "e1_in100_BaCon_s0.npz"),
            ("C100-LT (IR 100, BaCon s0)", CAMP_DIR / "predictions" / "e1_c100ir100_BaCon_s0.npz"),
            ("Herbarium 19 (IR 46, BaCon 200ep s0)", CAMP_DIR / "predictions" / "e1_herb_BaCon_200_epochs_s0.npz"),
        ]
        preds_avail = [(t, p) for t, p in preds_avail if p.is_file()]
        if preds_avail:
            fig, axes = plt.subplots(1, len(preds_avail), figsize=(5.2 * len(preds_avail), 3.9))
            if len(preds_avail) == 1:
                axes = [axes]
            for ax, (title, p) in zip(axes, preds_avail):
                z = np.load(p)
                c = int(z["c"]); yu = z["y_true"]
                gt = np.sort(np.bincount(yu, minlength=c))[::-1]
                ranks = np.arange(1, c + 1)
                ax.plot(ranks, gt, "k-", linewidth=2.2, label="Ground Truth")
                for key, lbl, col, ls in [
                    ("p_km", "k-means", "#D55E00", "--"),
                    ("p_ss", "SSKM", "#CC79A7", "-."),
                    ("p_cw5", "CW-5C", "#E69F00", ":"),
                    ("p_avg5", "AvgLink-5C", "#56B4E9", "-."),
                    ("p_mng_2p", "MNG (Two-Pass)", "#009E73", "-"),
                ]:
                    pr = np.sort(np.bincount(np.unique(z[key], return_inverse=True)[1], minlength=c)[:c])[::-1]
                    ax.plot(ranks, np.maximum(pr, 0.5), color=col, linestyle=ls, linewidth=1.7, label=lbl)
                ax.set_yscale("log")
                ax.set_title(title, fontsize=11, fontweight="bold")
                ax.set_xlabel("Cluster rank (largest → smallest)", fontsize=10)
                ax.set_ylabel("Images per cluster (log)", fontsize=10)
                ax.grid(True, linestyle="--", alpha=0.25)
                ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=9.5)
            fig.tight_layout(rect=[0, 0.10, 1, 1.0])
            fig.savefig(FIG_DIR / "figA_e1_sorted_sizes.png", dpi=250, bbox_inches="tight", facecolor="white")
            plt.close(fig)

    # =========================================================================
    # TABLE B: E2 Controlled Graph / Linkage Ablation (G0..G7 + Paired Contrasts)
    # =========================================================================
    e2 = load_csv("e2_graph_ablation.csv")
    if e2:
        md.append("\n## Table B — E2 Controlled Graph / Linkage Ablation (G0–G7, mean across all dataset×host×seed)\n")
        by_id = defaultdict(list)
        by_cell = defaultdict(dict)
        for r in e2:
            by_id[r["id"]].append(r)
            by_cell[(r["dataset"], r["host"], r["seed"])][r["id"]] = float(r["All"])
        md.append("| ID | Graph | Weight | Score | All ↑ | Old ↑ | New ↑ | Head ↑ | Tail ↑ | uFew ↑ | N→K ↓ | Edges | Fallback | Time (s) |")
        md.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for gid in ["G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7"]:
            rs = by_id.get(gid, [])
            if not rs:
                continue
            r0 = rs[0]
            edges = fmt_ms([x["graph_edges"] for x in rs if x["graph_edges"] != "N/A"], 0)
            fb = fmt_ms([x["fallback_merges"] for x in rs if x["fallback_merges"] != "N/A"], 1)
            md.append(
                f"| {gid} | {r0['graph']} | {r0['weight']} | {r0['score']} | "
                f"{fmt_ms([x['All'] for x in rs])} | {fmt_ms([x['Old'] for x in rs])} | {fmt_ms([x['New'] for x in rs])} | "
                f"{fmt_ms([x['Head'] for x in rs])} | {fmt_ms([x['Tail'] for x in rs])} | {fmt_ms([x['uFew'] for x in rs])} | "
                f"{fmt_ms([x['N->K'] for x in rs])} | {edges} | {fb} | {fmt_ms([x['runtime_s'] for x in rs], 2)} |"
            )
        md.append("\n### Paired Contrasts (E2, Δ All pp across exact same micro-prototypes & seeds)\n")
        md.append("| Contrast | Meaning | Mean Δ (pp) | Wins | Min | Max |")
        md.append("|---|---|---:|---:|---:|---:|")
        for a, b, desc in [
            ("G2", "G1", "Mutuality under raw score"),
            ("G4", "G3", "Mutuality under Vol-Norm (unit)"),
            ("G6", "G5", "Mutuality under Vol-Norm (Jaccard)"),
            ("G3", "G1", "Vol-Norm on ordinary k-NN (unit)"),
            ("G4", "G2", "Vol-Norm on mutual k-NN (unit)"),
            ("G6", "G7", "Vol-Norm on mutual k-NN (Jaccard)"),
            ("G6", "G4", "Jaccard vs unit weight (mutual Vol-Norm)"),
            ("G6", "G0", "Full MNG vs AvgLink-5C cosine"),
        ]:
            diffs = [d[a] - d[b] for d in by_cell.values() if a in d and b in d]
            if diffs:
                wins = sum(1 for x in diffs if x > 0)
                md.append(f"| {a} − {b} | {desc} | **{np.mean(diffs):+.2f}** | {wins}/{len(diffs)} | {np.min(diffs):+.2f} | {np.max(diffs):+.2f} |")

    # =========================================================================
    # TABLE C: E3 Controlled IR Sweep
    # =========================================================================
    e3 = load_csv("e3_controlled_ir_sweep.csv")
    if e3:
        md.append("\n## Table C — E3 Same-Dataset, Same-Checkpoint Controlled IR Sweep\n")
        by_pir = defaultdict(lambda: defaultdict(list))
        for r in e3:
            by_pir[(r["pool"], int(r["target_ir"]))][r["method"]].append(r)
        for pool in sorted({r["pool"] for r in e3}):
            md.append(f"### Pool: {pool}\n")
            md.append("| IR | Real IR | N | k-m | SSKM | CW-5C | Avg-5C | V0 Raw(off) | V1 Ext(off) | MNG⁻(off) | MNG-2p | MNG(50/50) | Δ(MNG⁻ vs best) |")
            md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for ir in sorted({int(r["target_ir"]) for r in e3 if r["pool"] == pool}):
                d = by_pir[(pool, ir)]
                real_ir = np.mean([float(x["realized_ir"]) for x in d["k-means"]])
                n_du = int(np.mean([float(x["N_du"]) for x in d["k-means"]]))
                bests = [np.mean([float(x["All"]) for x in d[m]]) for m in ("k-means", "SSKM", "CW-5C", "AvgLink-5C") if m in d]
                mngm = np.mean([float(x["All"]) for x in d["MNG-_full_noroom"]])
                md.append(
                    f"| {ir} | {real_ir:.1f} | {n_du} | "
                    + " | ".join(fmt_ms([x["All"] for x in d.get(m, [])]) for m in ("k-means", "SSKM", "CW-5C", "AvgLink-5C", "V0_raw_noroom", "V1_ext_noroom", "MNG-_full_noroom", "MNG-2p", "MNG-50/50"))
                    + f" | **{mngm - max(bests):+.2f}** |"
                )
            md.append("")

        # Fig C: Accuracy & Gain vs Realized IR
        pools = sorted({r["pool"] for r in e3})
        fig, axes = plt.subplots(1, len(pools), figsize=(4.6 * len(pools), 3.7))
        if len(pools) == 1:
            axes = [axes]
        for ax, pool in zip(axes, pools):
            irs = sorted({int(r["target_ir"]) for r in e3 if r["pool"] == pool})
            for m, lbl, col, ls, mk in [
                ("k-means", "k-means", "#D55E00", "--", "o"),
                ("CW-5C", "CW-5C", "#E69F00", ":", "^"),
                ("AvgLink-5C", "AvgLink-5C", "#56B4E9", "-.", "s"),
                ("V0_raw_noroom", "Raw (no room)", "#999999", "--", "x"),
                ("MNG-_full_noroom", "MNG⁻ (no room)", "#0072B2", "-", "D"),
                ("MNG-2p", "MNG (Two-Pass)", "#009E73", "-", "o"),
            ]:
                ys = [np.mean([float(x["All"]) for x in by_pir[(pool, ir)][m]]) for ir in irs]
                ax.plot(range(len(irs)), ys, color=col, linestyle=ls, marker=mk, linewidth=2.0, label=lbl)
            ax.set_xticks(range(len(irs))); ax.set_xticklabels([str(x) for x in irs])
            ax.set_xlabel("Target Imbalance Ratio (IR)", fontsize=10)
            ax.set_ylabel("D_U Class-Avg All (%)", fontsize=10)
            ax.set_title(pool, fontsize=11, fontweight="bold")
            ax.grid(True, linestyle="--", alpha=0.25)
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=9.2)
        fig.tight_layout(rect=[0, 0.11, 1, 1.0])
        fig.savefig(FIG_DIR / "figC_e3_ir_sweep.png", dpi=250, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    # =========================================================================
    # TABLE D: E4 Direct Volume-Mechanism Ablation (3x2)
    # =========================================================================
    e4 = load_csv("e4_volume_ablation.csv")
    if e4:
        md.append("\n## Table D — E4 Direct Volume-Mechanism Ablation (3×2, mean across 6 dataset×host × 3 seeds)\n")
        by_vr = defaultdict(list)
        for r in e4:
            by_vr[(r["vol_mode"], r["room"])].append(r)
        md.append("| Volume | Room | All ↑ | Old ↑ | New ↑ | Head ↑ | Med ↑ | Tail ↑ | uFew ↑ | Tail→Head ↓ | Head Frag ↓ | N→K ↓ | Ev Tail→Head ↓ | Samp Tail→Head ↓ |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for rm in ("off", "on"):
            for vm in ("raw", "external", "full"):
                rs = by_vr[(vm, rm)]
                rs0 = [x for x in rs if int(x["seed"]) == 0]
                md.append(
                    f"| {vm} | {rm} | {fmt_ms([x['All'] for x in rs])} | {fmt_ms([x['Old'] for x in rs])} | {fmt_ms([x['New'] for x in rs])} | "
                    f"{fmt_ms([x['Head'] for x in rs])} | {fmt_ms([x['Med'] for x in rs])} | {fmt_ms([x['Tail'] for x in rs])} | "
                    f"{fmt_ms([x['uFew'] for x in rs])} | {fmt_ms([x['t2h_macro'] for x in rs])} | {fmt_ms([x['head_frag'] for x in rs], 3)} | "
                    f"{fmt_ms([x['N->K'] for x in rs])} | {fmt_ms([x['ev_tail_to_head'] for x in rs0], 1)} | {fmt_ms([x['samp_tail_to_head'] for x in rs0], 0)} |"
                )

    # =========================================================================
    # TABLE E: E5A, E5B, E5C Anchor Lock/Room, Sensitivity & Stress-Test
    # =========================================================================
    e5a = load_csv("e5a_anchor_isolation.csv")
    if e5a:
        md.append("\n## Table E1 — E5A Anchor Lock & Room Isolation (mean across 7 dataset×host × 3 seeds)\n")
        by_v = defaultdict(list)
        for r in e5a:
            by_v[r["variant"]].append(r)
        md.append("| Variant | All ↑ | Old ↑ | New ↑ | uFew ↑ | N→K ↓ | Rejected Merges | Known Occ (%) | Known Contam (%) |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for v in ("K0_no_lock", "K1_MNG-", "K2_fixed_50_50", "K3_link_ratio", "K4_two_pass"):
            rs = by_v[v]
            md.append(f"| {v} | {fmt_ms([x['All'] for x in rs])} | {fmt_ms([x['Old'] for x in rs])} | {fmt_ms([x['New'] for x in rs])} | {fmt_ms([x['uFew'] for x in rs])} | {fmt_ms([x['N->K'] for x in rs])} | {fmt_ms([x['n_rejected'] for x in rs], 0)} | {fmt_ms([x['known_occ_pct'] for x in rs])} | {fmt_ms([x['known_contam_pct'] for x in rs])} |")

    e5b = load_csv("e5b_room_sensitivity.csv")
    if e5b:
        md.append("\n## Table E2 — E5B Generalized Room Sensitivity R_a = β·e_a + δ (Two-Pass r_2p, held-out vs dev)\n")
        by_bd = defaultdict(list)
        by_bd_ho = defaultdict(list)
        for r in e5b:
            by_bd[(r["beta"], r["delta"])].append(float(r["All"]))
            if r["is_dev_set"] == "0":
                by_bd_ho[(r["beta"], r["delta"])].append(float(r["All"]))
        md.append("| β | δ | All (all 6 sets) | All (4 held-out sets) |")
        md.append("|---:|---:|---:|---:|")
        for (b, dl) in sorted(by_bd.keys(), key=lambda x: (999 if x[0]=="inf" else float(x[0]), float(x[1]))):
            md.append(f"| {b} | {dl} | {np.mean(by_bd[(b,dl)]):.2f} | {np.mean(by_bd_ho[(b,dl)]):.2f} |")

    e5c = load_csv("e5c_stress_all_hosts.csv")
    if e5c:
        md.append("\n## Table E3 — E5C Split-Ratio Stress Test (BaCon + Eq.8 Failure Hosts SelEx IN100 / SimGCD C100)\n")
        by_dhr = defaultdict(lambda: defaultdict(list))
        for r in e5c:
            by_dhr[(r["dataset"], r["host"], float(r["target_ratio"]))][r["method"]].append(r)
        for (ds, host) in sorted({(r["dataset"], r["host"]) for r in e5c}):
            md.append(f"### {ds} / {host}\n")
            md.append("| Ratio | True r | r_link | r_2p | k-m | SSKM | CW-5C | MNG⁻ | MNG-50/50 | MNG-link | MNG-2p | Oracle* |")
            md.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for rat in sorted({float(r["target_ratio"]) for r in e5c if r["dataset"]==ds and r["host"]==host}):
                d = by_dhr[(ds, host, rat)]
                tr = np.mean([float(x["true_r"]) for x in d["MNG-2p"]])
                rl = np.mean([float(x["r_est"]) for x in d["MNG-link"]])
                r2 = np.mean([float(x["r_est"]) for x in d["MNG-2p"]])
                vals = [fmt_ms([x["All"] for x in d[m]]) for m in ("k-means", "SSKM", "CW-5C", "MNG-", "MNG-50/50", "MNG-link", "MNG-2p", "Oracle_room_ONLY")]
                md.append(f"| {rat:g}× | {tr:.2f} | {rl:.2f} | {r2:.2f} | " + " | ".join(vals) + " |")
            md.append("")

    # =========================================================================
    # TABLE F1 & F2: E6C Geometry + E6B Trajectory
    # =========================================================================
    e6c = load_csv("e6c_geometry_ep0_vs_final.csv")
    if e6c:
        md.append("\n## Table F1b — E6C Embedding Geometry Diagnostics (Ep 0 vs Final Trained Hosts)\n")
        md.append("| Dataset | Host | kNN Pur ↑ | Old kNN ↑ | New kNN ↑ | N→K nbr% ↓ | Mut Edge Pur ↑ | Within Dist ↓ | Sep Margin ↑ | D_L/D_U Comp | 5C Micro Pur ↑ |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        by_dh = defaultdict(list)
        for r in e6c:
            by_dh[(r["dataset"], r["host"])].append(r)
        for (ds, host) in sorted(by_dh.keys()):
            rs = by_dh[(ds, host)]
            md.append(
                f"| {ds} | {host} | {fmt_ms([x['knn_pur_macro'] for x in rs])} | {fmt_ms([x['knn_pur_old'] for x in rs])} | "
                f"{fmt_ms([x['knn_pur_new'] for x in rs])} | {fmt_ms([x['nov_to_kn_nbr_pct'] for x in rs])} | "
                f"{fmt_ms([x['mut_edge_purity'] for x in rs])} | {fmt_ms([x['within_cos_dist'] for x in rs], 3)} | "
                f"{fmt_ms([x['sep_margin_all'] for x in rs], 3)} | {fmt_ms([x['DL_DU_comp_ratio'] for x in rs], 3)} | "
                f"{fmt_ms([x['micro5c_purity'] for x in rs])} |"
            )

    e6b = load_csv("e6b_trajectory_scores.csv")
    if e6b:
        md.append("\n## Table F2 — E6B Controlled Training Trajectory (ep 0 → 100)\n")
        md.append("| Dataset | Host | Epoch | k-m | CW-5C | Avg-5C | MNG⁻ | MNG-2p | Old | New | uFew | N→K ↓ | kNN New ↑ | Comp D_L/D_U |")
        md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        by_dhe = defaultdict(list)
        for r in e6b:
            by_dhe[(r["dataset"], r["host"], int(r["epoch"]))].append(r)
        for (ds, host, ep) in sorted(by_dhe.keys()):
            rs = by_dhe[(ds, host, ep)]
            md.append(
                f"| {ds} | {host} | {ep} | {fmt_ms([x['km_all'] for x in rs])} | {fmt_ms([x['cw5_all'] for x in rs])} | "
                f"{fmt_ms([x['avg5_all'] for x in rs])} | {fmt_ms([x['mngm_all'] for x in rs])} | {fmt_ms([x['mng2p_all'] for x in rs])} | "
                f"{fmt_ms([x['mng2p_old'] for x in rs])} | {fmt_ms([x['mng2p_new'] for x in rs])} | {fmt_ms([x['mng2p_ufew'] for x in rs])} | "
                f"{fmt_ms([x['mng2p_n2k'] for x in rs])} | {fmt_ms([x['knn_pur_new'] for x in rs])} | {fmt_ms([x['DL_DU_comp_ratio'] for x in rs], 3)} |"
            )

    out_p = CAMP_DIR / "tables.md"
    out_p.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {out_p} ({len(md)} lines)")


if __name__ == "__main__":
    build_all()
