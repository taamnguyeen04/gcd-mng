"""Comprehensive, strictly verified analyzer for IJCAI-27 paper_pack_v3 (Suites 1-8).
Outputs SUMMARY_V3.md with:
  - Asserted 24-row (D_U) and 20-row (Test_ind) main tables (Macro All, Old, New, Micro All, uFew, Keep-Known)
  - Mean ranks across MNG-2p-s + 12 baselines, paired Wilcoxon with Holm-Bonferroni correction
  - Suite 6: 6 merge rules x {no_room, shared MNG-2p-s Pass-1 room} plug-in matrix + Group A (no-room) comparison
  - Suite 7: Complete Table 4 (DINO ViT-B/16) with all baselines on Test_trans, Test_ind, and D_U
  - Suite 8: AvgLink-5C across all 4 room definitions (noR, 50/50 1.5x, 2p-1.5x, 2p-s)
  - Room-overflow & pre-reassignment audit, Unified Table 5 ablation (High-IR vs FG),
    Fair E3 IR sweep (incl. all baselines), Extended stress-test (0.33x..18x), Runtime/RAM/VRAM (0.95-12.19s).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

P3 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v3")
OUT_MD = P3 / "SUMMARY_V3.md"

MAIN_DS = ["in100", "c100ir100", "herb", "cars", "air", "cub"]
MAIN_HOSTS_TRAIN = ["BaCon", "SimGCD", "SelEx", "RLCD", "RLCD, 200 epochs"]
DEV_SET = {("air", "BaCon"), ("cars", "BaCon"), ("cub", "BaCon"), ("c100ir100", "BaCon")}

BASE_7 = ["HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "AvgLink-5C-s", "FINCH"]
BASE_12 = [
    "HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "AvgLink-5C-s",
    "Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C", "GCA-Agg-5C+R", "GANC-5C", "FINCH",
]
UNANCHORED = {"k-means", "CW-2C", "CW-5C", "FINCH"}


def fmt_ms(s: pd.Series) -> str:
    if len(s) == 0:
        return "--"
    if len(s) == 1:
        return f"{s.iloc[0]:.2f}"
    return f"{s.mean():.2f}±{s.std(ddof=1):.2f}"


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        val = max(val, prev)
        adj[idx] = val
        prev = val
    return adj.tolist()


def safe_wilcoxon(diff: pd.Series) -> float:
    d = np.asarray(diff.dropna(), dtype=np.float64)
    if len(d) == 0 or np.allclose(d, 0.0):
        return 1.0
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def filter_main_trained(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    sub = df[(df["split"] == split_name) & (df["set"].isin(MAIN_DS)) & (df["host"].isin(MAIN_HOSTS_TRAIN))].copy()
    sub = sub[~((sub["set"] != "herb") & (sub["host"] == "RLCD, 200 epochs"))]
    # SelEx has no parametric linear head (its NPZ stores all-zero placeholder logits -> argmax=0 -> 1/C).
    # Mask SelEx HEAD metrics to NaN so HEAD is reported as n/a on SelEx and averaged over 18 D_U / 15 Test_ind rows.
    if "method" in sub.columns:
        mcols = [c for c in ("All", "Old", "New", "micro_All", "Few", "uFew", "N->K", "N->N'", "starved", "All_kp", "Old_kp", "New_kp") if c in sub.columns]
        sub.loc[(sub["host"] == "SelEx") & (sub["method"] == "HEAD"), mcols] = np.nan
    return sub


def main():
    s1 = pd.read_csv(P3 / "suite1_main_98runs.csv")
    s2 = pd.read_csv(P3 / "suite2_unified_ablation.csv")
    s3 = pd.read_csv(P3 / "suite3_e3_fair_ir_sweep.csv")
    s4 = pd.read_csv(P3 / "suite4_stress_033_to_18x.csv")
    s5 = pd.read_csv(P3 / "suite5_runtime_memory.csv")
    s6 = pd.read_csv(P3 / "suite6_room_plugin.csv") if (P3 / "suite6_room_plugin.csv").is_file() else None
    s7 = pd.read_csv(P3 / "suite7_table4_dino_trans.csv") if (P3 / "suite7_table4_dino_trans.csv").is_file() else None
    s8 = pd.read_csv(P3 / "suite8_avglink_old_room.csv") if (P3 / "suite8_avglink_old_room.csv").is_file() else None
    s9 = pd.read_csv(P3 / "suite9_self_room.csv") if (P3 / "suite9_self_room.csv").is_file() else None
    s10 = pd.read_csv(P3 / "suite10_mng_room50.csv") if (P3 / "suite10_mng_room50.csv").is_file() else None

    lines = ["# IJCAI-27 v3 Complete Local Evaluation Summary (Suites 1-10, Asserted 24 / 20 Rows)\n"]

    # =========================================================================
    # 0. EXECUTIVE 24-ROW (D_U) AND 20-ROW (Test_ind) SUMMARY ACROSS METRICS
    # =========================================================================
    lines.append("## 0. Asserted 24-Row (D_U) and 20-Row (Test_ind) Mean Summary Across All Metrics\n")
    summary_methods = [
        "HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "FINCH",
        "AvgLink-5C-s", "Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C", "GCA-Agg-5C+R",
        "GANC-5C", "MNG-", "MNG-2p-orig", "MNG-2p-s",
    ]
    for sp, exp_n in (("D_U", 24), ("Test_ind", 20)):
        sub = filter_main_trained(s1, sp)
        piv_all = sub.groupby(["set", "host", "method"])["All"].mean().unstack("method")
        assert len(piv_all) == exp_n, f"Expected {exp_n} rows on {sp}, got {len(piv_all)}"
        # Mean ranks across MNG-2p-s + 12 baselines (excluding MNG- and MNG-2p-orig)
        rank_cols = ["MNG-2p-s"] + BASE_12
        mean_ranks = piv_all[rank_cols].rank(axis=1, ascending=False, method="average").mean()

        lines.append(f"### {sp} (asserted {exp_n} trained rows: 6 datasets x 4 hosts on D_U / 5 datasets x 4 hosts on Test_ind)\n")
        lines.append("| Method | Mean Rank (13) | All (Macro) | Old | New | Micro All | uFew | All_kp | Old_kp | New_kp |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        pivs = {}
        for m in ("All", "Old", "New", "micro_All", "uFew", "All_kp", "Old_kp", "New_kp"):
            p = sub.groupby(["set", "host", "method"])[m].mean().unstack("method")
            assert len(p) == exp_n, f"{sp} {m}: got {len(p)}"
            pivs[m] = p
        for meth in summary_methods:
            rk = f"{mean_ranks[meth]:.2f}" if meth in mean_ranks.index else "--"
            ak = "n/a" if meth in UNANCHORED else f"{pivs['All_kp'][meth].mean():.2f}"
            ok = "n/a" if meth in UNANCHORED else f"{pivs['Old_kp'][meth].mean():.2f}"
            nk = "n/a" if meth in UNANCHORED else f"{pivs['New_kp'][meth].mean():.2f}"
            lines.append(
                f"| {meth} | {rk} | {pivs['All'][meth].mean():.2f} | {pivs['Old'][meth].mean():.2f} | "
                f"{pivs['New'][meth].mean():.2f} | {pivs['micro_All'][meth].mean():.2f} | "
                f"{pivs['uFew'][meth].mean():.2f} | {ak} | {ok} | {nk} |"
            )
        lines.append("")

    # =========================================================================
    # 1. SUITE 1: MAIN TABLES + WILCOXON-HOLM + MEAN RANKS
    # =========================================================================
    for sp, exp_n, met, title in (
        ("D_U", 24, "All", "1A. Main D_U (24 trained rows, Class-Avg All %)"),
        ("D_U", 24, "micro_All", "1B. Main D_U (24 trained rows, Image-Avg Micro All %)"),
        ("D_U", 24, "All_kp", "1C. Main D_U Keep-Known (24 trained rows, All_kp %)"),
        ("Test_ind", 20, "All", "1D. Main Strictly Inductive Test (20 trained rows, Class-Avg All %)"),
        ("Test_ind", 20, "micro_All", "1E. Main Strictly Inductive Test (20 trained rows, Image-Avg Micro All %)"),
        ("Test_ind", 20, "All_kp", "1F. Main Strictly Inductive Test Keep-Known (20 trained rows, All_kp %)"),
    ):
        sub = filter_main_trained(s1, sp)
        piv = sub.groupby(["set", "host", "method"])[met].mean().unstack("method")
        assert len(piv) == exp_n, f"{title}: expected {exp_n} rows, got {len(piv)}"
        spiv = sub.pivot_table(index=["set", "host", "seed"], columns="method", values=met)
        ho_mask = [idx not in DEV_SET for idx in piv.index]

        lines.append(f"\n## {title}\n")
        cols = [c for c in ["HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "AvgLink-5C-s", "Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C", "GCA-Agg-5C+R", "GANC-5C", "FINCH", "MNG-", "MNG-2p-orig", "MNG-2p-s"] if c in piv.columns]
        lines.append("| Dataset | Host | " + " | ".join(cols) + " |")
        lines.append("|---|---|" + "|".join(["---:"] * len(cols)) + "|")
        for (ds, host), row in piv.iterrows():
            vals = ["n/a" if (met == "All_kp" and c in UNANCHORED) else (f"{row[c]:.1f}" if pd.notna(row[c]) else "--") for c in cols]
            lines.append(f"| {ds} | {host} | " + " | ".join(vals) + " |")

        # Paired stats + Wilcoxon-Holm across the 12 baselines (or 8 anchor-preserving for All_kp)
        ref_list = [b for b in BASE_12 if not (met == "All_kp" and b in UNANCHORED)]
        raw_p = [safe_wilcoxon(piv["MNG-2p-s"] - piv[ref]) for ref in ref_list]
        adj_p = holm_adjust(raw_p)
        p_map = dict(zip(ref_list, zip(raw_p, adj_p)))

        rank_cols = ["MNG-2p-s"] + ref_list
        mr = piv[rank_cols].rank(axis=1, ascending=False, method="average").mean()

        lines.append(f"\n### Paired cell & seed deltas + Wilcoxon (Holm-adjusted over {len(ref_list)} baselines) on `{sp}` (`{met}`)\n")
        lines.append("| Reference | Mean Rank | Cell Wins | Held-out Wins | Mean Δ (pp) | Held-out Δ | Median Δ | Seed Δ Mean±SD | p (raw) | p (Holm) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        lines.append(f"| **MNG-2p-s** | **{mr['MNG-2p-s']:.2f}** | -- | -- | -- | -- | -- | -- | -- | -- |")
        for ref in ref_list + ["MNG-", "MNG-2p-orig"]:
            if ref not in piv.columns:
                continue
            d_cell = (piv["MNG-2p-s"] - piv[ref]).dropna()
            d_ho = d_cell[[idx not in DEV_SET for idx in d_cell.index]]
            d_seed = (spiv["MNG-2p-s"] - spiv[ref]).dropna()
            rk_s = f"{mr[ref]:.2f}" if ref in mr.index else "--"
            if ref in p_map:
                pr, ph = p_map[ref]
                ps_r, ps_h = f"{pr:.4g}", f"{ph:.4g}"
            else:
                ps_r, ps_h = f"{safe_wilcoxon(d_cell):.4g}", "--"
            lines.append(
                f"| {ref} | {rk_s} | {(d_cell > 0).sum()}/{len(d_cell)} | {(d_ho > 0).sum()}/{len(d_ho)} | "
                f"{d_cell.mean():+.2f} | {d_ho.mean():+.2f} | {d_cell.median():+.2f} | "
                f"{d_seed.mean():+.2f}±{d_seed.std(ddof=1):.2f} | {ps_r} | {ps_h} |"
            )

        # Best-of-group rows
        b7_cols = [b for b in BASE_7 if b in ref_list]
        for lbl, bset in (
            (f"Best of {len(b7_cols)} classic+5C (fair Avg5s)", b7_cols),
            (f"Best of ALL {len(ref_list)} baselines", ref_list),
        ):
            bmax = piv[bset].max(axis=1)
            d_cell = piv["MNG-2p-s"] - bmax
            d_ho = d_cell[ho_mask]
            d_seed = (spiv["MNG-2p-s"] - spiv[bset].max(axis=1)).dropna()
            lines.append(
                f"| **{lbl}** | -- | **{(d_cell > 0).sum()}/{len(d_cell)}** | **{(d_ho > 0).sum()}/{len(d_ho)}** | "
                f"**{d_cell.mean():+.2f}** | **{d_ho.mean():+.2f}** | **{d_cell.median():+.2f}** | "
                f"**{d_seed.mean():+.2f}±{d_seed.std(ddof=1):.2f}** | {safe_wilcoxon(d_cell):.4g} | -- |"
            )

    # =========================================================================
    # 1G. ROOM OVERFLOW & PRE-REASSIGNMENT AUDIT (24 TRAINED ROWS)
    # =========================================================================
    lines.append("\n## 1G. Room-Overflow & Pre-Reassignment Audit on MNG-2p-s (D_U, asserted 24 trained rows)\n")
    ov_sub = filter_main_trained(s1, "D_U")
    ov_sub = ov_sub[ov_sub["method"] == "MNG-2p-s"]
    assert ov_sub.groupby(["set", "host"]).ngroups == 24
    ov_cols = ["r_hat", "s_disp", "mult", "All", "pre_All", "All_kp", "pre_All_kp", "pre_contam", "post_contam", "reassign_changed_pct", "pre_overflow_anchor_pct", "overflow_anchor_pct", "overflow_excess_ratio"]
    ov_cell = ov_sub.groupby(["set", "host"])[ov_cols].mean()
    ov_g = ov_cell.groupby("set")[ov_cols].mean()
    lines.append("| Dataset | r_hat | s | mult | Post All | Pre All | Post kp | Pre kp | Pre Contam% | Post Contam% | Changed% | Pre Ov% | Post Ov% | Ov Ratio |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ds, r in ov_g.iterrows():
        lines.append(f"| {ds} | {r['r_hat']:.2f} | {r['s_disp']:.2f} | {r['mult']:.2f} | {r['All']:.2f} | {r['pre_All']:.2f} | {r['All_kp']:.2f} | {r['pre_All_kp']:.2f} | {r['pre_contam']:.2f} | {r['post_contam']:.2f} | {r['reassign_changed_pct']:.2f} | {r['pre_overflow_anchor_pct']:.1f} | {r['overflow_anchor_pct']:.1f} | {r['overflow_excess_ratio']:.2f} |")
    r_all = ov_cell[ov_cols].mean()
    lines.append(f"| **MEAN (24 rows)** | {r_all['r_hat']:.2f} | {r_all['s_disp']:.2f} | {r_all['mult']:.2f} | {r_all['All']:.2f} | {r_all['pre_All']:.2f} | {r_all['All_kp']:.2f} | {r_all['pre_All_kp']:.2f} | {r_all['pre_contam']:.2f} | {r_all['post_contam']:.2f} | {r_all['reassign_changed_pct']:.2f} | {r_all['pre_overflow_anchor_pct']:.1f} | {r_all['overflow_anchor_pct']:.1f} | {r_all['overflow_excess_ratio']:.2f} |")

    # =========================================================================
    # 1H. HERBARIUM 200EP & FROZEN DINOV2
    # =========================================================================
    lines.append("\n## 1H. Herbarium 19 (200ep, Image-Avg Micro All & Class-Avg Macro All)\n")
    h200 = s1[(s1["set"] == "herb") & (s1["host"].isin(["BaCon, 200 epochs", "SimGCD, 200 epochs", "RLCD, 200 epochs"])) & (s1["split"] == "D_U")]
    lines.append("| Host (200ep) | Method | Macro All | Micro All | All_kp | r_hat | s |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for (host, meth), gdf in h200.groupby(["host", "method"]):
        if meth in ["HEAD", "FINCH", "CW-5C", "AvgLink-5C-s", "Sparse-AvgLink-5C", "GDL-5C", "GANC-5C", "GCA-Agg-5C", "GCA-Agg-5C+R", "MNG-", "MNG-2p-orig", "MNG-2p-s"]:
            rh = f"{gdf['r_hat'].mean():.2f}" if gdf["r_hat"].notna().any() else "--"
            sd = f"{gdf['s_disp'].mean():.2f}" if gdf["s_disp"].notna().any() else "--"
            ak = "n/a" if meth in UNANCHORED else fmt_ms(gdf["All_kp"])
            lines.append(f"| {host} | {meth} | {fmt_ms(gdf['All'])} | {fmt_ms(gdf['micro_All'])} | {ak} | {rh} | {sd} |")

    lines.append("\n## 1I. Frozen DINOv2 (6 datasets, D_U All & Micro All)\n")
    fr = s1[(s1["host"] == "DINOv2 frozen") & (s1["split"] == "D_U")]
    fr_p = fr.pivot_table(index="set", columns="method", values="All")
    fcols = [c for c in ["k-means", "SSKM", "CW-5C", "AvgLink-5C-s", "Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C", "GANC-5C", "MNG-", "MNG-2p-orig", "MNG-2p-s"] if c in fr_p.columns]
    lines.append("| Dataset | " + " | ".join(fcols) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(fcols)) + "|")
    for ds in MAIN_DS:
        if ds in fr_p.index:
            lines.append(f"| {ds} | " + " | ".join(f"{fr_p.loc[ds, c]:.2f}" for c in fcols) + " |")
    lines.append(f"| **MEAN (6)** | " + " | ".join(f"**{fr_p[c].mean():.2f}**" for c in fcols) + " |")

    # =========================================================================
    # 2. SUITE 2: UNIFIED TABLE 5 ABLATION (SINGLE DEFAULT PROTOCOL!)
    # =========================================================================
    lines.append("\n## 2. Unified Table 5 Ablation (Single Default Protocol: MNG-2p-s on D_U & Inductive Test)\n")
    s2["regime"] = np.where(s2["set"].isin(["in100", "c100ir100", "herb"]), "High-IR", "FG")
    piv2 = s2.groupby(["variant", "split", "regime"])["All"].mean().unstack(["split", "regime"])
    ref_row = piv2.loc["MNG-2p-s (default)"]
    lines.append("| Variant | D_U High-IR (IN100/C100/Herb) | D_U FG (Cars/Air/CUB) | IndTest High-IR (IN100/C100) | IndTest FG (Cars/Air/CUB) |")
    lines.append("|---|---:|---:|---:|---:|")
    order2 = [
        "MNG-2p-s (default)", "-MultiProto (C vs 5C)", "-VolRatio (raw links)", "-InternalVol (no W_aa)",
        "-Anchors&Room (K/N off)", "-RoomOnly (MNG-)", "-Jaccard (unit links)",
        "Room: Fixed 50/50", "Room: Link-ratio Eq.8", "Room: Two-Pass no-s",
    ]
    for v in order2:
        if v not in piv2.index:
            continue
        r = piv2.loc[v]
        if v == "MNG-2p-s (default)":
            lines.append(f"| **{v}** | **{r[('D_U','High-IR')]:.2f}** | **{r[('D_U','FG')]:.2f}** | **{r[('Test_ind','High-IR')]:.2f}** | **{r[('Test_ind','FG')]:.2f}** |")
        else:
            d = r - ref_row
            lines.append(f"| {v} | {d[('D_U','High-IR')]:+.2f} | {d[('D_U','FG')]:+.2f} | {d[('Test_ind','High-IR')]:+.2f} | {d[('Test_ind','FG')]:+.2f} |")

    # =========================================================================
    # 3. SUITE 3: FAIR E3 CONTROLLED IR SWEEP
    # =========================================================================
    lines.append("\n## 3. Fair E3 Controlled IR Sweep (4 pools x 5 IRs, Balanced D_L / Skewed D_U)\n")
    piv3 = s3.groupby(["pool", "target_ir", "method"])["All"].mean().unstack("method")
    c3 = ["k-means", "SSKM", "CW-5C", "AvgLink-5C (50/50)", "AvgLink-5C-s (fair)", "Sparse-AvgLink-5C", "GANC-5C", "MNG-", "MNG-2p-orig", "MNG-2p-s"]
    lines.append("| Pool | IR | " + " | ".join(c3) + " |")
    lines.append("|---|---:|" + "|".join(["---:"] * len(c3)) + "|")
    for (p, ir), r in piv3.iterrows():
        lines.append(f"| {p} | {ir} | " + " | ".join(f"{r[c]:.1f}" for c in c3) + " |")
    p3_hi = piv3[piv3.index.get_level_values(1) >= 10]
    all_non_mng_e3 = [c for c in p3_hi.columns if not c.startswith("MNG")]
    best_all_e3 = p3_hi[all_non_mng_e3].max(axis=1)
    d_orig = p3_hi["MNG-2p-orig"] - best_all_e3
    d_new = p3_hi["MNG-2p-s"] - best_all_e3
    d_vs_minus = p3_hi["MNG-2p-s"] - p3_hi["MNG-"]
    lines.append(f"\n**E3 IR >= 10 summary (16 cells) vs best of ALL non-MNG ({', '.join(all_non_mng_e3)}):**")
    lines.append(f"- Old `MNG-2p-orig`: wins **{(d_orig > 0).sum()}/16**, mean **{d_orig.mean():+.2f} pp**")
    lines.append(f"- Locked `MNG-2p-s`: wins **{(d_new > 0).sum()}/16**, mean **{d_new.mean():+.2f} pp** (vs `MNG-`: mean **{d_vs_minus.mean():+.2f} pp** — room opens up; vs `AvgLink-5C-s`: **{(p3_hi['MNG-2p-s'] > p3_hi['AvgLink-5C-s (fair)']).sum()}/16**, mean **{(p3_hi['MNG-2p-s'] - p3_hi['AvgLink-5C-s (fair)']).mean():+.2f} pp**; vs `GANC-5C`: **{(p3_hi['MNG-2p-s'] > p3_hi['GANC-5C']).sum()}/16**, mean **{(p3_hi['MNG-2p-s'] - p3_hi['GANC-5C']).mean():+.2f} pp**)")
    in_fr = p3_hi.loc["in100_frozen"]
    lines.append(f"- **Honest caveat on `in100_frozen` IR >= 50:** `MNG-2p-s` trails `AvgLink-5C-s` by {in_fr.loc[50,'MNG-2p-s']-in_fr.loc[50,'AvgLink-5C-s (fair)']:+.2f} (IR50), {in_fr.loc[100,'MNG-2p-s']-in_fr.loc[100,'AvgLink-5C-s (fair)']:+.2f} (IR100), {in_fr.loc[200,'MNG-2p-s']-in_fr.loc[200,'AvgLink-5C-s (fair)']:+.2f} (IR200) pp.\n")

    # =========================================================================
    # 4. SUITE 4: EXTENDED STRESS-TEST (0.33x..18x + CUB 10% LAB!)
    # =========================================================================
    lines.append("\n## 4. Extended Stress-Test (0.33x..18x + CUB 10% lab + Fair AvgLink-5C-s)\n")
    piv4 = s4.groupby(["dataset", "host", "ratio", "method"])["All"].mean().unstack("method")
    meta4 = s4[s4["method"] == "MNG-2p-s"].groupby(["dataset", "host", "ratio"])[["true_r", "n_valid_anchors", "r_hat_s", "s_disp", "fb_mng_minus"]].mean()
    c4 = ["k-means", "SSKM", "CW-5C", "AvgLink-5C-s", "Sparse-AvgLink-5C", "GANC-5C", "MNG-", "MNG (50/50)", "MNG-2p-orig", "MNG-2p-s"]
    lines.append("| Dataset | Host | Ratio | True r | n_val | fb | " + " | ".join(c4) + " |")
    lines.append("|---|---|---:|---:|---:|---:|" + "|".join(["---:"] * len(c4)) + "|")
    for idx, r in piv4.iterrows():
        m4 = meta4.loc[idx]
        lines.append(f"| {idx[0]} | {idx[1]} | {idx[2]:g}x | {m4['true_r']:.1f} | {m4['n_valid_anchors']:.0f} | {m4['fb_mng_minus']:.0f} | " + " | ".join(f"{r[c]:.1f}" for c in c4) + " |")

    # =========================================================================
    # 5. SUITE 5: DETAILED RUNTIME & PEAK MEMORY (TABLE 6!)
    # =========================================================================
    lines.append("\n## 5. Detailed Runtime & Peak Memory Breakdown (Table 6 — Range: 0.95s CUB to 12.19s Herb)\n")
    lines.append("| Dataset | N_u | C | Method | 5C k-m (s) | Graph (s) | Pass1 (s) | Pass2 (s) | FB (s) | Total (s) | Peak RAM (MB) | Peak VRAM (MB) |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in s5.iterrows():
        lines.append(f"| {r['dataset']} | {r['N_u']} | {r['C']} | {r['method']} | {r['t_micro5c']:.3f} | {r['t_graph']:.3f} | {r['t_pass1']:.3f} | {r['t_pass2']:.3f} | {r['t_fallback']:.3f} | **{r['t_total']:.3f}** | {r['peak_ram_mb']:.1f} | {r['peak_vram_mb']:.1f} |")

    # =========================================================================
    # 6. SUITE 6: PLUG-IN ROOM MATRIX (6 MERGE RULES x {NO ROOM, MNG-2p-s ROOM})
    # =========================================================================
    if s6 is not None:
        lines.append("\n## 6. Suite 6 — Plug-In Room Matrix (6 Merge Rules x {No Room, Shared Pass-1 MNG⁻ Room R_a})\n")
        lines.append("*Note: All 6 rules share identical 5C micro-prototypes, locked Known anchors, seeds (0, 1, 2), and the SINGLE dispersion-adaptive room `R_a` computed from Pass 1 of `MNG-`. Caution on p-values: rows sharing a dataset are correlated; see per-dataset summary below.*\n")
        rules_ord = ["MNG", "GANC", "GDL", "Sparse-AvgLink", "AvgLink-5C", "GCA-Agg"]
        lines.append("| Merge Rule | D_U All (noR → +R) | Δ D_U All (wins/24, p) | D_U New Hung (noR → +R) | D_U New_kp (noR → +R) | Test_ind All (noR → +R) | Δ Test All (wins/20, p) | Test_ind New Hung (noR → +R) | Test_ind New_kp (noR → +R) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        s6_du = filter_main_trained(s6, "D_U")
        s6_te = filter_main_trained(s6, "Test_ind")
        for rule in rules_ord:
            p_du_all = s6_du[s6_du["rule"] == rule].groupby(["set", "host", "room_mode"])["All"].mean().unstack("room_mode")
            p_du_new = s6_du[s6_du["rule"] == rule].groupby(["set", "host", "room_mode"])["New"].mean().unstack("room_mode")
            p_du_nkp = s6_du[s6_du["rule"] == rule].groupby(["set", "host", "room_mode"])["New_kp"].mean().unstack("room_mode")
            p_te_all = s6_te[s6_te["rule"] == rule].groupby(["set", "host", "room_mode"])["All"].mean().unstack("room_mode")
            p_te_new = s6_te[s6_te["rule"] == rule].groupby(["set", "host", "room_mode"])["New"].mean().unstack("room_mode")
            p_te_nkp = s6_te[s6_te["rule"] == rule].groupby(["set", "host", "room_mode"])["New_kp"].mean().unstack("room_mode")
            assert len(p_du_all) == 24 and len(p_te_all) == 20, f"Suite 6 {rule}: got {len(p_du_all)} / {len(p_te_all)}"
            d_du = p_du_all["room_mng2ps"] - p_du_all["no_room"]
            d_te = p_te_all["room_mng2ps"] - p_te_all["no_room"]
            lines.append(
                f"| **{rule}** | {p_du_all['no_room'].mean():.2f} → {p_du_all['room_mng2ps'].mean():.2f} | "
                f"{d_du.mean():+.2f} ({(d_du>0).sum()}/24, p={safe_wilcoxon(d_du):.3g}) | "
                f"{p_du_new['no_room'].mean():.2f} → {p_du_new['room_mng2ps'].mean():.2f} ({(p_du_new['room_mng2ps']-p_du_new['no_room']).mean():+.2f}) | "
                f"{p_du_nkp['no_room'].mean():.2f} → {p_du_nkp['room_mng2ps'].mean():.2f} ({(p_du_nkp['room_mng2ps']-p_du_nkp['no_room']).mean():+.2f}) | "
                f"{p_te_all['no_room'].mean():.2f} → {p_te_all['room_mng2ps'].mean():.2f} | "
                f"{d_te.mean():+.2f} ({(d_te>0).sum()}/20, p={safe_wilcoxon(d_te):.3g}) | "
                f"{p_te_new['no_room'].mean():.2f} → {p_te_new['room_mng2ps'].mean():.2f} ({(p_te_new['room_mng2ps']-p_te_new['no_room']).mean():+.2f}) | "
                f"{p_te_nkp['no_room'].mean():.2f} → {p_te_nkp['room_mng2ps'].mean():.2f} ({(p_te_nkp['room_mng2ps']-p_te_nkp['no_room']).mean():+.2f}) |"
            )

        # Per-dataset room gains (6/6 D_U, 5/5 Test_ind)
        lines.append("\n### Suite 6A — Per-Dataset Mean Δ All (`+R` minus `noR`) Across All 6 Rules\n")
        for sp_lbl, df_sp in (("D_U (6 datasets)", s6_du), ("Test_ind (5 datasets)", s6_te)):
            pg = df_sp.groupby(["set", "host", "rule", "room_mode"])["All"].mean().unstack("room_mode")
            pg["d"] = pg["room_mng2ps"] - pg["no_room"]
            ds_tbl = pg.groupby(["set", "rule"])["d"].mean().unstack("rule")[rules_ord]
            lines.append(f"**{sp_lbl}:**\n")
            lines.append("| Dataset | " + " | ".join(rules_ord) + " |")
            lines.append("|---|" + "|".join(["---:"] * len(rules_ord)) + "|")
            for ds_i, r_i in ds_tbl.iterrows():
                lines.append(f"| {ds_i} | " + " | ".join(f"{r_i[c]:+.2f}" for c in rules_ord) + " |")
            lines.append(f"| **Datasets > 0** | " + " | ".join(f"{(ds_tbl[c]>0).sum()}/{len(ds_tbl)}" for c in rules_ord) + " |\n")

        # Group A comparison: ALL baselines WITHOUT our room vs MNG- and MNG-2p-s!
        lines.append("\n### Suite 6B — Group A (Original Baselines WITHOUT MNG Room) vs MNG⁻ and MNG-2p-s\n")
        for sp, exp_n in (("D_U", 24), ("Test_ind", 20)):
            sub1 = filter_main_trained(s1, sp)
            sub6 = filter_main_trained(s6, sp)
            sub6_nr = sub6[sub6["room_mode"] == "no_room"]
            comb = pd.concat([
                sub1[sub1["method"].isin(["HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "FINCH", "MNG-", "MNG-2p-s"])][["set", "host", "seed", "method", "All", "micro_All", "All_kp", "New_kp"]],
                sub6_nr[sub6_nr["method"].isin(["GANC-5C-noR", "GDL-5C-noR", "Sparse-AvgLink-5C-noR", "AvgLink-5C-noR", "GCA-Agg-5C"])][["set", "host", "seed", "method", "All", "micro_All", "All_kp", "New_kp"]],
            ], ignore_index=True)
            grpA = ["HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "FINCH", "AvgLink-5C-noR", "Sparse-AvgLink-5C-noR", "GDL-5C-noR", "GCA-Agg-5C", "GANC-5C-noR"]
            pivA = comb.groupby(["set", "host", "method"])["All"].mean().unstack("method")
            assert len(pivA) == exp_n
            bA = pivA[grpA].max(axis=1)
            d_2ps = pivA["MNG-2p-s"] - bA
            d_m = pivA["MNG-"] - bA
            d_2ps_ganc_nr = pivA["MNG-2p-s"] - pivA["GANC-5C-noR"]
            d_m_ganc_nr = pivA["MNG-"] - pivA["GANC-5C-noR"]
            ho_m = [idx not in DEV_SET for idx in pivA.index]
            lines.append(f"**{sp} ({exp_n} rows, Macro All) vs Group A (11 baselines WITHOUT our room):**")
            lines.append(f"- `MNG-2p-s` vs Best of 11 no-room baselines: **{(d_2ps>0).sum()}/{exp_n}** (held-out **{(d_2ps[ho_m]>0).sum()}/{sum(ho_m)}**), mean **{d_2ps.mean():+.2f} pp** (p={safe_wilcoxon(d_2ps):.4g})")
            lines.append(f"- `MNG-2p-s` vs `GANC-5C-noR`: **{(d_2ps_ganc_nr>0).sum()}/{exp_n}**, mean **{d_2ps_ganc_nr.mean():+.2f} pp** (p={safe_wilcoxon(d_2ps_ganc_nr):.4g})")
            lines.append(f"- `MNG-` (no room) vs `GANC-5C-noR` (no room): **{(d_m_ganc_nr>0).sum()}/{exp_n}**, mean **{d_m_ganc_nr.mean():+.2f} pp** (p={safe_wilcoxon(d_m_ganc_nr):.4g})")
            lines.append(f"- `MNG-` (no room) vs Best of 11 no-room baselines: **{(d_m>0).sum()}/{exp_n}**, mean **{d_m.mean():+.2f} pp**\n")

    # =========================================================================
    # 7. SUITE 7: COMPLETE TABLE 4 (DINO ViT-B/16 — Test_trans, Test_ind, D_U)
    # =========================================================================
    if s7 is not None:
        lines.append("\n## 7. Suite 7 — Complete Table 4 (DINO ViT-B/16: Test_trans + Test_ind + D_U, All Baselines)\n")
        d1_s1 = s1[s1["host"].str.contains("DINO ViT-B/16", na=False)][["set", "host", "seed", "split", "method", "All", "micro_All", "All_kp"]]
        d1_s7 = s7[s7["host"].str.contains("DINO ViT-B/16", na=False)][["set", "host", "seed", "split", "method", "All", "micro_All", "All_kp"]]
        d1_all = pd.concat([d1_s1, d1_s7], ignore_index=True)
        t4_cols = ["HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "FINCH", "AvgLink-5C-s", "Sparse-AvgLink-5C", "GDL-5C-noR", "GDL-5C", "GCA-Agg-5C", "GCA-Agg-5C+R", "GANC-5C", "MNG-", "MNG-2p-orig", "MNG-2p-s"]
        for sp in ("Test_trans", "Test_ind", "D_U"):
            sub_t4 = d1_all[d1_all["split"] == sp]
            present = [c for c in t4_cols if c in sub_t4["method"].unique()]
            lines.append(f"### Table 4 — `{sp}` (Macro All %)\n")
            lines.append("| Dataset | Host | " + " | ".join(present) + " | MNG-2p-s − MNG⁻ |")
            lines.append("|---|---|" + "|".join(["---:"] * (len(present) + 1)) + "|")
            for (ds, host), gdf in sub_t4.groupby(["set", "host"]):
                vals = [fmt_ms(gdf[gdf["method"] == m]["All"]) for m in present]
                m_s = gdf[gdf["method"] == "MNG-2p-s"]["All"].mean()
                m_m = gdf[gdf["method"] == "MNG-"]["All"].mean()
                lines.append(f"| {ds} | {host} | " + " | ".join(vals) + f" | {m_s - m_m:+.2f} |")
            lines.append("")

    # =========================================================================
    # 8. SUITE 8: AvgLink-5C ROOM COMPARISON (noR vs 50/50 1.5x vs 2p-1.5x vs 2p-s)
    # =========================================================================
    if s8 is not None:
        lines.append("\n## 8. Suite 8 — AvgLink-5C Across All 4 Room Definitions (D_U 24 rows & Test_ind 20 rows)\n")
        for sp, exp_n in (("D_U", 24), ("Test_ind", 20)):
            sub1 = filter_main_trained(s1, sp)
            sub8 = filter_main_trained(s8, sp)
            sub6_al = filter_main_trained(s6, sp) if s6 is not None else pd.DataFrame()
            parts = [
                sub1[sub1["method"].isin(["HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "FINCH", "AvgLink-5C-s", "MNG-2p-orig", "MNG-2p-s"])][["set", "host", "seed", "method", "All", "All_kp"]],
                sub8[["set", "host", "seed", "method", "All", "All_kp"]],
            ]
            if len(sub6_al):
                parts.append(sub6_al[sub6_al["method"] == "AvgLink-5C-noR"][["set", "host", "seed", "method", "All", "All_kp"]])
            comb8 = pd.concat(parts, ignore_index=True)
            piv8 = comb8.groupby(["set", "host", "method"])["All"].mean().unstack("method")
            assert len(piv8) == exp_n
            al_cols = [c for c in ["AvgLink-5C-noR", "AvgLink-5C-s", "AvgLink-5C-2p15", "AvgLink-5C-50", "MNG-2p-s", "MNG-2p-orig"] if c in piv8.columns]
            lines.append(f"### {sp} ({exp_n} rows, Macro All %)\n")
            lines.append("| Dataset | Host | " + " | ".join(al_cols) + " |")
            lines.append("|---|---|" + "|".join(["---:"] * len(al_cols)) + "|")
            for (ds, host), r in piv8.iterrows():
                lines.append(f"| {ds} | {host} | " + " | ".join(f"{r[c]:.2f}" for c in al_cols) + " |")
            lines.append(f"| **MEAN ({exp_n})** | -- | " + " | ".join(f"**{piv8[c].mean():.2f}**" for c in al_cols) + " |")

            # Check best of 7 using each AvgLink variant AND per-row max of AvgLink variants
            base6 = ["HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "FINCH"]
            al_max = piv8[["AvgLink-5C-s", "AvgLink-5C-2p15", "AvgLink-5C-50"]].max(axis=1)
            for lbl, bmax in (
                ("Best of 7 (AvgLink-5C-s)", piv8[base6 + ["AvgLink-5C-s"]].max(axis=1)),
                ("Best of 7 (AvgLink-5C-50, v2)", piv8[base6 + ["AvgLink-5C-50"]].max(axis=1)),
                ("Best of 7 (AvgLink-5C-2p15)", piv8[base6 + ["AvgLink-5C-2p15"]].max(axis=1)),
                ("Best of 7 (max of all AvgLink)", pd.concat([piv8[base6], al_max.rename("al_max")], axis=1).max(axis=1)),
            ):
                d = piv8["MNG-2p-s"] - bmax
                lines.append(f"- `MNG-2p-s` vs **{lbl}**: wins **{(d>0).sum()}/{exp_n}**, mean **{d.mean():+.2f} pp**")
            lines.append("")

    # =========================================================================
    # 9. SUITE 9: SELF-ESTIMATED ROOM vs SHARED MNG⁻ ROOM (ALL 6 RULES)
    # =========================================================================
    if s9 is not None and s6 is not None:
        lines.append("\n## 9. Suite 9 — Self-Estimated Room (Own Pass-1) vs Shared MNG⁻ Room (24 D_U & 20 Test_ind Rows)\n")
        rules_ord = ["MNG", "GANC", "GDL", "Sparse-AvgLink", "AvgLink-5C", "GCA-Agg"]
        lines.append("| Merge Rule | D_U noR | D_U SharedR | D_U SelfR | SelfR − noR | SelfR − SharedR | SelfR vs MNG-2p-s | Test noR | Test SharedR | Test SelfR | SelfR − noR | SelfR − SharedR | SelfR vs MNG-2p-s |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        s6_du = filter_main_trained(s6, "D_U")
        s6_te = filter_main_trained(s6, "Test_ind")
        s9_du = filter_main_trained(s9, "D_U")
        s9_te = filter_main_trained(s9, "Test_ind")
        mng_du = s9_du[s9_du["rule"] == "MNG"].groupby(["set", "host"])["All"].mean()
        mng_te = s9_te[s9_te["rule"] == "MNG"].groupby(["set", "host"])["All"].mean()
        assert len(mng_du) == 24 and len(mng_te) == 20
        for rule in rules_ord:
            p6_du = s6_du[s6_du["rule"] == rule].groupby(["set", "host", "room_mode"])["All"].mean().unstack("room_mode")
            p6_te = s6_te[s6_te["rule"] == rule].groupby(["set", "host", "room_mode"])["All"].mean().unstack("room_mode")
            p9_du = s9_du[s9_du["rule"] == rule].groupby(["set", "host"])["All"].mean()
            p9_te = s9_te[s9_te["rule"] == rule].groupby(["set", "host"])["All"].mean()
            assert len(p9_du) == 24 and len(p9_te) == 20
            du_nr, du_sh, du_sf = p6_du["no_room"].mean(), p6_du["room_mng2ps"].mean(), p9_du.mean()
            te_nr, te_sh, te_sf = p6_te["no_room"].mean(), p6_te["room_mng2ps"].mean(), p9_te.mean()
            w_du = (p9_du > mng_du).sum()
            w_te = (p9_te > mng_te).sum()
            vs_du = "--" if rule == "MNG" else f"{du_sf - mng_du.mean():+.2f} ({w_du}/24)"
            vs_te = "--" if rule == "MNG" else f"{te_sf - mng_te.mean():+.2f} ({w_te}/20)"
            lines.append(
                f"| **{rule}** | {du_nr:.2f} | {du_sh:.2f} | **{du_sf:.2f}** | {du_sf-du_nr:+.2f} | {du_sf-du_sh:+.2f} | {vs_du} | "
                f"{te_nr:.2f} | {te_sh:.2f} | **{te_sf:.2f}** | {te_sf-te_nr:+.2f} | {te_sf-te_sh:+.2f} | {vs_te} |"
            )

    # =========================================================================
    # 10. SUITE 10: MATCHED 4-ROOM COMPARISON (MNG vs AvgLink-5C, ALL 4 HOSTS)
    # =========================================================================
    if s10 is not None and s8 is not None and s6 is not None:
        lines.append("\n## 10. Suite 10 — Matched 4-Room Comparison: MNG vs AvgLink-5C (All 4 Hosts, 24 D_U & 20 Test_ind Rows)\n")
        for sp, exp_n in (("D_U", 24), ("Test_ind", 20)):
            sub1 = filter_main_trained(s1, sp)
            sub6 = filter_main_trained(s6, sp)
            sub8 = filter_main_trained(s8, sp)
            sub10 = filter_main_trained(s10, sp)
            m_nr = sub1[sub1["method"] == "MNG-"].groupby(["set", "host"])["All"].mean()
            m_50 = sub10[sub10["method"] == "MNG-50"].groupby(["set", "host"])["All"].mean()
            m_2p15 = sub1[sub1["method"] == "MNG-2p-orig"].groupby(["set", "host"])["All"].mean()
            m_2ps = sub1[sub1["method"] == "MNG-2p-s"].groupby(["set", "host"])["All"].mean()
            a_nr = sub6[sub6["method"] == "AvgLink-5C-noR"].groupby(["set", "host"])["All"].mean()
            a_50 = sub8[sub8["method"] == "AvgLink-5C-50"].groupby(["set", "host"])["All"].mean()
            a_2p15 = sub8[sub8["method"] == "AvgLink-5C-2p15"].groupby(["set", "host"])["All"].mean()
            a_2ps = sub1[sub1["method"] == "AvgLink-5C-s"].groupby(["set", "host"])["All"].mean()
            for ser in (m_nr, m_50, m_2p15, m_2ps, a_nr, a_50, a_2p15, a_2ps):
                assert len(ser) == exp_n
            lines.append(f"### {sp} ({exp_n} rows, All 4 Hosts incl. RLCD)\n")
            lines.append("| Room Mode | MNG Mean | AvgLink-5C Mean | MNG − AvgLink (pp) | MNG Wins | p (Wilcoxon) |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for lbl, ms, al in (
                ("No room", m_nr, a_nr),
                ("Fixed 50/50 (1.5×)", m_50, a_50),
                ("Two-Pass 1.5× (no s)", m_2p15, a_2p15),
                ("Two-Pass adaptive s", m_2ps, a_2ps),
            ):
                d = ms - al
                lines.append(f"| {lbl} | {ms.mean():.2f} | {al.mean():.2f} | **{d.mean():+.2f}** | **{(d>0).sum()}/{exp_n}** | {safe_wilcoxon(d):.4g} |")
            lines.append("")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
