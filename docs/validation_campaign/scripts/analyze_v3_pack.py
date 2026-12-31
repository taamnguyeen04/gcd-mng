"""Comprehensive, honest analyzer for IJCAI-27 paper_pack_v3 (Suites 1-5).
Outputs SUMMARY_V3.md with exact tables, paired seed-level deltas, Keep-Known,
room-overflow audit, unified Table 5, fair E3, 0.33x..18x stress-test, and Runtime/RAM/VRAM.
"""
from pathlib import Path
import numpy as np
import pandas as pd

P3 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v3")
OUT_MD = P3 / "SUMMARY_V3.md"

MAIN_DS = ["in100", "c100ir100", "herb", "cars", "air", "cub"]
MAIN_HOSTS_TRAIN = ["BaCon", "SimGCD", "SelEx", "RLCD", "RLCD, 200 epochs"]
DEV_SET = {("air", "BaCon"), ("cars", "BaCon"), ("cub", "BaCon"), ("c100ir100", "BaCon")}


def fmt_ms(s):
    if len(s) == 0:
        return "--"
    if len(s) == 1:
        return f"{s.iloc[0]:.2f}"
    return f"{s.mean():.2f}±{s.std(ddof=1):.2f}"


def main():
    s1 = pd.read_csv(P3 / "suite1_main_98runs.csv")
    s2 = pd.read_csv(P3 / "suite2_unified_ablation.csv")
    s3 = pd.read_csv(P3 / "suite3_e3_fair_ir_sweep.csv")
    s4 = pd.read_csv(P3 / "suite4_stress_033_to_18x.csv")
    s5 = pd.read_csv(P3 / "suite5_runtime_memory.csv")

    lines = ["# IJCAI-27 v3 Local Evaluation Summary (Locked MNG-2p-s + New Baselines)\n"]

    # =========================================================================
    # 1. SUITE 1: MAIN 24 TRAINED ROWS (D_U) & 20 TRAINED ROWS (INDUCTIVE TEST)
    # =========================================================================
    def analyze_split(split_name: str, metric: str = "All"):
        sub = s1[(s1["split"] == split_name) & (s1["set"].isin(MAIN_DS)) & (s1["host"].isin(MAIN_HOSTS_TRAIN))].copy()
        # Keep herb RLCD 200 epochs (and non-herb RLCD)
        sub = sub[~((sub["set"] != "herb") & (sub["host"] == "RLCD, 200 epochs"))]
        piv = sub.groupby(["set", "host", "method"])[metric].mean().unstack("method")
        return sub, piv

    for split_name, title in [("D_U", "1A. Main D_U (24 trained rows, Class-Avg All %)"),
                              ("D_U", "1B. Main D_U Keep-Known (24 trained rows, All_kp %)"),
                              ("Test_ind", "1C. Main Strictly Inductive Test (20 trained rows, All %)"),
                              ("Test_ind", "1D. Main Strictly Inductive Test Keep-Known (20 trained rows, All_kp %)")]:
        met = "All_kp" if "Keep-Known" in title else "All"
        sub, piv = analyze_split(split_name, met)
        lines.append(f"\n## {title}\n")
        cols = [c for c in ["HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "AvgLink-5C-s", "Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C", "GCA-Agg-5C+R", "GANC-5C", "FINCH", "MNG-", "MNG-2p-orig", "MNG-2p-s"] if c in piv.columns]
        lines.append("| Dataset | Host | " + " | ".join(cols) + " |")
        lines.append("|---|---|" + "|".join(["---:"] * len(cols)) + "|")
        for (ds, host), row in piv.iterrows():
            vals = [f"{row[c]:.1f}" if pd.notna(row[c]) else "--" for c in cols]
            lines.append(f"| {ds} | {host} | " + " | ".join(vals) + " |")

        # Win counts & paired seed-level stats vs every baseline
        lines.append(f"\n### Paired seed-level deltas (`MNG-2p-s` minus baseline) on `{split_name}` (`{met}`)\n")
        lines.append("| Reference Baseline | Cell Wins | Held-out Wins | Mean Δ (cell, pp) | Median Δ (pp) | Paired Seed Mean ± SD (pp) |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        base_7 = ["HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "AvgLink-5C-s", "FINCH"]
        base_all = ["HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "AvgLink-5C-s", "Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C", "GCA-Agg-5C+R", "GANC-5C", "FINCH", "MNG-", "MNG-2p-orig"]

        # Seed-level pivot
        spiv = sub.pivot_table(index=["set", "host", "seed"], columns="method", values=met)
        ho_mask = [idx not in DEV_SET for idx in piv.index]
        for ref in base_all:
            if ref not in piv.columns:
                continue
            d_cell = (piv["MNG-2p-s"] - piv[ref]).dropna()
            d_ho = d_cell[[idx not in DEV_SET for idx in d_cell.index]]
            d_seed = (spiv["MNG-2p-s"] - spiv[ref]).dropna()
            lines.append(f"| {ref} | {(d_cell > 0).sum()}/{len(d_cell)} | {(d_ho > 0).sum()}/{len(d_ho)} | {d_cell.mean():+.2f} | {d_cell.median():+.2f} | {d_seed.mean():+.2f} ± {d_seed.std(ddof=1):.2f} |")

        # Best of 7 classic+5C baselines (incl fair AvgLink-5C-s) AND Best of ALL non-MNG (excl GANC vs incl GANC)
        for lbl, bset in [
            ("Best of 7 (HEAD..FINCH, fair Avg5s)", [b for b in base_7 if b in piv.columns]),
            ("Best of 10 (+SpAvg, GDL, GCA-Agg)", [b for b in base_7 + ["Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C"] if b in piv.columns]),
            ("Best of ALL 11 (+GANC-5C)", [b for b in base_7 + ["Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C", "GANC-5C"] if b in piv.columns]),
            ("Best of ALL 12 (+GCA-Agg+R, GANC)", [b for b in base_7 + ["Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C", "GCA-Agg-5C+R", "GANC-5C"] if b in piv.columns]),
        ]:
            bmax = piv[bset].max(axis=1)
            d_cell = piv["MNG-2p-s"] - bmax
            d_ho = d_cell[ho_mask]
            sbmax = spiv[bset].max(axis=1)
            d_seed = (spiv["MNG-2p-s"] - sbmax).dropna()
            lines.append(f"| **{lbl}** | **{(d_cell > 0).sum()}/{len(d_cell)}** | **{(d_ho > 0).sum()}/{len(d_ho)}** | **{d_cell.mean():+.2f}** | **{d_cell.median():+.2f}** | **{d_seed.mean():+.2f} ± {d_seed.std(ddof=1):.2f}** |")

    # =========================================================================
    # 1E. ROOM OVERFLOW & PRE-REASSIGNMENT AUDIT (REVIEW 2!)
    # =========================================================================
    lines.append("\n## 1E. Room-Overflow & Pre-Reassignment Audit on MNG-2p-s (D_U, 24 trained rows)\n")
    ov_sub = s1[(s1["split"] == "D_U") & (s1["method"] == "MNG-2p-s") & (s1["set"].isin(MAIN_DS)) & (s1["host"].isin(MAIN_HOSTS_TRAIN))].copy()
    ov_sub = ov_sub[~((ov_sub["set"] != "herb") & (ov_sub["host"] == "RLCD, 200 epochs"))]
    ov_cols = ["r_hat", "s_disp", "mult", "All", "pre_All", "All_kp", "pre_All_kp", "pre_contam", "post_contam", "reassign_changed_pct", "pre_overflow_anchor_pct", "overflow_anchor_pct", "overflow_excess_ratio"]
    ov_g = ov_sub.groupby("set")[ov_cols].mean()
    lines.append("| Dataset | r_hat | s | mult | Post All | Pre All | Post kp | Pre kp | Pre Contam% | Post Contam% | Changed% | Pre Ov% | Post Ov% | Ov Ratio |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ds, r in ov_g.iterrows():
        lines.append(f"| {ds} | {r['r_hat']:.2f} | {r['s_disp']:.2f} | {r['mult']:.2f} | {r['All']:.2f} | {r['pre_All']:.2f} | {r['All_kp']:.2f} | {r['pre_All_kp']:.2f} | {r['pre_contam']:.2f} | {r['post_contam']:.2f} | {r['reassign_changed_pct']:.2f} | {r['pre_overflow_anchor_pct']:.1f} | {r['overflow_anchor_pct']:.1f} | {r['overflow_excess_ratio']:.2f} |")
    r_all = ov_sub[ov_cols].mean()
    lines.append(f"| **MEAN** | {r_all['r_hat']:.2f} | {r_all['s_disp']:.2f} | {r_all['mult']:.2f} | {r_all['All']:.2f} | {r_all['pre_All']:.2f} | {r_all['All_kp']:.2f} | {r_all['pre_All_kp']:.2f} | {r_all['pre_contam']:.2f} | {r_all['post_contam']:.2f} | {r_all['reassign_changed_pct']:.2f} | {r_all['pre_overflow_anchor_pct']:.1f} | {r_all['overflow_anchor_pct']:.1f} | {r_all['overflow_excess_ratio']:.2f} |")

    # =========================================================================
    # 1F. HERBARIUM 200EP & TABLE 4 (DINO ViT-B/16)
    # =========================================================================
    lines.append("\n## 1F. Herbarium 19 (200ep, Image-Avg Micro All & Macro All)\n")
    h200 = s1[(s1["set"] == "herb") & (s1["host"].isin(["BaCon, 200 epochs", "SimGCD, 200 epochs", "RLCD, 200 epochs"])) & (s1["split"] == "D_U")]
    lines.append("| Host (200ep) | Method | Macro All | Micro All | All_kp | r_hat | s |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for (host, meth), gdf in h200.groupby(["host", "method"]):
        if meth in ["HEAD", "CW-5C", "AvgLink-5C-s", "Sparse-AvgLink-5C", "GANC-5C", "GCA-Agg-5C", "MNG-", "MNG-2p-orig", "MNG-2p-s"]:
            rh = f"{gdf['r_hat'].mean():.2f}" if gdf["r_hat"].notna().any() else "--"
            sd = f"{gdf['s_disp'].mean():.2f}" if gdf["s_disp"].notna().any() else "--"
            lines.append(f"| {host} | {meth} | {fmt_ms(gdf['All'])} | {fmt_ms(gdf['micro_All'])} | {fmt_ms(gdf['All_kp'])} | {rh} | {sd} |")

    lines.append("\n## 1G. Table 4 — DINO ViT-B/16 (Transductive Test without balanced prior, Inductive Test, D_U)\n")
    d1 = s1[s1["host"].str.contains("DINO ViT-B/16", na=False)]
    lines.append("| Dataset | Host | Split | HEAD | k-m | Avg5s | SpAvg | GANC | MNG- | MNG-2p-orig | MNG-2p-s |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (ds, host, sp), gdf in d1.groupby(["set", "host", "split"]):
        ms = {m: fmt_ms(gdf[gdf["method"] == m]["All"]) for m in ["HEAD", "k-means", "AvgLink-5C-s", "Sparse-AvgLink-5C", "GANC-5C", "MNG-", "MNG-2p-orig", "MNG-2p-s"]}
        lines.append(f"| {ds} | {host} | {sp} | " + " | ".join(ms.values()) + " |")

    # =========================================================================
    # 2. SUITE 2: UNIFIED TABLE 5 ABLATION (SINGLE DEFAULT PROTOCOL!)
    # =========================================================================
    lines.append("\n## 2. Unified Table 5 Ablation (Single Default Protocol: MNG-2p-s on D_U & Inductive Test)\n")
    s2["regime"] = np.where(s2["set"].isin(["in100", "c100ir100", "herb"]), "High-IR", "FG")
    piv2 = s2.groupby(["variant", "split", "regime"])["All"].mean().unstack(["split", "regime"])
    ref_row = piv2.loc["MNG-2p-s (default)"]
    lines.append("| Variant | D_U High-IR | D_U FG | IndTest High-IR | IndTest FG |")
    lines.append("|---|---:|---:|---:|---:|")
    order2 = ["MNG-2p-s (default)", "-MultiProto (C vs 5C)", "-VolRatio (raw links)", "-InternalVol (no W_aa)",
              "-Anchors&Room (K/N off)", "-RoomOnly (MNG-)", "-Jaccard (unit links)",
              "Room: Fixed 50/50", "Room: Link-ratio Eq.8", "Room: Two-Pass no-s"]
    for v in order2:
        if v not in piv2.index: continue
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
    # Summary on IR >= 10 (16 cells!)
    p3_hi = piv3[piv3.index.get_level_values(1) >= 10]
    best_classic_e3 = p3_hi[["k-means", "SSKM", "CW-5C", "AvgLink-5C-s (fair)"]].max(axis=1)
    d_orig = p3_hi["MNG-2p-orig"] - best_classic_e3
    d_new = p3_hi["MNG-2p-s"] - best_classic_e3
    lines.append(f"\n**E3 IR >= 10 summary (16 cells) vs best of (k-m, SSKM, CW-5C, fair AvgLink-5C-s):**")
    lines.append(f"- Old `MNG-2p-orig`: wins **{(d_orig > 0).sum()}/16**, mean **{d_orig.mean():+.2f} pp**")
    lines.append(f"- New `MNG-2p-s`: wins **{(d_new > 0).sum()}/16**, mean **{d_new.mean():+.2f} pp** (vs `AvgLink-5C-s` alone: **{(p3_hi['MNG-2p-s'] > p3_hi['AvgLink-5C-s (fair)']).sum()}/16**, mean **{(p3_hi['MNG-2p-s'] - p3_hi['AvgLink-5C-s (fair)']).mean():+.2f} pp**; vs `GANC-5C`: **{(p3_hi['MNG-2p-s'] > p3_hi['GANC-5C']).sum()}/16**, mean **{(p3_hi['MNG-2p-s'] - p3_hi['GANC-5C']).mean():+.2f} pp**)\n")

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
    lines.append("\n## 5. Detailed Runtime & Peak Memory Breakdown (Table 6)\n")
    lines.append("| Dataset | N_u | C | Method | 5C k-m (s) | Graph (s) | Pass1 (s) | Pass2 (s) | FB (s) | Total (s) | Peak RAM (MB) | Peak VRAM (MB) |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in s5.iterrows():
        lines.append(f"| {r['dataset']} | {r['N_u']} | {r['C']} | {r['method']} | {r['t_micro5c']:.3f} | {r['t_graph']:.3f} | {r['t_pass1']:.3f} | {r['t_pass2']:.3f} | {r['t_fallback']:.3f} | **{r['t_total']:.3f}** | {r['peak_ram_mb']:.1f} | {r['peak_vram_mb']:.1f} |")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
