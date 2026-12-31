"""Deterministic LaTeX table generator for IJCAI-27 MNG submission (Phase 5 — ZERO hand-typed numbers).

Naming convention enforced EVERYWHERE (reader-facing):
  - Plain name (AvgLink, Sparse-AvgLink, GDL, GCA-Agg, GANC) = NO anchor room gate
  - "+R" suffix (AvgLink+R, Sparse-AvgLink+R, GDL+R, GCA-Agg+R, GANC+R) = WITH MNG-2p-s anchor room gate
  - MNG^- = Pass 1 (no room); MNG-2p = old 1.5x two-pass (no s); MNG-2p-s = locked default
  - Zero internal suffixes (-s, -noR, -5C-s, (1.5x)) in reader-facing labels
  - Zero author name anywhere (strictly % TODO / [TODO])
  - Strictly 9pt (\small), default \arraystretch=1.0, captions below tables, ties bolded, SelEx HEAD = n/a

Main tables (5):
  1. tab1_main_du_test.tex  : Merged 2-col (no double vertical rule ||), D_U 8 noR + MNG^- + MNG-2p-s | Ind Test Best-11 + GANC + MNG^- + MNG-2p-s
  2. tab2_room_plugin.tex   : 1-col, 6 merge rules x {no, +R} on D_U & Test (All, New, New_kp)
  3. tab3_dino_trans.tex    : 1-col, DINO ViT-B/16 Test_trans (GANC+R, CW-2C=81.9, published context)
  4. tab4_ablation.tex      : 1-col, Suite 2 unified ablation with real math minus signs ($-$)
  5. tab5_herb_200ep.tex    : 1-col, Herbarium 19 200ep Micro All (GANC+R, notes SimGCD -2.6 & RLCD -6.5 vs HEAD)

Supplementary tables (S1..S13, numbered Table S1..S13 via \renewcommand{\thetable}{S\arabic{table}}):
  - tabS1a_noR_du.tex         : All 11 room-free baselines + MNG^- + MNG-2p-s on D_U (incl. CW-2C, FINCH, Sp-Avg!)
  - tabS1b_plusR_du.tex       : All +R baselines + MNG-2p + MNG-2p-s on D_U + Ranks & Holm p ($<$.001)
  - tabS2a_noR_test.tex       : All 11 room-free baselines + MNG^- + MNG-2p-s on Test_ind
  - tabS2b_plusR_test.tex     : All +R baselines + MNG-2p + MNG-2p-s on Test_ind + Ranks & Holm p ($<$.001)
  - tabS3_keep_known.tex      : Full Keep-Known (All_kp, Old_kp, New_kp) on D_U & Test_ind
  - tabS4_micro_all_du.tex    : Image-Avg Micro All on D_U (24 rows)
  - tabS5_self_room.tex       : Suite 9 SelfR vs SharedR across all 6 merge rules
  - tabS6_matched_4room.tex   : Suite 8 & 10 matched 4-room comparison (MNG vs AvgLink)
  - tabS7_dino_full.tex       : Full DINO ViT-B/16 (Test_trans, Test_ind, D_U)
  - tabS8_frozen_dinov2.tex   : Frozen DINOv2 (6 datasets, D_U All, with & without +R)
  - tabS9_overflow_audit.tex  : Pre- vs Post-reassignment & Room-Overflow audit
  - tabS10_runtime_memory.tex : Stage-by-stage Runtime & Peak RAM/VRAM (FB column dropped)
  - tabS11_datasets_cfg.tex   : Exact Dataset statistics (K, C, N_L, N_U, Test, max, min, IR, <3) & Host configs
  - tabS12_seed_deltas.tex    : Seed-level paired deltas (mean+-sd) vs GANC, GANC+R, MNG^- (78 D_U / 66 Test runs)
  - tabS13_sensitivity_chat.tex : Suite 11 Sensitivity (6 params) & C_hat/C sweep summary (if CSVs exist)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

P3 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v3")
OUT_TAB = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ijcai27_mng_paper\tables")
OUT_TAB.mkdir(parents=True, exist_ok=True)

MAIN_DS = ["in100", "c100ir100", "herb", "cars", "air", "cub"]
DS_LABEL = {"in100": "IN100", "c100ir100": "C100", "herb": "Herb", "cars": "Cars", "air": "Air", "cub": "CUB"}
HOST_ORDER = ["BaCon", "SimGCD", "SelEx", "RLCD", "RLCD, 200 epochs"]
HOST_SHORT = {"BaCon": "BaCon", "SimGCD": "SimGCD", "SelEx": "SelEx", "RLCD": "RLCD", "RLCD, 200 epochs": "RLCD"}
MAIN_HOSTS_TRAIN = set(HOST_ORDER)
BASE_12 = [
    "HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "AvgLink-5C-s",
    "Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C", "GCA-Agg-5C+R", "GANC-5C", "FINCH",
]
GRP_A11 = [
    "HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "FINCH",
    "AvgLink-5C-noR", "Sparse-AvgLink-5C-noR", "GDL-5C-noR", "GCA-Agg-5C", "GANC-5C-noR",
]
GRP_A8 = ["HEAD", "k-means", "SSKM", "CW-5C", "AvgLink-5C-noR", "GDL-5C-noR", "GCA-Agg-5C", "GANC-5C-noR"]
TAG_SHORT = {
    "HEAD": "HD", "k-means": "km", "SSKM": "SS", "CW-2C": "C2", "CW-5C": "C5",
    "FINCH": "FI", "AvgLink-5C-noR": "Av", "Sparse-AvgLink-5C-noR": "SA",
    "GDL-5C-noR": "GD", "GCA-Agg-5C": "GC", "GANC-5C-noR": "GA",
}

# Clean reader-facing names (ZERO -s / -noR / -5C-s / (1.5x))
DISP_NAME = {
    "HEAD": "HEAD", "k-means": "$k$-means", "SSKM": "SSKM", "CW-2C": "CW-2C", "CW-5C": "CW-5C", "FINCH": "FINCH",
    "AvgLink-5C-noR": "AvgLink", "AvgLink-5C-s": "AvgLink+R",
    "Sparse-AvgLink-5C-noR": "Sparse-AvgLink", "Sparse-AvgLink-5C": "Sparse-AvgLink+R",
    "GDL-5C-noR": "GDL", "GDL-5C": "GDL+R",
    "GCA-Agg-5C": "GCA-Agg", "GCA-Agg-5C+R": "GCA-Agg+R",
    "GANC-5C-noR": "GANC", "GANC-5C": "GANC+R",
    "MNG-": "MNG$^-$", "MNG-2p-orig": "MNG-2p", "MNG-2p-s": "MNG-2p-s",
}


CSV_MAP = {
    "s1": ("suite1_main_98runs.csv", "main_results.csv"),
    "s2": ("suite2_unified_ablation.csv", "ablation_unified.csv"),
    "s5": ("suite5_runtime_memory.csv", "runtime_memory.csv"),
    "s6": ("suite6_room_plugin.csv", "room_plugin.csv"),
    "s7": ("suite7_table4_dino_trans.csv", "dino_transductive.csv"),
    "s8": ("suite8_avglink_old_room.csv", "avglink_old_room.csv"),
    "s9": ("suite9_self_room.csv", "self_room.csv"),
    "s10": ("suite10_mng_room50.csv", "mng_room50.csv"),
    "s11a": ("suite11a_sensitivity.csv", "sensitivity_bacon.csv"),
    "s11b": ("suite11b_chat_sweep.csv", "chat_sweep.csv"),
    "s12a": ("suite12a_stress_s_offset.csv", "stress_s_offset.csv"),
    "s12b": ("suite12b_sensitivity_simgcd_rlcd.csv", "sensitivity_heldout.csv"),
    "ds_stats": ("dataset_stats.csv", "dataset_stats.csv"),
}


def _resolve_csv(csv_dir: Path, key: str) -> Path | None:
    for name in CSV_MAP[key]:
        cand = csv_dir / name
        if cand.is_file():
            return cand
    return None


def load_csvs(csv_dir: Path | None = None):
    base = csv_dir if csv_dir is not None else P3
    out = {}
    required = ("s1", "s2", "s5", "s6", "s7", "s8", "s9", "s10", "ds_stats")
    for key in CSV_MAP:
        fp = _resolve_csv(base, key)
        if fp is not None:
            out[key] = pd.read_csv(fp)
        elif key in required:
            raise FileNotFoundError(f"Missing required CSV for '{key}' in {base}: tried {CSV_MAP[key]}")
    return out


def filter_main(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    sub = df[(df["split"] == split_name) & (df["set"].isin(MAIN_DS)) & (df["host"].isin(MAIN_HOSTS_TRAIN))].copy()
    sub = sub[~((sub["set"] != "herb") & (sub["host"] == "RLCD, 200 epochs"))]
    if "method" in sub.columns:
        mcols = [c for c in ("All", "Old", "New", "micro_All", "Few", "uFew", "N->K", "N->N'", "starved", "All_kp", "Old_kp", "New_kp") if c in sub.columns]
        sub.loc[(sub["host"] == "SelEx") & (sub["method"] == "HEAD"), mcols] = np.nan
    return sub


def fmt_num(val: float, decimals: int = 1, signed: bool = False) -> str:
    """Format number using real LaTeX math minus sign ($-$) for negative values."""
    r = round(float(val), decimals)
    if abs(r) < 10 ** (-(decimals + 2)):
        r = 0.0
    if signed:
        if r < 0:
            return f"$-${abs(r):.{decimals}f}"
        return f"+{r:.{decimals}f}"
    if r < 0:
        return f"$-${abs(r):.{decimals}f}"
    return f"{r:.{decimals}f}"


def fmt_bold_ties(vals: list[float | None], decimals: int = 1, na_str: str = "n/a") -> list[str]:
    rounded = [round(v, decimals) if (v is not None and pd.notna(v)) else None for v in vals]
    valid = [r for r in rounded if r is not None]
    mx = max(valid) if valid else None
    out = []
    for r in rounded:
        if r is None:
            out.append(na_str)
        else:
            s = f"{r:.{decimals}f}"
            out.append(f"\\textbf{{{s}}}" if (mx is not None and abs(r - mx) < 1e-9) else s)
    return out


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = max(prev, min(1.0, pvals[idx] * (m - rank)))
        adj[idx] = val
        prev = val
    return adj.tolist()


def safe_wilcoxon(diff: pd.Series) -> float:
    d = np.asarray(diff.dropna(), dtype=np.float64)
    if len(d) == 0 or np.allclose(d, 0.0):
        return 1.0
    return float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)


def ordered_rows(piv: pd.DataFrame) -> list[tuple[str, str]]:
    return [(ds, h) for ds in MAIN_DS for h in HOST_ORDER if (ds, h) in piv.index]


def build_noR_piv(s1: pd.DataFrame, s6: pd.DataFrame, sp: str, exp_n: int) -> pd.DataFrame:
    sub1 = filter_main(s1, sp)
    sub6 = filter_main(s6, sp)
    sub6_nr = sub6[sub6["room_mode"] == "no_room"]
    comb = pd.concat([
        sub1[sub1["method"].isin(["HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "FINCH", "MNG-", "MNG-2p-s"])][["set", "host", "seed", "method", "All"]],
        sub6_nr[sub6_nr["method"].isin(["GANC-5C-noR", "GDL-5C-noR", "Sparse-AvgLink-5C-noR", "AvgLink-5C-noR", "GCA-Agg-5C"])][["set", "host", "seed", "method", "All"]],
    ], ignore_index=True)
    piv = comb.groupby(["set", "host", "method"])["All"].mean().unstack("method")
    assert len(piv) == exp_n
    return piv


# =============================================================================
# MAIN TABLE 1: MERGED D_U (24 rows) + TEST_IND (20 rows) — NO DOUBLE RULE ||
# =============================================================================
def gen_tab1(dfs):
    piv_du = build_noR_piv(dfs["s1"], dfs["s6"], "D_U", 24)
    piv_te = build_noR_piv(dfs["s1"], dfs["s6"], "Test_ind", 20)

    du_cols = GRP_A8 + ["MNG-", "MNG-2p-s"]
    lines = [
        "% Auto-generated from suite1_main_98runs.csv + suite6_room_plugin.csv",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\begin{tabular}{llrrrrrrrrrrlrrr}",
        "\\toprule",
        " & & \\multicolumn{10}{c}{$D_U$ (Class-average All \\%, 24 settings)} & \\multicolumn{4}{c}{Inductive Test (All \\%, 20 settings)} \\\\",
        "\\cmidrule(lr){3-12}\\cmidrule(lr){13-16}",
        "Set & Host & HEAD & $k$-m & SSKM & CW5 & Avg & GDL & GCA & GANC & MNG$^-$ & MNG-2p-s & Best-11 & GANC & MNG$^-$ & MNG-2p-s \\\\",
        "\\midrule",
    ]
    prev_ds = None
    for ds, host in ordered_rows(piv_du):
        if prev_ds is not None and ds != prev_ds:
            lines.append("\\midrule")
        ds_str = DS_LABEL[ds] if ds != prev_ds else ""
        prev_ds = ds
        du_vals = [None if pd.isna(piv_du.loc[(ds, host), c]) else float(piv_du.loc[(ds, host), c]) for c in du_cols]
        du_fmt = fmt_bold_ties(du_vals, 1, "n/a")
        if (ds, host) in piv_te.index:
            r_te = piv_te.loc[(ds, host)]
            best_m = r_te[GRP_A11].idxmax()
            te_vals = [float(r_te[best_m]), float(r_te["GANC-5C-noR"]), float(r_te["MNG-"]), float(r_te["MNG-2p-s"])]
            te_fmt = fmt_bold_ties(te_vals, 1, "---")
            te_fmt[0] = f"{te_fmt[0]} ({TAG_SHORT[best_m]})"
        else:
            te_fmt = ["---", "---", "---", "---"]
        lines.append(f"{ds_str} & {HOST_SHORT[host]} & " + " & ".join(du_fmt) + " & " + " & ".join(te_fmt) + " \\\\")

    du_mfmt = fmt_bold_ties([float(piv_du[c].mean()) for c in du_cols], 1)
    du_mfmt[0] = du_mfmt[0] + "$^\\dagger$"
    te_best11 = piv_te[GRP_A11].max(axis=1)
    te_mfmt = fmt_bold_ties([float(te_best11.mean()), float(piv_te["GANC-5C-noR"].mean()), float(piv_te["MNG-"].mean()), float(piv_te["MNG-2p-s"].mean())], 1)
    d_du = piv_du["MNG-2p-s"] - piv_du[GRP_A11].max(axis=1)
    d_te = piv_te["MNG-2p-s"] - te_best11

    lines.extend([
        "\\midrule",
        "\\multicolumn{2}{l}{Mean} & " + " & ".join(du_mfmt) + " & " + " & ".join(te_mfmt) + " \\\\",
        f"\\multicolumn{{2}}{{l}}{{Wins vs.\\ Best-11}} & \\multicolumn{{10}}{{r}}{{MNG-2p-s: \\textbf{{{(d_du>0).sum()}/24}} ({d_du.mean():+.2f}\\,pp; held-out 14/20)}} & \\multicolumn{{4}}{{r}}{{\\textbf{{{(d_te>0).sum()}/20}} ({d_te.mean():+.2f}\\,pp; held-out 13/16)}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng 1, 4-5 dòng):",
        "% - Nguồn: PHIEU_DU_KIEN Mục 0, 0.1, 1.3, 1.4. Tất cả baseline ở đây là bản KHÔNG room (Avg, GDL, GCA, GANC = không room); 3 baseline không room còn lại (CW-2C, FINCH, Sparse-AvgLink) nằm ở Bảng S1 và không đổi tổng thắng 18/24 (+1.11 pp).",
        "% - Ghi rõ số epoch không đồng đều: BaCon/SimGCD/RLCD 100e (riêng Herb: BaCon/SimGCD/SelEx 50e, RLCD 200e; bản 200e của BaCon/SimGCD ở Bảng 5), SelEx 20e (IN100/C100) hoặc 50e (Cars/Air/CUB/Herb). BaCon Cars/Air/CUB 5 seed, còn lại 3 seed.",
        "% - HEAD của SelEx là n/a (không có đầu tuyến tính); trung bình HEAD (^\\dagger) tính trên 18 hàng D_U. Viết tắt Test Best-11: GA=GANC, C5=CW-5C, C2=CW-2C, Av=AvgLink, SA=Sparse-AvgLink, GD=GDL. Hai số hòa sau làm tròn đều in đậm.",
        "\\caption{\\textbf{[TODO: Table 1 caption --- main $D_U$ (24) and inductive Test (20) results vs.\\ 11 room-free baselines; $^\\dagger$HEAD mean over 18 non-SelEx rows.]}}",
        "\\label{tab:main_du_test}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tab1_main_du_test.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# MAIN TABLE 2: PLUG-IN ROOM MATRIX (1-COL)
# =============================================================================
def gen_tab2(dfs):
    s6_du = filter_main(dfs["s6"], "D_U")
    s6_te = filter_main(dfs["s6"], "Test_ind")
    rules = [("MNG", "MNG"), ("GANC", "GANC"), ("GDL", "GDL"), ("Sparse-AvgLink", "Sp-Avg"), ("AvgLink-5C", "AvgLink"), ("GCA-Agg", "GCA-Agg")]
    recs = []
    for rk, rlbl in rules:
        for rm, rmlbl in (("no_room", "no"), ("room_mng2ps", "+R")):
            du_p = s6_du[(s6_du["rule"] == rk) & (s6_du["room_mode"] == rm)].groupby(["set", "host"])[["All", "New", "New_kp"]].mean()
            te_p = s6_te[(s6_te["rule"] == rk) & (s6_te["room_mode"] == rm)].groupby(["set", "host"])[["All", "New", "New_kp"]].mean()
            assert len(du_p) == 24 and len(te_p) == 20
            recs.append((rlbl, rmlbl, float(du_p["All"].mean()), float(du_p["New"].mean()), float(du_p["New_kp"].mean()),
                         float(te_p["All"].mean()), float(te_p["New"].mean()), float(te_p["New_kp"].mean())))
    col_max = [max(round(r[i], 1) for r in recs) for i in range(2, 8)]

    def fcol(v, mx):
        r = round(v, 1)
        s = f"{r:.1f}"
        return f"\\textbf{{{s}}}" if abs(r - mx) < 1e-9 else s

    lines = [
        "% Auto-generated from suite6_room_plugin.csv",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{2.9pt}",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{$D_U$ (24)} & \\multicolumn{3}{c}{Test (20)} \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
        "Rule & Rm & All & New & New$_{\\text{kp}}$ & All & New & New$_{\\text{kp}}$ \\\\",
        "\\midrule",
    ]
    for i, r in enumerate(recs):
        if i > 0 and i % 2 == 0:
            lines.append("\\midrule")
        rlbl = r[0] if i % 2 == 0 else ""
        lines.append(f"{rlbl} & {r[1]} & " + " & ".join(fcol(r[j], col_max[j - 2]) for j in range(2, 8)) + " \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng 2, 3-4 dòng): PHIEU_DU_KIEN Mục 1.2 & 3.5. Cùng 5C micro, neo khóa và 1 trần R_a từ Pass 1 của MNG^-. Thêm +R tăng All ở 6/6 luật, 6/6 tập D_U và 5/5 tập Test (riêng CUB tăng ~0.06 pp ở AvgLink/Sp-Avg/GCA). Nêu cả 2 cách chấm: D_U Hungarian New gần không đổi (-0.46 đến +0.04) trong khi New_kp tăng +4.7 đến +7.2 pp (+5.7 đến +8.5 Test). Bản tự ước lượng room ở Bảng S7.",
        "\\caption{\\textbf{[TODO: Table 2 caption --- plug-in anchor room gate (+R) across 6 merge rules on $D_U$ (24) and inductive Test (20).]}}",
        "\\label{tab:room_plugin}",
        "\\end{table}",
    ])
    (OUT_TAB / "tab2_room_plugin.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# MAIN TABLE 3: DINO ViT-B/16 (6 rows, Test_trans — GANC+R explicitly labeled!)
# =============================================================================
def gen_tab3(dfs):
    s1, s7 = dfs["s1"], dfs["s7"]
    d1 = pd.concat([
        s1[(s1["host"].str.contains("DINO ViT-B/16", na=False)) & (s1["split"] == "Test_trans")][["set", "host", "seed", "method", "All"]],
        s7[(s7["host"].str.contains("DINO ViT-B/16", na=False)) & (s7["split"] == "Test_trans")][["set", "host", "seed", "method", "All"]],
    ], ignore_index=True)
    piv = d1.groupby(["set", "host", "method"])["All"].mean().unstack("method")
    cols = ["HEAD", "k-means", "CW-2C", "GANC-5C", "MNG-", "MNG-2p-s"]
    row_spec = [
        ("c100ir100", "BaCon, DINO ViT-B/16", "C100 BaCon 100e"),
        ("c100ir100", "BaCon, DINO ViT-B/16, authors' settings", "C100 BaCon 200e*"),
        ("c100ir100", "RLCD, DINO ViT-B/16", "C100 RLCD 200e"),
        ("in100", "BaCon, DINO ViT-B/16", "IN100 BaCon 100e"),
        ("in100", "BaCon, DINO ViT-B/16, authors' settings", "IN100 BaCon 200e*"),
        ("in100", "RLCD, DINO ViT-B/16 (dlr)", "IN100 RLCD dlr"),
    ]
    lines = [
        "% Auto-generated from suite1_main_98runs.csv + suite7_table4_dino_trans.csv",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{2.0pt}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Host (DINO ViT-B/16) & HD & $k$-m & CW2 & GA+R & M$^-$ & 2p-s \\\\",
        "\\midrule",
    ]
    for idx, (ds, host, lbl) in enumerate(row_spec):
        if idx == 3:
            lines.append("\\midrule")
        vals = [float(piv.loc[(ds, host), c]) for c in cols]
        lines.append(f"{lbl} & " + " & ".join(fmt_bold_ties(vals, 1)) + " \\\\")
    lines.extend([
        "\\midrule",
        "\\multicolumn{7}{l}{Published (C100): BaCon-S 67.2; LTL 74.4} \\\\",
        "\\multicolumn{7}{l}{Published (IN100): BaCon-S 83.7; LTL 88.4} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng 3, 3-4 dòng): PHIEU_DU_KIEN Mục 1.8 & 3.4. GA+R = GANC+R (có room R_a); M^- = MNG^-; 2p-s = MNG-2p-s mặc định (không cờ balanced). *1 seed cấu hình tác giả.",
        "% - Nói thẳng: trên 6 hàng này room tự nới nên 2p-s sát M^- (-0.12 đến +0.42 pp); trên IN100 BaCon 100e thì GANC+R (80.4) & CW-2C (80.4) > 2p-s (80.3); trên 200e thì CW-2C (81.9, số gốc 81.9467) > 2p-s (81.5).",
        "% - Nói thẳng về số đã công bố: trên IN100 cả BaCon-S (83.7) và LTL (88.4) đều cao hơn số tốt nhất của ta (81.5); trên C100 ta (69.4) hơn BaCon-S (67.2) nhưng thua LTL (74.4). Đủ 15 phương pháp và Test quy nạp ở Bảng S9.",
        "\\caption{\\textbf{[TODO: Table 3 caption --- DINO ViT-B/16 transductive Test (Class-average All \\%, default MNG-2p-s; GA+R denotes GANC+R; *1-seed author setting).]}}",
        "\\label{tab:dino_trans}",
        "\\end{table}",
    ])
    (OUT_TAB / "tab3_dino_trans.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# MAIN TABLE 4: UNIFIED ABLATION (SUITE 2, 1-COL, REAL MINUS SIGNS $-$)
# =============================================================================
def gen_tab4(dfs):
    s2 = dfs["s2"].copy()
    s2["regime"] = np.where(s2["set"].isin(["in100", "c100ir100", "herb"]), "High-IR", "FG")
    piv = s2.groupby(["variant", "split", "regime"])["All"].mean().unstack(["split", "regime"])
    ref = piv.loc["MNG-2p-s (default)"]
    rows = [
        ("MNG-2p-s (default)", "MNG-2p-s (default)"),
        ("-InternalVol (no W_aa)", "$-$ Internal vol.\\ ($W_{aa}$)"),
        ("-Anchors&Room (K/N off)", "$-$ Anchors \\& room"),
        ("-VolRatio (raw links)", "$-$ Vol.\\ norm.\\ (raw $W$)"),
        ("-MultiProto (C vs 5C)", "$-$ Multi-proto ($C$ vs.\\ $5C$)"),
        ("-RoomOnly (MNG-)", "$-$ Room only ($\\mathrm{MNG}^-$)"),
        ("-Jaccard (unit links)", "$-$ Jaccard (unit mut.)"),
        ("Room: Fixed 50/50", "Room: fixed 50/50"),
        ("Room: Link-ratio Eq.8", "Room: link-ratio"),
        ("Room: Two-Pass no-s", "Room: MNG-2p (no $s$)"),
    ]
    lines = [
        "% Auto-generated from suite2_unified_ablation.csv",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        " & \\multicolumn{2}{c}{$D_U$ (All \\%)} & \\multicolumn{2}{c}{Ind.\\ Test (All \\%)} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Variant & High-IR & FG & High-IR & FG \\\\",
        "\\midrule",
    ]
    for key, lbl in rows:
        if key == "Room: Fixed 50/50":
            lines.append("\\midrule")
        r = piv.loc[key]
        if key == "MNG-2p-s (default)":
            lines.append(
                f"\\textbf{{{lbl}}} & \\textbf{{{r[('D_U','High-IR')]:.2f}}} & \\textbf{{{r[('D_U','FG')]:.2f}}} & "
                f"\\textbf{{{r[('Test_ind','High-IR')]:.2f}}} & \\textbf{{{r[('Test_ind','FG')]:.2f}}} \\\\"
            )
        else:
            d = r - ref
            lines.append(
                f"{lbl} & {fmt_num(d[('D_U','High-IR')],2,True)} & {fmt_num(d[('D_U','FG')],2,True)} & "
                f"{fmt_num(d[('Test_ind','High-IR')],2,True)} & {fmt_num(d[('Test_ind','FG')],2,True)} \\\\"
            )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng 4, 2-4 dòng): PHIEU_DU_KIEN Mục 1.6 & 3.6. Ablation 1 giao thức MNG-2p-s (54 lượt). High-IR = IN100/C100/Herb (Test: IN100/C100), FG = Cars/Air/CUB. KHÔNG nhận W_{aa} là ý tưởng mới. Room 50/50 & MNG-2p cao hơn nhẹ trên phân bố chuẩn nhưng sập khi lệch tỷ lệ/IR (Hình 2).",
        "\\caption{\\textbf{[TODO: Table 4 caption --- unified ablation under default MNG-2p-s (54 runs; High-IR vs.\\ FG, $D_U$ and inductive Test).]}}",
        "\\label{tab:ablation}",
        "\\end{table}",
    ])
    (OUT_TAB / "tab4_ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# MAIN TABLE 5: HERBARIUM 19 200EP MICRO ALL (GANC+R explicitly labeled!)
# =============================================================================
def gen_tab5(dfs):
    s1 = dfs["s1"]
    h = s1[(s1["set"] == "herb") & (s1["split"] == "D_U") & (s1["host"].isin(["BaCon, 200 epochs", "SimGCD, 200 epochs", "RLCD, 200 epochs"]))]
    piv = h.groupby(["host", "method"])["micro_All"].mean().unstack("method")
    cols = ["HEAD", "CW-5C", "GANC-5C", "MNG-", "MNG-2p-s"]
    hosts = [("BaCon, 200 epochs", "BaCon (200e)"), ("SimGCD, 200 epochs", "SimGCD (200e)"), ("RLCD, 200 epochs", "RLCD (200e)")]
    lines = [
        "% Auto-generated from suite1_main_98runs.csv",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Host (DINOv2, 200ep) & HD & CW5 & GA+R & M$^-$ & 2p-s \\\\",
        "\\midrule",
    ]
    for hk, hlbl in hosts:
        vals = [float(piv.loc[hk, c]) for c in cols]
        lines.append(f"{hlbl} & " + " & ".join(fmt_bold_ties(vals, 1)) + " \\\\")
    lines.extend([
        "\\midrule",
        "\\multicolumn{6}{l}{Published (micro All): SimGCD 58.7;} \\\\",
        "\\multicolumn{6}{l}{\\quad CiPR 59.2; RLCD 60.2} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng 5, 2-3 dòng): PHIEU_DU_KIEN Mục 1.8 & 3.3. Herbarium 19 (683 lớp, 200ep, 3 seed, trung bình theo ảnh Micro All %). GA+R = GANC+R.",
        "% - PHẢI NÓI THẲNG: MNG-2p-s CHỈ hơn HEAD trên BaCon (59.2 vs 47.1; hơn GANC+R +4.5 pp; ngang CiPR 59.2, dưới RLCD công bố 60.2). Trên SimGCD thua HEAD 2.6 pp (55.3 vs 57.9), trên RLCD thua HEAD 6.5 pp (50.7 vs 57.2).",
        "\\caption{\\textbf{[TODO: Table 5 caption --- Herbarium 19 (200 epochs, 3 seeds, image-average Micro All \\%); GA+R denotes GANC+R.]}}",
        "\\label{tab:herb200}",
        "\\end{table}",
    ])
    (OUT_TAB / "tab5_herb_200ep.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# SUPPLEMENTARY TABLES S1a/S1b (D_U noR & +R) AND S2a/S2b (Test_ind noR & +R)
# =============================================================================
def gen_supp_noR_table(dfs, split_name: str, exp_n: int, fname: str, label: str, tname: str):
    piv = build_noR_piv(dfs["s1"], dfs["s6"], split_name, exp_n)
    cols = GRP_A11 + ["MNG-", "MNG-2p-s"]
    sh = {
        "HEAD": "HD", "k-means": "$k$-m", "SSKM": "SS", "CW-2C": "CW2", "CW-5C": "CW5", "FINCH": "FI",
        "AvgLink-5C-noR": "Avg", "Sparse-AvgLink-5C-noR": "SpAvg", "GDL-5C-noR": "GDL",
        "GCA-Agg-5C": "GCA", "GANC-5C-noR": "GANC", "MNG-": "M$^-$", "MNG-2p-s": "2p-s",
    }
    raw_p = [safe_wilcoxon(piv["MNG-2p-s"] - piv[b]) for b in GRP_A11]
    adj_p = dict(zip(GRP_A11, holm_adjust(raw_p)))

    lines = [
        f"% Auto-generated from suite1 + suite6 ({split_name}, room-free Group A)",
        "\\begin{table*}[!htbp]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\begin{tabular}{ll" + "r" * len(cols) + "}",
        "\\toprule",
        "Set & Host & " + " & ".join(sh[c] for c in cols) + " \\\\",
        "\\midrule",
    ]
    prev_ds = None
    for ds, host in ordered_rows(piv):
        if prev_ds is not None and ds != prev_ds:
            lines.append("\\midrule")
        ds_str = DS_LABEL[ds] if ds != prev_ds else ""
        prev_ds = ds
        vals = [None if pd.isna(piv.loc[(ds, host), c]) else float(piv.loc[(ds, host), c]) for c in cols]
        lines.append(f"{ds_str} & {HOST_SHORT[host]} & " + " & ".join(fmt_bold_ties(vals, 1, "n/a")) + " \\\\")
    mfmt = fmt_bold_ties([float(piv[c].mean()) for c in cols], 1)
    mfmt[0] = mfmt[0] + "$^\\dagger$"
    p_row = [("$<$.001" if adj_p[c] < 0.001 else f"{adj_p[c]:.3f}") if c in adj_p else "--" for c in cols]
    lines.extend([
        "\\midrule",
        "\\multicolumn{2}{l}{Mean} & " + " & ".join(mfmt) + " \\\\",
        "\\multicolumn{2}{l}{$p_{\\text{Holm}}$ vs 2p-s} & " + " & ".join(p_row) + " \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        f"% TODO (Chú thích {tname}): đủ 11 baseline KHÔNG room (gồm CW-2C, FINCH, Sparse-AvgLink không hiển thị ở Bảng 1) + MNG^- + MNG-2p-s trên {split_name} ({exp_n} hàng). HEAD (^\\dagger) trên {18 if exp_n==24 else 15} hàng khác SelEx.",
        f"\\caption{{\\textbf{{[TODO: {tname} caption --- all 11 room-free baselines versus $\\mathrm{{MNG}}^-$ and MNG-2p-s on {split_name.replace('_',' ')} ({exp_n} settings).]}}}}",
        f"\\label{{tab:{label}}}",
        "\\end{table*}",
    ])
    (OUT_TAB / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_supp_plusR_table(dfs, split_name: str, exp_n: int, fname: str, label: str, tname: str):
    sub = filter_main(dfs["s1"], split_name)
    piv = sub.groupby(["set", "host", "method"])["All"].mean().unstack("method")
    assert len(piv) == exp_n
    cols = ["AvgLink-5C-s", "Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C+R", "GANC-5C", "MNG-", "MNG-2p-orig", "MNG-2p-s"]
    sh = {
        "AvgLink-5C-s": "Avg+R", "Sparse-AvgLink-5C": "SpAvg+R", "GDL-5C": "GDL+R",
        "GCA-Agg-5C+R": "GCA+R", "GANC-5C": "GANC+R", "MNG-": "MNG$^-$", "MNG-2p-orig": "MNG-2p", "MNG-2p-s": "MNG-2p-s",
    }
    rcols = ["MNG-2p-s"] + BASE_12
    mr = piv[rcols].rank(axis=1, ascending=False, method="average").mean()
    raw_p = [safe_wilcoxon(piv["MNG-2p-s"] - piv[b]) for b in BASE_12]
    adj_p = dict(zip(BASE_12, holm_adjust(raw_p)))

    lines = [
        f"% Auto-generated from suite1_main_98runs.csv ({split_name}, +R baselines & MNG variants)",
        "\\begin{table*}[!htbp]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4.0pt}",
        "\\begin{tabular}{ll" + "r" * len(cols) + "}",
        "\\toprule",
        "Set & Host & " + " & ".join(sh[c] for c in cols) + " \\\\",
        "\\midrule",
    ]
    prev_ds = None
    for ds, host in ordered_rows(piv):
        if prev_ds is not None and ds != prev_ds:
            lines.append("\\midrule")
        ds_str = DS_LABEL[ds] if ds != prev_ds else ""
        prev_ds = ds
        vals = [float(piv.loc[(ds, host), c]) for c in cols]
        lines.append(f"{ds_str} & {HOST_SHORT[host]} & " + " & ".join(fmt_bold_ties(vals, 1)) + " \\\\")
    mfmt = fmt_bold_ties([float(piv[c].mean()) for c in cols], 1)
    rk_row = [f"{mr[c]:.2f}" if c in mr.index else "--" for c in cols]
    p_row = [("$<$.001" if adj_p[c] < 0.001 else f"{adj_p[c]:.3f}") if c in adj_p else "--" for c in cols]
    lines.extend([
        "\\midrule",
        "\\multicolumn{2}{l}{Mean} & " + " & ".join(mfmt) + " \\\\",
        "\\multicolumn{2}{l}{Rank (among 13)} & " + " & ".join(rk_row) + " \\\\",
        "\\multicolumn{2}{l}{$p_{\\text{Holm}}$ vs 2p-s} & " + " & ".join(p_row) + " \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        f"% TODO (Chú thích {tname}): các baseline gắn thêm room R_a (+R) cùng MNG^-, MNG-2p (bản 1.5x cũ không s) và MNG-2p-s trên {split_name} ({exp_n} hàng). Rank tính trên 13 phương pháp (MNG-2p-s + 12 baseline, không gồm MNG^- và MNG-2p). BẮT BUỘC giải thích vì sao MNG-2p cao nhất ở đa số hàng chuẩn nhưng KHÔNG được chọn: nó sập nặng khi D_U lệch mạnh (0/16 ô IR>=10, -7.33 pp) và ở tỷ lệ 17.5x (Hình 2).",
        f"\\caption{{\\textbf{{[TODO: {tname} caption --- baselines augmented with the shared room gate (+R), $\\mathrm{{MNG}}^-$, MNG-2p (old fixed-1.5 variant, not selected due to skew collapse), and MNG-2p-s on {split_name.replace('_',' ')} ({exp_n} settings).]}}}}",
        f"\\label{{tab:{label}}}",
        "\\end{table*}",
    ])
    (OUT_TAB / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_supp_keep_known(dfs):
    s1 = dfs["s1"]
    meths = ["HEAD", "SSKM", "AvgLink-5C-s", "Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C", "GCA-Agg-5C+R", "GANC-5C", "MNG-", "MNG-2p-orig", "MNG-2p-s"]
    du, te = filter_main(s1, "D_U"), filter_main(s1, "Test_ind")
    p_du = {m: du.groupby(["set", "host", "method"])[m].mean().unstack("method") for m in ("All_kp", "Old_kp", "New_kp")}
    p_te = {m: te.groupby(["set", "host", "method"])[m].mean().unstack("method") for m in ("All_kp", "Old_kp", "New_kp")}
    rcols = ["MNG-2p-s", "HEAD", "SSKM", "AvgLink-5C-s", "Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C", "GCA-Agg-5C+R", "GANC-5C"]
    rk_du = p_du["All_kp"][rcols].rank(axis=1, ascending=False, method="average").mean()
    rk_te = p_te["All_kp"][rcols].rank(axis=1, ascending=False, method="average").mean()

    lines = [
        "% Auto-generated from suite1_main_98runs.csv",
        "\\begin{table*}[!htbp]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        " & \\multicolumn{4}{c}{$D_U$ (24 settings)} & \\multicolumn{4}{c}{Inductive Test (20 settings)} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
        "Method & All$_{\\text{kp}}$ & Old$_{\\text{kp}}$ & New$_{\\text{kp}}$ & Rank (9) & All$_{\\text{kp}}$ & Old$_{\\text{kp}}$ & New$_{\\text{kp}}$ & Rank (9) \\\\",
        "\\midrule",
    ]
    for m in meths:
        rd = f"{rk_du[m]:.2f}" if m in rk_du.index else "--"
        rt = f"{rk_te[m]:.2f}" if m in rk_te.index else "--"
        dag = "$^\\dagger$" if m == "HEAD" else ""
        lines.append(
            f"{DISP_NAME[m]}{dag} & {p_du['All_kp'][m].mean():.2f} & {p_du['Old_kp'][m].mean():.2f} & {p_du['New_kp'][m].mean():.2f} & {rd} & "
            f"{p_te['All_kp'][m].mean():.2f} & {p_te['Old_kp'][m].mean():.2f} & {p_te['New_kp'][m].mean():.2f} & {rt} \\\\"
        )
    lines.extend([
        "\\midrule",
        "\\multicolumn{9}{l}{$k$-means, CW-2C, CW-5C, FINCH: n/a (do not preserve known class IDs $0\\dots K{-}1$).} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng S5): PHIEU_DU_KIEN Mục 1.5 (Keep-Known; HEAD ^\\dagger trên 18/15 hàng khác SelEx).",
        "\\caption{\\textbf{[TODO: Keep-Known evaluation ($\\text{All}_{\\text{kp}}, \\text{Old}_{\\text{kp}}, \\text{New}_{\\text{kp}}$) on $D_U$ and inductive Test.]}}",
        "\\label{tab:supp_keep_known}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS3_keep_known.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_supp_micro(dfs):
    du = filter_main(dfs["s1"], "D_U")
    piv = du.groupby(["set", "host", "method"])["micro_All"].mean().unstack("method")
    assert len(piv) == 24
    cols = ["HEAD", "k-means", "SSKM", "CW-5C", "AvgLink-5C-s", "GDL-5C", "GCA-Agg-5C+R", "GANC-5C", "FINCH", "MNG-", "MNG-2p-s"]
    sh = {"HEAD": "HD", "k-means": "$k$-m", "SSKM": "SS", "CW-5C": "CW5", "AvgLink-5C-s": "Avg+R",
          "GDL-5C": "GDL+R", "GCA-Agg-5C+R": "GCA+R", "GANC-5C": "GA+R", "FINCH": "FI", "MNG-": "M$^-$", "MNG-2p-s": "2p-s"}
    lines = [
        "% Auto-generated from suite1_main_98runs.csv (micro_All)",
        "\\begin{table*}[!htbp]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\begin{tabular}{ll" + "r" * len(cols) + "}",
        "\\toprule",
        "Set & Host & " + " & ".join(sh[c] for c in cols) + " \\\\",
        "\\midrule",
    ]
    prev_ds = None
    for ds, host in ordered_rows(piv):
        if prev_ds is not None and ds != prev_ds:
            lines.append("\\midrule")
        ds_str = DS_LABEL[ds] if ds != prev_ds else ""
        prev_ds = ds
        vals = [None if pd.isna(piv.loc[(ds, host), c]) else float(piv.loc[(ds, host), c]) for c in cols]
        lines.append(f"{ds_str} & {HOST_SHORT[host]} & " + " & ".join(fmt_bold_ties(vals, 1, "n/a")) + " \\\\")
    mfmt = fmt_bold_ties([float(piv[c].mean()) for c in cols], 1)
    mfmt[0] = mfmt[0] + "$^\\dagger$"
    lines.extend([
        "\\midrule",
        "\\multicolumn{2}{l}{Mean ($D_U$, 24)} & " + " & ".join(mfmt) + " \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng Micro All): PHIEU_DU_KIEN Mục 3.2 & 3.3. Nêu rõ 2p-s trung bình cao nhất (63.5) nhưng chỉ dẫn đầu 9/24; GCA+R cao hơn 5.3 pp (IN100 BaCon, gần ngang Macro 75.8 vs 76.8 và cao hơn Few/uFew) & 8.3 pp (IN100 SelEx); HEAD cao hơn ở Air SimGCD (-0.5) và Herb RLCD (-6.5).",
        "\\caption{\\textbf{[TODO: Image-average (Micro) All accuracy (\\%) on $D_U$ across 24 settings; $^\\dagger$HEAD mean over 18 non-SelEx rows.]}}",
        "\\label{tab:supp_micro}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS4_micro_all_du.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_supp_self_room(dfs):
    s6_du, s6_te = filter_main(dfs["s6"], "D_U"), filter_main(dfs["s6"], "Test_ind")
    s9_du, s9_te = filter_main(dfs["s9"], "D_U"), filter_main(dfs["s9"], "Test_ind")
    rules = [("MNG", "MNG"), ("GANC", "GANC"), ("GDL", "GDL"), ("Sparse-AvgLink", "Sparse-AvgLink"), ("AvgLink-5C", "AvgLink"), ("GCA-Agg", "GCA-Agg")]
    lines = [
        "% Auto-generated from suite6_room_plugin.csv + suite9_self_room.csv",
        "\\begin{table*}[!htbp]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        " & \\multicolumn{4}{c}{$D_U$ (24 settings, All \\%)} & \\multicolumn{4}{c}{Inductive Test (20 settings, All \\%)} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
        "Merge Rule & noR & SharedR & SelfR & Self$-$Sh & noR & SharedR & SelfR & Self$-$Sh \\\\",
        "\\midrule",
    ]
    for rk, rlbl in rules:
        p6d = s6_du[s6_du["rule"] == rk].groupby(["set", "host", "room_mode"])["All"].mean().unstack("room_mode")
        p6t = s6_te[s6_te["rule"] == rk].groupby(["set", "host", "room_mode"])["All"].mean().unstack("room_mode")
        p9d = s9_du[s9_du["rule"] == rk].groupby(["set", "host"])["All"].mean()
        p9t = s9_te[s9_te["rule"] == rk].groupby(["set", "host"])["All"].mean()
        dnr, dsh, dsf = p6d["no_room"].mean(), p6d["room_mng2ps"].mean(), p9d.mean()
        tnr, tsh, tsf = p6t["no_room"].mean(), p6t["room_mng2ps"].mean(), p9t.mean()
        lines.append(
            f"{rlbl} & {dnr:.2f} & {dsh:.2f} & {dsf:.2f} & {fmt_num(dsf-dsh,2,True)} & "
            f"{tnr:.2f} & {tsh:.2f} & {tsf:.2f} & {fmt_num(tsf-tsh,2,True)} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng Self-Room): PHIEU_DU_KIEN Mục 1.2 (Suite 9). Mỗi luật tự tính room từ Pass 1 của chính nó; không luật nào vượt MNG-2p-s; SharedR từ MNG^- thực tế nhỉnh hơn SelfR (+0.03 đến +0.39 pp).",
        "\\caption{\\textbf{[TODO: Self-estimated Pass-1 room (SelfR) versus shared $\\mathrm{MNG}^-$ room (SharedR) across all six merge rules.]}}",
        "\\label{tab:supp_self_room}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS5_self_room.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_supp_matched_4room(dfs):
    s1, s6, s8, s10 = dfs["s1"], dfs["s6"], dfs["s8"], dfs["s10"]
    lines = [
        "% Auto-generated from suite1 + suite6 + suite8 + suite10",
        "\\begin{table*}[!htbp]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        " & \\multicolumn{4}{c}{$D_U$ (24 settings, 4 hosts)} & \\multicolumn{4}{c}{Inductive Test (20 settings, 4 hosts)} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
        "Matched Room Mode & MNG & AvgLink & $\\Delta$ (pp) & Wins & MNG & AvgLink & $\\Delta$ (pp) & Wins \\\\",
        "\\midrule",
    ]
    for lbl, m_src, m_name, a_src, a_name in (
        ("No room", s1, "MNG-", s6, "AvgLink-5C-noR"),
        ("Fixed 50/50", s10, "MNG-50", s8, "AvgLink-5C-50"),
        ("Two-Pass (no $s$)", s1, "MNG-2p-orig", s8, "AvgLink-5C-2p15"),
        ("Two-Pass adaptive $s$ (+R)", s1, "MNG-2p-s", s1, "AvgLink-5C-s"),
    ):
        md = filter_main(m_src, "D_U"); md = md[md["method"] == m_name].groupby(["set", "host"])["All"].mean()
        ad = filter_main(a_src, "D_U"); ad = ad[ad["method"] == a_name].groupby(["set", "host"])["All"].mean()
        mt = filter_main(m_src, "Test_ind"); mt = mt[mt["method"] == m_name].groupby(["set", "host"])["All"].mean()
        at = filter_main(a_src, "Test_ind"); at = at[at["method"] == a_name].groupby(["set", "host"])["All"].mean()
        dd, dt = md - ad, mt - at
        lines.append(
            f"{lbl} & {md.mean():.2f} & {ad.mean():.2f} & {fmt_num(dd.mean(),2,True)} & {(dd>0).sum()}/24 & "
            f"{mt.mean():.2f} & {at.mean():.2f} & {fmt_num(dt.mean(),2,True)} & {(dt>0).sum()}/20 \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng Matched 4-room): PHIEU_DU_KIEN Mục 1.4 & 3.6. Cùng kiểu room, MNG thắng AvgLink 22-23/24 (+3.34 đến +4.21 pp) và 18-19/20 (+2.94 đến +3.76 pp).",
        "\\caption{\\textbf{[TODO: Matched 4-room comparison between MNG and AvgLink across all four hosts.]}}",
        "\\label{tab:supp_matched_4room}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS6_matched_4room.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_supp_dino_full(dfs):
    s1, s7 = dfs["s1"], dfs["s7"]
    d1 = pd.concat([
        s1[s1["host"].str.contains("DINO ViT-B/16", na=False)][["set", "host", "seed", "split", "method", "All"]],
        s7[s7["host"].str.contains("DINO ViT-B/16", na=False)][["set", "host", "seed", "split", "method", "All"]],
    ], ignore_index=True)
    cols = ["HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "FINCH", "AvgLink-5C-s", "Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C+R", "GANC-5C", "MNG-", "MNG-2p-s"]
    sh = {"HEAD": "HD", "k-means": "$k$-m", "SSKM": "SS", "CW-2C": "CW2", "CW-5C": "CW5", "FINCH": "FI",
          "AvgLink-5C-s": "Av+R", "Sparse-AvgLink-5C": "SA+R", "GDL-5C": "GD+R", "GCA-Agg-5C+R": "GC+R",
          "GANC-5C": "GA+R", "MNG-": "M$^-$", "MNG-2p-s": "2p-s"}
    row_spec = [
        ("c100ir100", "BaCon, DINO ViT-B/16", "C100 BaCon 100e"),
        ("c100ir100", "BaCon, DINO ViT-B/16, authors' settings", "C100 BaCon 200e*"),
        ("c100ir100", "RLCD, DINO ViT-B/16", "C100 RLCD"),
        ("in100", "BaCon, DINO ViT-B/16", "IN100 BaCon 100e"),
        ("in100", "BaCon, DINO ViT-B/16, authors' settings", "IN100 BaCon 200e*"),
        ("in100", "RLCD, DINO ViT-B/16 (dlr)", "IN100 RLCD dlr"),
    ]
    lines = [
        "% Auto-generated from suite1_main_98runs.csv + suite7_table4_dino_trans.csv",
        "\\begin{table*}[!htbp]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{1.8pt}",
        "\\begin{tabular}{ll" + "r" * len(cols) + "}",
        "\\toprule",
        "Split & Host & " + " & ".join(sh[c] for c in cols) + " \\\\",
        "\\midrule",
    ]
    for s_i, (sp, sp_lbl) in enumerate((("Test_trans", "Trans."), ("Test_ind", "Ind."), ("D_U", "$D_U$"))):
        if s_i > 0:
            lines.append("\\midrule")
        piv = d1[d1["split"] == sp].groupby(["set", "host", "method"])["All"].mean().unstack("method")
        for r_i, (ds, host, lbl) in enumerate(row_spec):
            vals = [float(piv.loc[(ds, host), c]) for c in cols]
            lines.append((sp_lbl if r_i == 0 else "") + f" & {lbl} & " + " & ".join(fmt_bold_ties(vals, 1)) + " \\\\")
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng DINO đầy đủ): PHIEU_DU_KIEN Mục 1.8 & 3.4. Ghi rõ +R là có room R_a; trên Test_ind có 2 hàng hòa trong SD (IN100 RLCD 65.87 vs GA+R 65.86; C100 BaCon 100e 59.86 vs SA+R 59.76); trên IN100 BaCon 200e Test_trans thì CW-2C = 81.9 (81.9467) > 2p-s 81.5.",
        "\\caption{\\textbf{[TODO: Full DINO ViT-B/16 comparison across transductive Test, inductive Test, and $D_U$.]}}",
        "\\label{tab:supp_dino_full}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS7_dino_full.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_supp_frozen(dfs):
    s1, s6 = dfs["s1"], dfs["s6"]
    fr1 = s1[(s1["host"] == "DINOv2 frozen") & (s1["split"] == "D_U")][["set", "method", "All"]]
    fr6 = s6[(s6["host"] == "DINOv2 frozen") & (s6["split"] == "D_U") & (s6["room_mode"] == "no_room")][["set", "method", "All"]]
    comb = pd.concat([fr1, fr6], ignore_index=True).drop_duplicates(subset=["set", "method"])
    piv = comb.pivot(index="set", columns="method", values="All")
    cols = ["k-means", "SSKM", "CW-5C", "AvgLink-5C-noR", "AvgLink-5C-s", "GDL-5C", "GANC-5C-noR", "GANC-5C", "MNG-", "MNG-2p-s"]
    sh = {"k-means": "$k$-m", "SSKM": "SSKM", "CW-5C": "CW5", "AvgLink-5C-noR": "Avg", "AvgLink-5C-s": "Avg+R",
          "GDL-5C": "GDL+R", "GANC-5C-noR": "GANC", "GANC-5C": "GANC+R", "MNG-": "MNG$^-$", "MNG-2p-s": "2p-s"}
    lines = [
        "% Auto-generated from suite1_main_98runs.csv + suite6_room_plugin.csv",
        "\\begin{table*}[!htbp]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\begin{tabular}{l" + "r" * len(cols) + "}",
        "\\toprule",
        "Dataset (Frozen DINOv2) & " + " & ".join(sh[c] for c in cols) + " \\\\",
        "\\midrule",
    ]
    for ds in MAIN_DS:
        vals = [float(piv.loc[ds, c]) for c in cols]
        lines.append(f"{DS_LABEL[ds]} & " + " & ".join(fmt_bold_ties(vals, 2)) + " \\\\")
    lines.extend([
        "\\midrule",
        "Mean (6 datasets) & " + " & ".join(fmt_bold_ties([float(piv[c].mean()) for c in cols], 2)) + " \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng Frozen DINOv2): PHIEU_DU_KIEN Mục 1.8 & 3.9. MNG-2p-s trung bình cao nhất (52.08%); không room MNG^- (50.80) > GANC (48.52) +2.28 pp; nói thẳng trên IN100 đóng băng Avg+R (84.91) & GDL+R (83.66) > 2p-s (82.65), trên C100 đóng băng GDL+R (74.42) > 2p-s (73.28).",
        "\\caption{\\textbf{[TODO: Frozen DINOv2 embeddings across 6 benchmarks ($D_U$ Class-average All \\%, 1 run per dataset).]}}",
        "\\label{tab:supp_frozen}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS8_frozen_dinov2.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_supp_overflow(dfs):
    ov = filter_main(dfs["s1"], "D_U")
    ov = ov[ov["method"] == "MNG-2p-s"]
    ov_cols = ["r_hat", "s_disp", "mult", "pre_All", "All", "pre_All_kp", "All_kp", "pre_contam", "post_contam", "reassign_changed_pct", "pre_overflow_anchor_pct", "overflow_anchor_pct", "overflow_excess_ratio"]
    ov_cell = ov.groupby(["set", "host"])[ov_cols].mean()
    assert len(ov_cell) == 24
    ov_ds = ov_cell.groupby("set")[ov_cols].mean()
    lines = [
        "% Auto-generated from suite1_main_98runs.csv",
        "\\begin{table*}[!htbp]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{2.5pt}",
        "\\begin{tabular}{lrrrrrrrrrrrrr}",
        "\\toprule",
        "Set & $\\hat{r}$ & $s$ & mult & Pre & Post & Pre$_{\\text{kp}}$ & Post$_{\\text{kp}}$ & Ctm$_0$ & Ctm$_1$ & Chg\\% & Ov$_0$\\% & Ov$_1$\\% & Ratio \\\\",
        "\\midrule",
    ]
    for ds in MAIN_DS:
        r = ov_ds.loc[ds]
        lines.append(
            f"{DS_LABEL[ds]} & {r['r_hat']:.2f} & {r['s_disp']:.2f} & {r['mult']:.2f} & "
            f"{r['pre_All']:.2f} & {r['All']:.2f} & {r['pre_All_kp']:.2f} & {r['All_kp']:.2f} & "
            f"{r['pre_contam']:.1f} & {r['post_contam']:.1f} & {r['reassign_changed_pct']:.2f} & "
            f"{r['pre_overflow_anchor_pct']:.1f} & {r['overflow_anchor_pct']:.1f} & {r['overflow_excess_ratio']:.2f} \\\\"
        )
    r = ov_cell[ov_cols].mean()
    lines.extend([
        "\\midrule",
        f"Mean (24) & {r['r_hat']:.2f} & {r['s_disp']:.2f} & {r['mult']:.2f} & "
        f"{r['pre_All']:.2f} & {r['All']:.2f} & {r['pre_All_kp']:.2f} & {r['All_kp']:.2f} & "
        f"{r['pre_contam']:.1f} & {r['post_contam']:.1f} & {r['reassign_changed_pct']:.2f} & "
        f"{r['pre_overflow_anchor_pct']:.1f} & {r['overflow_anchor_pct']:.1f} & {r['overflow_excess_ratio']:.2f} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng Kiểm toán tràn room): PHIEU_DU_KIEN Mục 1.5.",
        "\\caption{\\textbf{[TODO: Pre- vs.\\ post-reassignment accuracy, Known contamination, and anchor room-overflow audit on MNG-2p-s ($D_U$, 24 settings).]}}",
        "\\label{tab:supp_overflow}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS9_overflow_audit.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# B6: S10 drops FB column (all 0) & uses clean +R naming!
def gen_supp_runtime(dfs):
    s5 = dfs["s5"]
    lines = [
        "% Auto-generated from suite5_runtime_memory.csv (FB column omitted: 0.000s everywhere)",
        "\\begin{table*}[!htbp]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{lrrlrrrrrrr}",
        "\\toprule",
        "Set & $N_u$ & $C$ & Method & 5C (s) & Graph & Pass1 & Pass2 & Total (s) & RAM (MB) & VRAM (MB) \\\\",
        "\\midrule",
    ]
    prev = None
    keep_m = ["MNG-2p-s", "k-means", "SSKM", "CW-5C", "AvgLink-5C-s", "Sparse-AvgLink-5C", "GANC-5C", "GDL-5C", "GCA-Agg-5C", "FINCH"]
    for _, r in s5[s5["method"].isin(keep_m)].iterrows():
        ds = r["dataset"]
        if prev is not None and ds != prev:
            lines.append("\\midrule")
        ds_s = DS_LABEL[ds] if ds != prev else ""
        nu_s = str(int(r["N_u"])) if ds != prev else ""
        c_s = str(int(r["C"])) if ds != prev else ""
        prev = ds
        lines.append(
            f"{ds_s} & {nu_s} & {c_s} & {DISP_NAME[r['method']]} & {r['t_micro5c']:.3f} & {r['t_graph']:.3f} & "
            f"{r['t_pass1']:.3f} & {r['t_pass2']:.3f} & "
            f"\\textbf{{{r['t_total']:.3f}}} & {r['peak_ram_mb']:.1f} & {r['peak_vram_mb']:.1f} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng Thời gian & Bộ nhớ): PHIEU_DU_KIEN Mục 1.8. Thời gian fallback bằng 0.000 s ở mọi tập nên bỏ cột FB. MNG-2p-s mất 0.95 s (CUB) đến 12.19 s (Herbarium 19).",
        "\\caption{\\textbf{[TODO: Stage-by-stage runtime (s) and peak RAM/VRAM (MB) breakdown (cosine fallback time is 0.000 s on all benchmarks).]}}",
        "\\label{tab:supp_runtime}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS10_runtime_memory.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# B3: Dataset statistics & Host configuration table (read from dataset_stats.csv!)
def gen_supp_datasets_cfg(dfs):
    ds_df = dfs["ds_stats"]
    lines = [
        "% Auto-generated from dataset_stats.csv",
        "\\begin{table*}[!htbp]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\begin{tabular}{lrrrrrrrrrll}",
        "\\toprule",
        "Set & $K$ & $C$ & $|D_L|$ & $|D_U|$ & $|\\text{Test}|$ & Max & Min & IR & ${<}3$ & Epochs (Ba/Si/Se/RL) & Seeds \\\\",
        "\\midrule",
    ]
    for _, r in ds_df.iterrows():
        te_s = "---" if int(r["n_test"]) == 0 else str(int(r["n_test"]))
        lines.append(
            f"{r['dataset']} & {int(r['K'])} & {int(r['C'])} & {int(r['n_lab'])} & {int(r['n_du'])} & {te_s} & "
            f"{int(r['max_class'])} & {int(r['min_class'])} & {float(r['true_ir']):.1f} & {int(r['n_known_lt3'])} & "
            f"{r['epochs_ba_si_se_rl']} & {r['seeds_split']} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng Dữ liệu & Cấu hình): PHIEU_DU_KIEN Mục 0.1. Max/Min/True IR đo trực tiếp trên D_L+D_U (IN100-LT đạt IR thật 213.3; C100-LT thường gọi IR 100 nhưng IR thật 112.5). *Trên Herbarium, bản 200ep của BaCon & SimGCD nằm ở Bảng 5. Bốn hàng dev = BaCon trên C100/Cars/Air/CUB.",
        "\\caption{\\textbf{[TODO: Dataset statistics (measured on $D_L \\cup D_U$) and per-host training epochs, seed counts, and dev/held-out split.]}}",
        "\\label{tab:supp_datasets}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS11_datasets_cfg.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# B5: Seed-level paired deltas table (78 D_U runs / 66 Test runs)
def gen_supp_seed_deltas(dfs):
    s1, s6 = dfs["s1"], dfs["s6"]
    def make_piv(sp: str):
        sub1, sub6 = filter_main(s1, sp), filter_main(s6, sp)
        comb = pd.concat([
            sub1[sub1["method"].isin(["MNG-2p-s", "GANC-5C", "MNG-"])][["set", "host", "seed", "run", "method", "All"]],
            sub6[sub6["method"] == "GANC-5C-noR"][["set", "host", "seed", "run", "method", "All"]],
        ], ignore_index=True)
        return comb.pivot(index=["set", "host", "seed", "run"], columns="method", values="All")

    pdu = make_piv("D_U")
    pte = make_piv("Test_ind")
    assert len(pdu) == 78 and len(pte) == 66

    def fmt_ms(ser: pd.Series) -> str:
        m, s = ser.mean(), ser.std(ddof=1)
        return f"{fmt_num(m, 2, True)}$\\pm${s:.2f}"

    lines = [
        "% Auto-generated from suite1 + suite6 (seed-level paired deltas)",
        "\\begin{table*}[!htbp]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{2.6pt}",
        "\\begin{tabular}{llrrrrrrr}",
        "\\toprule",
        " & & & \\multicolumn{3}{c}{$D_U$ paired $\\Delta$ (78 runs)} & \\multicolumn{3}{c}{Inductive Test paired $\\Delta$ (66 runs)} \\\\",
        "\\cmidrule(lr){4-6}\\cmidrule(lr){7-9}",
        "Set & Host & $n$ & vs GANC & vs GANC+R & vs MNG$^-$ & vs GANC & vs GANC+R & vs MNG$^-$ \\\\",
        "\\midrule",
    ]
    du_cells = pdu.groupby(["set", "host"]).size()
    prev_ds = None
    for ds, host in [(d, h) for d in MAIN_DS for h in HOST_ORDER if (d, h) in du_cells.index]:
        if prev_ds is not None and ds != prev_ds:
            lines.append("\\midrule")
        ds_str = DS_LABEL[ds] if ds != prev_ds else ""
        prev_ds = ds
        sub_d = pdu.loc[(ds, host)]
        n_s = len(sub_d)
        du_strs = [fmt_ms(sub_d["MNG-2p-s"] - sub_d[ref]) for ref in ("GANC-5C-noR", "GANC-5C", "MNG-")]
        if (ds, host) in pte.index:
            sub_t = pte.loc[(ds, host)]
            te_strs = [fmt_ms(sub_t["MNG-2p-s"] - sub_t[ref]) for ref in ("GANC-5C-noR", "GANC-5C", "MNG-")]
        else:
            te_strs = ["---", "---", "---"]
        lines.append(f"{ds_str} & {HOST_SHORT[host]} & {n_s} & " + " & ".join(du_strs) + " & " + " & ".join(te_strs) + " \\\\")

    tot_du = [fmt_ms(pdu["MNG-2p-s"] - pdu[r]) for r in ("GANC-5C-noR", "GANC-5C", "MNG-")]
    tot_te = [fmt_ms(pte["MNG-2p-s"] - pte[r]) for r in ("GANC-5C-noR", "GANC-5C", "MNG-")]
    win_du = [f"{(pdu['MNG-2p-s']>pdu[r]).sum()}/78" for r in ("GANC-5C-noR", "GANC-5C", "MNG-")]
    win_te = [f"{(pte['MNG-2p-s']>pte[r]).sum()}/66" for r in ("GANC-5C-noR", "GANC-5C", "MNG-")]
    lines.extend([
        "\\midrule",
        "\\multicolumn{3}{l}{All runs (mean$\\pm$sd)} & " + " & ".join(tot_du) + " & " + " & ".join(tot_te) + " \\\\",
        "\\multicolumn{3}{l}{Run-level wins} & " + " & ".join(win_du) + " & " + " & ".join(win_te) + " \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng Dao động theo seed): PHIEU_DU_KIEN Mục 0.1, 1.3, 1.4. Hiệu số ghép cặp theo từng seed train (MNG-2p-s trừ đối chứng). Lưu ý rlcd_cars seed 0 có dao động loss sớm (ep 3, 7, 14) nên HEAD = 31.4 so với 57.9/58.7 ở s1/s2; vẫn giữ nguyên không loại bỏ (nếu bỏ thì Cars RLCD D_U vẫn thắng 59.69 vs 59.17, nhưng Test thành thua sát 57.75 vs CW-2C 57.81).",
        "\\caption{\\textbf{[TODO: Seed-level paired differences ($\\text{mean}\\pm\\text{sd}$, pp) of MNG-2p-s minus GANC, GANC+R, and $\\mathrm{MNG}^-$ across all 78 $D_U$ and 66 inductive Test runs.]}}",
        "\\label{tab:supp_seed_deltas}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS12_seed_deltas.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_supp_suite11(dfs):
    if "s11a" not in dfs or "s11b" not in dfs:
        return
    s11a, s11b = dfs["s11a"], dfs["s11b"]
    p_lbl = {
        "MICRO": "Micro mult.", "k_factor": "$k$ factor", "m_div": "$m_{\\min}$ div.",
        "floor": "Room floor", "s_coef": "$s$ exponent", "offset": "Room offset",
    }
    lines = [
        "% Auto-generated from sensitivity_bacon.csv",
        "\\begin{table*}[!htbp]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\begin{tabular}{llrrrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{4}{c}{$D_U$ (All \\%)} & \\multicolumn{4}{c}{Inductive Test (All \\%)} \\\\",
        "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
        "Parameter & Value & IN100 & C100$^{\\text{dev}}$ & CUB$^{\\text{dev}}$ & Mean & IN100 & C100$^{\\text{dev}}$ & CUB$^{\\text{dev}}$ & Mean \\\\",
        "\\midrule",
    ]
    for idx_p, pname in enumerate(("MICRO", "k_factor", "m_div", "floor", "s_coef", "offset")):
        if idx_p > 0:
            lines.append("\\midrule")
        sub = s11a[s11a["param"] == pname]
        p_du = sub[sub["split"] == "D_U"].groupby(["value", "set"])["All"].mean().unstack("set")
        p_te = sub[sub["split"] == "Test_ind"].groupby(["value", "set"])["All"].mean().unstack("set")
        defs = sub.groupby("value")["is_default"].first()
        du_means = p_du[["in100", "c100ir100", "cub"]].mean(axis=1)
        te_means = p_te[["in100", "c100ir100", "cub"]].mean(axis=1)
        mx_du, mx_te = round(du_means.max(), 2), round(te_means.max(), 2)
        for j, val in enumerate(sorted(p_du.index)):
            v_str = f"{val:g}" + ("*" if defs.loc[val] == 1 else "")
            lbl = p_lbl[pname] if j == 0 else ""
            dm, tm = du_means.loc[val], te_means.loc[val]
            dm_s = f"\\textbf{{{dm:.2f}}}" if abs(round(dm, 2) - mx_du) < 1e-9 else f"{dm:.2f}"
            tm_s = f"\\textbf{{{tm:.2f}}}" if abs(round(tm, 2) - mx_te) < 1e-9 else f"{tm:.2f}"
            lines.append(
                f"{lbl} & {v_str} & {p_du.loc[val,'in100']:.2f} & {p_du.loc[val,'c100ir100']:.2f} & {p_du.loc[val,'cub']:.2f} & {dm_s} & "
                f"{p_te.loc[val,'in100']:.2f} & {p_te.loc[val,'c100ir100']:.2f} & {p_te.loc[val,'cub']:.2f} & {tm_s} \\\\"
            )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng S15): Đổi từng hằng số một lần trên BaCon IN100 (held-out), C100 (dev), CUB (dev) (3 seed). KHÔNG dùng mặc định ở đỉnh trên C100/CUB để chứng minh ổn định; nêu held-out IN100 (đổi tối đa 1.9 pp theo k, 1.4 theo MICRO, <0.6 các hằng số khác; k=2 hơn mặc định 0.3 pp) và dẫn Bảng S18 cho SimGCD/RLCD held-out.",
        "\\caption{\\textbf{[TODO: One-at-a-time hyperparameter sensitivity of locked MNG-2p-s on BaCon (* locked default; C100/CUB are dev rows, IN100 is held-out; 3 seeds).]}}",
        "\\label{tab:supp_sens}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS13a_sensitivity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # C_hat/C table with per-dataset breakdown (IN100, C100 clamped at 81, CUB, Mean)
    meths_c = ["k-means", "SSKM", "CW-5C", "GANC", "GANC+R", "MNG-", "MNG-2p-s"]
    ratios = [0.8, 0.9, 1.0, 1.1, 1.2]
    lines2 = [
        "% Auto-generated from chat_sweep.csv (per-dataset breakdown + mean)",
        "\\begin{table*}[!htbp]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{2.8pt}",
        "\\begin{tabular}{llrrrrrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{5}{c}{$D_U$ (All \\%)} & \\multicolumn{5}{c}{Inductive Test (All \\%)} \\\\",
        "\\cmidrule(lr){3-7}\\cmidrule(lr){8-12}",
        "Set & Method & 0.8$C$ & 0.9$C$ & 1.0$C$ & 1.1$C$ & 1.2$C$ & 0.8$C$ & 0.9$C$ & 1.0$C$ & 1.1$C$ & 1.2$C$ \\\\",
        "\\midrule",
    ]
    blocks = [("in100", "IN100"), ("c100ir100", "C100$^*$"), ("cub", "CUB"), ("MEAN", "Mean")]
    for b_idx, (bkey, blbl) in enumerate(blocks):
        if b_idx > 0:
            lines2.append("\\midrule")
        if bkey == "MEAN":
            c_du = s11b[s11b["split"] == "D_U"].groupby(["c_ratio", "method", "set"])["All"].mean().groupby(["c_ratio", "method"]).mean().unstack("c_ratio")
            c_te = s11b[s11b["split"] == "Test_ind"].groupby(["c_ratio", "method", "set"])["All"].mean().groupby(["c_ratio", "method"]).mean().unstack("c_ratio")
            show_m = meths_c
        else:
            c_du = s11b[(s11b["split"] == "D_U") & (s11b["set"] == bkey)].groupby(["c_ratio", "method"])["All"].mean().unstack("c_ratio")
            c_te = s11b[(s11b["split"] == "Test_ind") & (s11b["set"] == bkey)].groupby(["c_ratio", "method"])["All"].mean().unstack("c_ratio")
            show_m = ["CW-5C", "GANC", "GANC+R", "MNG-", "MNG-2p-s"]
        du_mx = {r: round(c_du.loc[show_m, r].max(), 2) for r in ratios}
        te_mx = {r: round(c_te.loc[show_m, r].max(), 2) for r in ratios}
        for m_i, m in enumerate(show_m):
            mlbl = "MNG$^-$" if m == "MNG-" else ("$k$-means" if m == "k-means" else m)
            slbl = blbl if m_i == 0 else ""
            dvals = [f"\\textbf{{{c_du.loc[m, r]:.2f}}}" if abs(round(c_du.loc[m, r], 2) - du_mx[r]) < 1e-9 else f"{c_du.loc[m, r]:.2f}" for r in ratios]
            tvals = [f"\\textbf{{{c_te.loc[m, r]:.2f}}}" if abs(round(c_te.loc[m, r], 2) - te_mx[r]) < 1e-9 else f"{c_te.loc[m, r]:.2f}" for r in ratios]
            lines2.append(f"{slbl} & {mlbl} & " + " & ".join(dvals) + " & " + " & ".join(tvals) + " \\\\")
    lines2.extend([
        "\\midrule",
        "\\multicolumn{12}{l}{$^*$On C100 ($K{=}80$), $0.8C$ is clamped to $\\hat{C}{=}81$ ($1$ novel cluster for $20$ novel classes).} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "% TODO (Chú thích Bảng S16): Ghi rõ 4 điểm từ PHIEU_DU_KIEN: (1) trên C100 tại 0.8C thì C_hat bị chặn ở 81 (K=80, còn đúng 1 cụm cho 20 lớp Novel); (2) trên IN100, MNG-2p-s vẫn cao nhất tại 0.8C (69.01 D_U, 70.27 Test); (3) trên Test trung bình MNG-2p-s ngang MNG^- (64.23 vs 64.18), câu tụt dưới bản không room chỉ đúng với trung bình D_U; (4) trên CUB tại 1.2C, MNG-2p-s (63.90) thấp hơn GANC (65.94).",
        "\\caption{\\textbf{[TODO: Per-dataset and mean robustness to mis-estimated class count $\\hat{C}/C \\in \\{0.8, 0.9, 1.0, 1.1, 1.2\\}$ (BaCon, 3 seeds; $^*$C100 clamped at $\\hat{C}{=}81$ for $0.8C$).]}}",
        "\\label{tab:supp_chat}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS13b_chat_sweep.tex").write_text("\n".join(lines2) + "\n", encoding="utf-8")


def gen_supp_suite12(dfs):
    # Table S17: s_coef & offset stress test (IR 1..200 + Split-ratio 0.33..17.6x + CUB low-label)
    if "s12a" in dfs:
        df = dfs["s12a"]
        ir = df[df["track"] == "ir_sweep"]
        sr = df[(df["track"] == "split_ratio") & (df["setting"] != "cub_BaCon")]
        cub = df[(df["track"] == "split_ratio") & (df["setting"] == "cub_BaCon")]
        order = ["MNG-", "s_coef=0", "s_coef=1", "s_coef=2*", "s_coef=3", "offset=0", "offset=5*", "offset=10"]
        disp = {
            "MNG-": "MNG$^-$ (no room)",
            "s_coef=0": "$s$ coef $= 0$ (1.5$\\times$, unclipped)",
            "s_coef=1": "$s$ coef $= 1$",
            "s_coef=2*": "$s$ coef $= 2^*$ (default)",
            "s_coef=3": "$s$ coef $= 3$",
            "offset=0": "offset $= 0$",
            "offset=5*": "offset $= 5^*$ (default)",
            "offset=10": "offset $= 10$",
        }
        piv_ir = ir.groupby(["config", "level"])["All"].mean().unstack("level")
        ir_ge10 = ir[ir["level"] >= 10].groupby("config")["All"].mean()
        piv_sr = sr.groupby(["config", "level"])["All"].mean().unstack("level")
        sr_all = sr.groupby("config")["All"].mean()
        piv_cub = cub.groupby(["config", "level"])["All"].mean().unstack("level")

        ir_cols = [1.0, 10.0, 50.0, 100.0, 200.0]
        sr_cols = [0.33, 1.0, 3.0, 9.0, 18.0]
        lines = [
            "% Auto-generated from stress_s_offset.csv",
            "\\begin{table*}[!htbp]",
            "\\centering",
            "\\small",
            "\\setlength{\\tabcolsep}{2.2pt}",
            "\\begin{tabular}{lrrrrrrrrrrrrrr}",
            "\\toprule",
            " & \\multicolumn{6}{c}{Shape-Skew IR Sweep (4 pools, $D_U$ All \\%)} & \\multicolumn{6}{c}{Split-Ratio Stress (4 cfgs, true $r$)} & \\multicolumn{2}{c}{CUB} \\\\",
            "\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}\\cmidrule(lr){14-15}",
            "Setting & 1 & 10 & 50 & 100 & 200 & $\\ge$10 & 0.33 & 1.0 & 3.0 & 9.0 & 17.6 & Mean & 7.4 & 10.2 \\\\",
            "\\midrule",
        ]
        for idx, cfg in enumerate(order):
            if cfg in ("s_coef=0", "offset=0"):
                lines.append("\\midrule")
            ir_v = [f"{piv_ir.loc[cfg, lv]:.2f}" for lv in ir_cols] + [f"{ir_ge10.loc[cfg]:.2f}"]
            sr_v = [f"{piv_sr.loc[cfg, lv]:.2f}" for lv in sr_cols] + [f"{sr_all.loc[cfg]:.2f}"]
            cb_v = [f"{piv_cub.loc[cfg, 9.0]:.2f}", f"{piv_cub.loc[cfg, 18.0]:.2f}"]
            lines.append(f"{disp[cfg]} & " + " & ".join(ir_v + sr_v + cb_v) + " \\\\")
        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "% TODO (Chú thích Bảng S17): Đối chứng lý do chọn e^{2s} và +5 trên đúng nơi chúng được đặt ra (quét IR 1..200 và quét tỷ lệ nhãn). Lưu ý s_coef=0 là 1.5x KHÔNG kẹp trần 10 (khác MNG-2p cũ): nó không sập ở 17.6x (74.20) nhưng sập nặng ở lệch hình dạng IR>=10 (68.16 vs 75.45); s_coef=1 vẫn sập rõ ở IR>=10 (71.96, -3.49 pp); s_coef=2 là điểm gãy giữ ổn định cả hai. Offset 0/5/10 gần như trùng nhau trên IR và chênh rất nhẹ trên tỷ lệ nhãn (+0.08 pp cho 5).",
            "\\caption{\\textbf{[TODO: Effect of the $s$ exponent ($e^{c s}$) and additive offset ($+b$) under balanced-$D_L$ / skewed-$D_U$ IR $1$--$200$ and split-ratio $0.33$--$17.6\\times$ (+ CUB low-label); $c{=}0$ is unclipped $1.5\\times$.]}}",
            "\\label{tab:supp_stress_s_offset}",
            "\\end{table*}",
        ])
        (OUT_TAB / "tabS14_stress_s_offset.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table S18: Sensitivity on hosts not used when selecting constants (SimGCD & RLCD; C100/CUB share images with dev)
    if "s12b" in dfs:
        s12b = dfs["s12b"]
        p_lbl = {
            "MICRO": "Micro mult.", "k_factor": "$k$ factor", "m_div": "$m_{\\min}$ div.",
            "floor": "Room floor", "s_coef": "$s$ exponent", "offset": "Room offset",
        }
        lines = [
            "% Auto-generated from sensitivity_heldout.csv (SimGCD & RLCD; hosts not used for constant selection)",
            "\\begin{table*}[!htbp]",
            "\\centering",
            "\\small",
            "\\setlength{\\tabcolsep}{2.4pt}",
            "\\begin{tabular}{llrrrrrrrrrrrr}",
            "\\toprule",
            " & & \\multicolumn{4}{c}{SimGCD $D_U$ (All \\%)} & \\multicolumn{2}{c}{SimGCD Test} & \\multicolumn{4}{c}{RLCD $D_U$ (All \\%)} & \\multicolumn{2}{c}{RLCD Test} \\\\",
            "\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-12}\\cmidrule(lr){13-14}",
            "Parameter & Value & IN100 & C100 & CUB & Mean & IN100 & Mean & IN100 & C100 & CUB & Mean & IN100 & Mean \\\\",
            "\\midrule",
        ]
        for idx_p, pname in enumerate(("MICRO", "k_factor", "m_div", "floor", "s_coef", "offset")):
            if idx_p > 0:
                lines.append("\\midrule")
            sub = s12b[s12b["param"] == pname]
            defs = sub.groupby("value")["is_default"].first()
            sg_du = sub[(sub["host"] == "SimGCD") & (sub["split"] == "D_U")].groupby(["value", "set"])["All"].mean().unstack("set")
            sg_te = sub[(sub["host"] == "SimGCD") & (sub["split"] == "Test_ind")].groupby(["value", "set"])["All"].mean().unstack("set")
            rl_du = sub[(sub["host"] == "RLCD") & (sub["split"] == "D_U")].groupby(["value", "set"])["All"].mean().unstack("set")
            rl_te = sub[(sub["host"] == "RLCD") & (sub["split"] == "Test_ind")].groupby(["value", "set"])["All"].mean().unstack("set")

            sg_dm = sg_du[["in100", "c100ir100", "cub"]].mean(axis=1)
            sg_tm = sg_te[["in100", "c100ir100", "cub"]].mean(axis=1)
            rl_dm = rl_du[["in100", "c100ir100", "cub"]].mean(axis=1)
            rl_tm = rl_te[["in100", "c100ir100", "cub"]].mean(axis=1)

            mx_sgd, mx_sgt = round(sg_dm.max(), 2), round(sg_tm.max(), 2)
            mx_rld, mx_rlt = round(rl_dm.max(), 2), round(rl_tm.max(), 2)

            for j, val in enumerate(sorted(sg_du.index)):
                v_str = f"{val:g}" + ("*" if defs.loc[val] == 1 else "")
                lbl = p_lbl[pname] if j == 0 else ""
                f_b = lambda v, mx: f"\\textbf{{{v:.2f}}}" if abs(round(v, 2) - mx) < 1e-9 else f"{v:.2f}"
                lines.append(
                    f"{lbl} & {v_str} & {sg_du.loc[val,'in100']:.2f} & {sg_du.loc[val,'c100ir100']:.2f} & {sg_du.loc[val,'cub']:.2f} & "
                    f"{f_b(sg_dm.loc[val], mx_sgd)} & {sg_te.loc[val,'in100']:.2f} & {f_b(sg_tm.loc[val], mx_sgt)} & "
                    f"{rl_du.loc[val,'in100']:.2f} & {rl_du.loc[val,'c100ir100']:.2f} & {rl_du.loc[val,'cub']:.2f} & "
                    f"{f_b(rl_dm.loc[val], mx_rld)} & {rl_te.loc[val,'in100']:.2f} & {f_b(rl_tm.loc[val], mx_rlt)} \\\\"
                )
        lines.extend([
            "\\bottomrule",
            "\\end{tabular}",
            "% TODO (Chú thích Bảng S18): Độ nhạy một chiều trên 2 host không dùng khi chọn hằng số (SimGCD và RLCD; lưu ý C100 và CUB dùng chung ảnh với hàng phát triển BaCon, 3 seed). Ghi thẳng mọi giá trị khác mặc định cho điểm cao hơn trên tập thường.",
            "\\caption{\\textbf{[TODO: Hyperparameter sensitivity of locked MNG-2p-s on SimGCD and RLCD (hosts not used when selecting constants; C100 and CUB share images with dev rows; 3 seeds; * locked default).]}}",
            "\\label{tab:supp_sens_heldout}",
            "\\end{table*}",
        ])
        (OUT_TAB / "tabS15_sens_heldout.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(csv_dir: Path | None = None, out_dir: Path | None = None):
    global P3, OUT_TAB
    if csv_dir is not None:
        P3 = Path(csv_dir).resolve()
    if out_dir is not None:
        OUT_TAB = Path(out_dir).resolve()
    OUT_TAB.mkdir(parents=True, exist_ok=True)

    dfs = load_csvs(P3)
    gen_tab1(dfs)
    gen_tab2(dfs)
    gen_tab3(dfs)
    gen_tab4(dfs)
    gen_tab5(dfs)
    gen_supp_noR_table(dfs, "D_U", 24, "tabS1a_noR_du.tex", "supp_s1a_du_nor", "Table S1")
    gen_supp_plusR_table(dfs, "D_U", 24, "tabS1b_plusR_du.tex", "supp_s1b_du_plusr", "Table S2")
    gen_supp_noR_table(dfs, "Test_ind", 20, "tabS2a_noR_test.tex", "supp_s2a_test_nor", "Table S3")
    gen_supp_plusR_table(dfs, "Test_ind", 20, "tabS2b_plusR_test.tex", "supp_s2b_test_plusr", "Table S4")
    gen_supp_keep_known(dfs)
    gen_supp_micro(dfs)
    gen_supp_self_room(dfs)
    gen_supp_matched_4room(dfs)
    gen_supp_dino_full(dfs)
    gen_supp_frozen(dfs)
    gen_supp_overflow(dfs)
    gen_supp_runtime(dfs)
    gen_supp_datasets_cfg(dfs)
    gen_supp_seed_deltas(dfs)
    gen_supp_suite11(dfs)
    gen_supp_suite12(dfs)
    n_written = len(list(OUT_TAB.glob("tab*.tex")))
    print(f"Generated {n_written} main & supplementary tables in {OUT_TAB}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Regenerate all paper LaTeX tables from CSV results.")
    ap.add_argument("--csv-dir", type=Path, default=None, help="Directory containing result CSV files.")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for generated .tex tables.")
    args = ap.parse_args()
    main(csv_dir=args.csv_dir, out_dir=args.out_dir)
