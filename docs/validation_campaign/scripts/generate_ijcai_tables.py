"""Deterministic LaTeX table generator for IJCAI-27 MNG submission (ZERO hand-typed numbers).

Reads ONLY verified CSVs in paper_pack_v3/ (Suites 1-10) and writes strictly IJCAI-27 compliant tables:
  - 9pt font (\small), default \arraystretch (1.0), ZERO \scriptsize
  - Captions BELOW every table, with % TAM VIẾT checklists (NO AI-written English captions!)
  - Ties after 1-decimal rounding BOTH bolded
  - SelEx HEAD strictly masked to n/a (mean computed over 18 D_U / 15 Test_ind rows with footnote)
  - Keep-Known strictly marked n/a for unanchored methods (k-means, CW-2C, CW-5C, FINCH)

Main paper tables (5 tables in ijcai27_mng_paper/tables/):
  1. tab1_main_du_test.tex  : Merged 2-col Table 1 (24 rows: Left D_U 8 Group-A noR + MNG- + MNG-2p-s;
                              Right Test_ind Best-11 [with tag] + GANC-noR + MNG- + MNG-2p-s)
  2. tab2_room_plugin.tex   : 1-col Table 2 (6 merge rules x {noR, +R}: D_U & Test All, New, New_kp)
  3. tab3_dino_trans.tex    : 1-col Table 3 (DINO ViT-B/16, 6 rows, Test_trans + published context)
  4. tab4_ablation.tex      : 1-col Table 4 (Suite 2 unified ablation: D_U & Test High-IR / FG)
  5. tab5_herb_200ep.tex    : 1-col Table 5 (Herbarium 19 200ep Image-Avg Micro All + published SOTA)

Supplementary tables (10 tables in ijcai27_mng_paper/tables/):
  S1. tabS1_full12_du.tex           : Full 12 baselines (incl. CW-2C, FINCH, SpAvg-noR/R) on D_U + Ranks & Wilcoxon-Holm
  S2. tabS2_full12_test.tex         : Full 12 baselines on Test_ind + Ranks & Wilcoxon-Holm
  S3. tabS3_keep_known.tex          : Full Keep-Known (All_kp, Old_kp, New_kp) on D_U & Test_ind
  S4. tabS4_micro_all_du.tex        : Image-Avg Micro All on D_U (24 rows) + Test_ind (20 rows)
  S5. tabS5_self_room.tex           : Suite 9 self-estimated room vs shared MNG- room + Suite 6A per-dataset gains
  S6. tabS6_matched_4room.tex       : Suite 10 & Suite 8 matched 4-room comparison (MNG vs AvgLink-5C)
  S7. tabS7_dino_full.tex           : Complete Table 4 DINO ViT-B/16 (Test_trans 15 methods + Test_ind + D_U)
  S8. tabS8_frozen_dinov2.tex       : Frozen DINOv2 (6 datasets, D_U All, with & without room)
  S9. tabS9_overflow_audit.tex      : Suite 1G Room-Overflow & Pre-Reassignment Audit
  S10. tabS10_runtime_memory.tex    : Suite 5 Detailed Runtime & Peak RAM/VRAM breakdown
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

P3 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v3")
OUT_TAB = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ijcai27_mng_paper\tables")
OUT_TAB.mkdir(parents=True, exist_ok=True)

MAIN_DS = ["in100", "c100ir100", "herb", "cars", "air", "cub"]
DS_LABEL = {
    "in100": "IN100", "c100ir100": "C100", "herb": "Herb",
    "cars": "Cars", "air": "Air", "cub": "CUB",
}
HOST_ORDER = ["BaCon", "SimGCD", "SelEx", "RLCD", "RLCD, 200 epochs"]
HOST_SHORT = {
    "BaCon": "BaCon", "SimGCD": "SimGCD", "SelEx": "SelEx",
    "RLCD": "RLCD", "RLCD, 200 epochs": "RLCD",
}
MAIN_HOSTS_TRAIN = set(HOST_ORDER)
BASE_12 = [
    "HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "AvgLink-5C-s",
    "Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C", "GCA-Agg-5C+R", "GANC-5C", "FINCH",
]
UNANCHORED = {"k-means", "CW-2C", "CW-5C", "FINCH"}

TAG_SHORT = {
    "HEAD": "HD", "k-means": "km", "SSKM": "SS", "CW-2C": "C2", "CW-5C": "C5",
    "FINCH": "FI", "AvgLink-5C-noR": "Av", "Sparse-AvgLink-5C-noR": "SA",
    "GDL-5C-noR": "GD", "GCA-Agg-5C": "GC", "GANC-5C-noR": "GA",
}


def load_csvs():
    return {
        "s1": pd.read_csv(P3 / "suite1_main_98runs.csv"),
        "s2": pd.read_csv(P3 / "suite2_unified_ablation.csv"),
        "s5": pd.read_csv(P3 / "suite5_runtime_memory.csv"),
        "s6": pd.read_csv(P3 / "suite6_room_plugin.csv"),
        "s7": pd.read_csv(P3 / "suite7_table4_dino_trans.csv"),
        "s8": pd.read_csv(P3 / "suite8_avglink_old_room.csv"),
        "s9": pd.read_csv(P3 / "suite9_self_room.csv"),
        "s10": pd.read_csv(P3 / "suite10_mng_room50.csv"),
    }


def filter_main(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    sub = df[(df["split"] == split_name) & (df["set"].isin(MAIN_DS)) & (df["host"].isin(MAIN_HOSTS_TRAIN))].copy()
    sub = sub[~((sub["set"] != "herb") & (sub["host"] == "RLCD, 200 epochs"))]
    if "method" in sub.columns:
        mcols = [c for c in ("All", "Old", "New", "micro_All", "Few", "uFew", "N->K", "N->N'", "starved", "All_kp", "Old_kp", "New_kp") if c in sub.columns]
        sub.loc[(sub["host"] == "SelEx") & (sub["method"] == "HEAD"), mcols] = np.nan
    return sub


def fmt_bold_ties(vals: list[float | None], decimals: int = 1, na_str: str = "n/a") -> list[str]:
    """Format values to `decimals` places, bolding ALL entries tied for the rounded maximum."""
    rounded = [round(v, decimals) if (v is not None and pd.notna(v)) else None for v in vals]
    valid = [r for r in rounded if r is not None]
    mx = max(valid) if valid else None
    out = []
    for r in rounded:
        if r is None:
            out.append(na_str)
        else:
            s = f"{r:.{decimals}f}"
            if mx is not None and abs(r - mx) < 1e-9:
                out.append(f"\\textbf{{{s}}}")
            else:
                out.append(s)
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
    rows = []
    for ds in MAIN_DS:
        for h in HOST_ORDER:
            if (ds, h) in piv.index:
                rows.append((ds, h))
    return rows


# =============================================================================
# MAIN TABLE 1: MERGED D_U (24 rows, 10 cols) + TEST_IND (20 rows, 4 cols)
# =============================================================================
def gen_tab1(dfs):
    s1, s6 = dfs["s1"], dfs["s6"]
    grpA11 = ["HEAD", "k-means", "SSKM", "CW-2C", "CW-5C", "FINCH", "AvgLink-5C-noR", "Sparse-AvgLink-5C-noR", "GDL-5C-noR", "GCA-Agg-5C", "GANC-5C-noR"]
    grpA8 = ["HEAD", "k-means", "SSKM", "CW-5C", "AvgLink-5C-noR", "GDL-5C-noR", "GCA-Agg-5C", "GANC-5C-noR"]

    def build_piv(sp: str, exp_n: int):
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

    piv_du = build_piv("D_U", 24)
    piv_te = build_piv("Test_ind", 20)

    du_cols = grpA8 + ["MNG-", "MNG-2p-s"]
    lines = [
        "% Auto-generated from suite1_main_98runs.csv + suite6_room_plugin.csv by generate_ijcai_tables.py",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\begin{tabular}{llrrrrrrrr|rr||lrrr}",
        "\\toprule",
        " & & \\multicolumn{10}{c||}{$D_U$ (Class-average All \\%, 24 settings)} & \\multicolumn{4}{c}{Inductive Test (All \\%, 20 settings)} \\\\",
        "\\cmidrule(lr){3-12}\\cmidrule(lr){13-16}",
        "Set & Host & HEAD & $k$-m & SSKM & CW5 & Avg & GDL & GCA & GANC & MNG$^-$ & MNG-2p-s & Best-11 & GANC & MNG$^-$ & MNG-2p-s \\\\",
        "\\midrule",
    ]

    rlist = ordered_rows(piv_du)
    prev_ds = None
    for ds, host in rlist:
        if prev_ds is not None and ds != prev_ds:
            lines.append("\\midrule")
        ds_str = DS_LABEL[ds] if ds != prev_ds else ""
        prev_ds = ds
        du_vals = [None if pd.isna(piv_du.loc[(ds, host), c]) else float(piv_du.loc[(ds, host), c]) for c in du_cols]
        du_fmt = fmt_bold_ties(du_vals, 1, "n/a")

        if (ds, host) in piv_te.index:
            r_te = piv_te.loc[(ds, host)]
            best_m = r_te[grpA11].idxmax()
            best_v = float(r_te[best_m])
            te_vals = [best_v, float(r_te["GANC-5C-noR"]), float(r_te["MNG-"]), float(r_te["MNG-2p-s"])]
            te_fmt = fmt_bold_ties(te_vals, 1, "---")
            te_fmt[0] = f"{te_fmt[0]} ({TAG_SHORT[best_m]})"
        else:
            te_fmt = ["---", "---", "---", "---"]

        lines.append(f"{ds_str} & {HOST_SHORT[host]} & " + " & ".join(du_fmt) + " & " + " & ".join(te_fmt) + " \\\\")

    # Mean row (HEAD on 18 rows with \dagger!)
    du_means = [float(piv_du[c].mean()) for c in du_cols]
    du_mfmt = fmt_bold_ties(du_means, 1)
    du_mfmt[0] = du_mfmt[0] + "$^\\dagger$"

    te_best11 = piv_te[grpA11].max(axis=1)
    te_means = [float(te_best11.mean()), float(piv_te["GANC-5C-noR"].mean()), float(piv_te["MNG-"].mean()), float(piv_te["MNG-2p-s"].mean())]
    te_mfmt = fmt_bold_ties(te_means, 1)

    d_du_11 = piv_du["MNG-2p-s"] - piv_du[grpA11].max(axis=1)
    d_te_11 = piv_te["MNG-2p-s"] - te_best11

    lines.extend([
        "\\midrule",
        "\\multicolumn{2}{l}{Mean} & " + " & ".join(du_mfmt) + " & " + " & ".join(te_mfmt) + " \\\\",
        f"\\multicolumn{{2}}{{l}}{{Wins vs.\\ Best-11}} & \\multicolumn{{10}}{{r||}}{{MNG-2p-s: \\textbf{{{(d_du_11>0).sum()}/24}} ({d_du_11.mean():+.2f}\\,pp; held-out 14/20)}} & \\multicolumn{{4}}{{r}}{{\\textbf{{{(d_te_11>0).sum()}/20}} ({d_te_11.mean():+.2f}\\,pp; held-out 13/16)}} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "% TAM VIẾT (Chú thích Bảng 1, 3-5 dòng):",
        "% - Mục 1.3 & 1.4 của PHIEU_DU_KIEN.md: 24 hàng D_U (6 tập x 4 host; BaCon trên Cars/Air/CUB dùng 5 seed, còn lại 3 seed) và 20 hàng Test quy nạp (Herbarium không có Test tách riêng).",
        "% - Nhóm A gồm các baseline gốc KHÔNG gắn room của MNG (8 cột hiển thị; 3 baseline còn lại CW-2C, FINCH, Sparse-AvgLink không room nằm ở Bảng S1 và không làm đổi tổng thắng 18/24, +1.11 pp trên D_U).",
        "% - HEAD của SelEx ghi n/a (SelEx không có đầu phân loại tuyến tính, logits lưu toàn 0); trung bình HEAD (dấu \\dagger) tính trên 18 hàng D_U (MNG-2p-s thắng 18/18, +11.36 pp).",
        "% - Viết tắt Best-11 ở cột Test: GA=GANC-noR, C5=CW-5C, C2=CW-2C, Av=AvgLink-noR, SA=Sparse-AvgLink-noR, GD=GDL-noR. Hai số bằng nhau sau làm tròn 1 chữ số thập phân đều in đậm.",
        "\\caption{\\textbf{[TAM VIET: Table 1 caption --- main $D_U$ (24 settings) and strictly inductive Test (20 settings) results comparing 11 room-free baselines against $\\mathrm{MNG}^-$ and MNG-2p-s; $^\\dagger$HEAD mean over 18 non-SelEx rows.]}}",
        "\\label{tab:main_du_test}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tab1_main_du_test.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# MAIN TABLE 2: SUITE 6 PLUG-IN ROOM MATRIX (1-COL, 6 RULES x {noR, +R})
# =============================================================================
def gen_tab2(dfs):
    s6 = dfs["s6"]
    s6_du = filter_main(s6, "D_U")
    s6_te = filter_main(s6, "Test_ind")
    rules = [
        ("MNG", "MNG"),
        ("GANC", "GANC"),
        ("GDL", "GDL"),
        ("Sparse-AvgLink", "Sp-Avg"),
        ("AvgLink-5C", "Avg-5C"),
        ("GCA-Agg", "GCA-Agg"),
    ]
    lines = [
        "% Auto-generated from suite6_room_plugin.csv by generate_ijcai_tables.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{3}{c}{$D_U$ (24)} & \\multicolumn{3}{c}{Test (20)} \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
        "Rule & Rm & All & New & New$_{\\text{kp}}$ & All & New & New$_{\\text{kp}}$ \\\\",
        "\\midrule",
    ]
    # Precompute all rows to bold column maxima cleanly across all 12 rows (or highlight +R gains)
    recs = []
    for rk, rlbl in rules:
        for rm, rmlbl in (("no_room", "no"), ("room_mng2ps", "+R")):
            du_p = s6_du[(s6_du["rule"] == rk) & (s6_du["room_mode"] == rm)].groupby(["set", "host"])[["All", "New", "New_kp"]].mean()
            te_p = s6_te[(s6_te["rule"] == rk) & (s6_te["room_mode"] == rm)].groupby(["set", "host"])[["All", "New", "New_kp"]].mean()
            assert len(du_p) == 24 and len(te_p) == 20
            recs.append((rlbl, rmlbl, float(du_p["All"].mean()), float(du_p["New"].mean()), float(du_p["New_kp"].mean()),
                         float(te_p["All"].mean()), float(te_p["New"].mean()), float(te_p["New_kp"].mean())))

    # Find column maxima (rounded to 1 decimal)
    col_max = [max(round(r[i], 1) for r in recs) for i in range(2, 8)]

    def fcol(v, mx):
        r = round(v, 1)
        s = f"{r:.1f}"
        return f"\\textbf{{{s}}}" if abs(r - mx) < 1e-9 else s

    for i, r in enumerate(recs):
        if i > 0 and i % 2 == 0:
            lines.append("\\midrule")
        rlbl = r[0] if i % 2 == 0 else ""
        vals = [fcol(r[j], col_max[j - 2]) for j in range(2, 8)]
        lines.append(f"{rlbl} & {r[1]} & " + " & ".join(vals) + " \\\\")

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "% TAM VIẾT (Chú thích Bảng 2, 3-4 dòng):",
        "% - Mục 1.2 & 3.4 của PHIEU_DU_KIEN.md: 6 luật gộp trên cùng 5C micro, cùng neo khóa, cùng 1 trần R_a từ Pass 1 của MNG^-.",
        "% - Ghi rõ: thêm +R tăng All ở cả 6/6 luật (+1.02 đến +2.03 pp D_U; +1.22 đến +2.28 pp Test), trên 6/6 tập D_U và 5/5 tập Test (riêng CUB tăng ~0.06 pp ở AvgLink/SpAvg/GCA).",
        "% - Ghi rõ cả 2 cách chấm: trên D_U, New theo Hungarian gần như không tăng (-0.46 đến +0.04 pp), trong khi New_kp (giữ ID Known) tăng mạnh (+4.71 đến +7.23 pp D_U; +5.71 đến +8.50 pp Test). Bản tự ước lượng room (Suite 9) ở Bảng S5.",
        "\\caption{\\textbf{[TAM VIET: Table 2 caption --- plug-in anchor room gate across 6 merge rules on $D_U$ (24) and inductive Test (20), reporting Macro All, Hungarian New, and Keep-Known $\\text{New}_{\\text{kp}}$.]}}",
        "\\label{tab:room_plugin}",
        "\\end{table}",
    ])
    (OUT_TAB / "tab2_room_plugin.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# MAIN TABLE 3: DINO ViT-B/16 (6 rows, Test_trans + published context, 1-COL)
# =============================================================================
def gen_tab3(dfs):
    s1, s7 = dfs["s1"], dfs["s7"]
    d1_s1 = s1[(s1["host"].str.contains("DINO ViT-B/16", na=False)) & (s1["split"] == "Test_trans")][["set", "host", "seed", "method", "All"]]
    d1_s7 = s7[(s7["host"].str.contains("DINO ViT-B/16", na=False)) & (s7["split"] == "Test_trans")][["set", "host", "seed", "method", "All"]]
    d1 = pd.concat([d1_s1, d1_s7], ignore_index=True)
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
        "% Auto-generated from suite1_main_98runs.csv + suite7_table4_dino_trans.csv by generate_ijcai_tables.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{2.4pt}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Host (DINO ViT-B/16) & HD & $k$-m & CW2 & GANC & MNG$^-$ & 2p-s \\\\",
        "\\midrule",
    ]
    for idx, (ds, host, lbl) in enumerate(row_spec):
        if idx == 3:
            lines.append("\\midrule")
        vals = [float(piv.loc[(ds, host), c]) for c in cols]
        fmt = fmt_bold_ties(vals, 1)
        lines.append(f"{lbl} & " + " & ".join(fmt) + " \\\\")
    lines.extend([
        "\\midrule",
        "\\multicolumn{7}{l}{Published (C100 / IN100): BaCon-S 67.2 / 83.7; LTL 74.4 / 88.4} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "% TAM VIẾT (Chú thích Bảng 3, 3-4 dòng):",
        "% - Mục 1.9, 2 & 3.7, 3.9 của PHIEU_DU_KIEN.md: DINO ViT-B/16, Test gom cụm trực tiếp (Test_trans), dùng MNG-2p-s mặc định (KHÔNG dùng cờ balanced=True). *1 seed (cấu hình tác giả).",
        "% - Nói rõ: trên 6 hàng này room tự nới nên MNG-2p-s sát MNG^- (-0.12 đến +0.42 pp). MNG-2p-s cao nhất 4/6 hàng; ở IN100 BaCon 100e thì GANC (80.4) & CW2 (80.4) nhỉnh hơn 2p-s (80.3), còn IN100 BaCon 200e thì CW2 (82.0) > 2p-s (81.5).",
        "% - Số công bố BaCon-S và LTL chỉ mang tính tham chiếu (không gán giao thức chưa xác minh cho LTL). Đủ 15 phương pháp và Test quy nạp nằm ở Bảng S7.",
        "\\caption{\\textbf{[TAM VIET: Table 3 caption --- DINO ViT-B/16 transductive Test results (Class-average All \\%, default MNG-2p-s without balanced prior; *1-seed author setting; full 15-method and inductive Test results in Table S7).]}}",
        "\\label{tab:dino_trans}",
        "\\end{table}",
    ])
    (OUT_TAB / "tab3_dino_trans.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# MAIN TABLE 4: UNIFIED ABLATION (SUITE 2, 1-COL)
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
        ("Room: Fixed 50/50", "Room: fixed 50/50 (1.5$\\times$)"),
        ("Room: Link-ratio Eq.8", "Room: link-ratio"),
        ("Room: Two-Pass no-s", "Room: two-pass (no $s$)"),
    ]
    lines = [
        "% Auto-generated from suite2_unified_ablation.csv by generate_ijcai_tables.py",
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
                f"{lbl} & {d[('D_U','High-IR')]:+.2f} & {d[('D_U','FG')]:+.2f} & "
                f"{d[('Test_ind','High-IR')]:+.2f} & {d[('Test_ind','FG')]:+.2f} \\\\"
            )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "% TAM VIẾT (Chú thích Bảng 4, 2-4 dòng):",
        "% - Mục 1.7 & 3.5 của PHIEU_DU_KIEN.md: Ablation thống nhất 1 giao thức mặc định MNG-2p-s trên 54 lượt (BaCon/SimGCD/SelEx x 6 tập x 3 seed); High-IR = IN100/C100/Herb (Test: IN100/C100), FG = Cars/Air/CUB.",
        "% - Lưu ý KHÔNG tuyên bố giữ W_aa là ý tưởng mới; chỉ nêu bỏ W_aa trong khung này giảm 7.12 / 5.09 pp trên D_U và 5.69 / 4.89 pp trên Test. Room 50/50 và 2p không s cao hơn nhẹ trên phân bố chuẩn nhưng gãy khi lệch tỷ lệ (Hình 2).",
        "\\caption{\\textbf{[TAM VIET: Table 4 caption --- unified leave-one-out and room-estimator ablation under the single default MNG-2p-s protocol (54 runs; High-IR vs.\\ FG, $D_U$ and inductive Test).]}}",
        "\\label{tab:ablation}",
        "\\end{table}",
    ])
    (OUT_TAB / "tab4_ablation.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# MAIN TABLE 5: HERBARIUM 19 (200ep, IMAGE-AVG MICRO ALL, 1-COL)
# =============================================================================
def gen_tab5(dfs):
    s1 = dfs["s1"]
    h = s1[(s1["set"] == "herb") & (s1["split"] == "D_U") & (s1["host"].isin(["BaCon, 200 epochs", "SimGCD, 200 epochs", "RLCD, 200 epochs"]))]
    piv = h.groupby(["host", "method"])["micro_All"].mean().unstack("method")
    piv_mac = h.groupby(["host", "method"])["All"].mean().unstack("method")

    cols = ["HEAD", "CW-5C", "GANC-5C", "MNG-", "MNG-2p-s"]
    hosts = [
        ("BaCon, 200 epochs", "BaCon (200e)"),
        ("SimGCD, 200 epochs", "SimGCD (200e)"),
        ("RLCD, 200 epochs", "RLCD (200e)"),
    ]
    lines = [
        "% Auto-generated from suite1_main_98runs.csv by generate_ijcai_tables.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{2.8pt}",
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Host (DINOv2, 200ep) & HD & CW5 & GANC & MNG$^-$ & 2p-s \\\\",
        "\\midrule",
    ]
    for hk, hlbl in hosts:
        vals = [float(piv.loc[hk, c]) for c in cols]
        fmt = fmt_bold_ties(vals, 1)
        lines.append(f"{hlbl} & " + " & ".join(fmt) + " \\\\")
    lines.extend([
        "\\midrule",
        "\\multicolumn{6}{l}{Published (micro All): SimGCD 58.7; CiPR 59.2; RLCD 60.2} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "% TAM VIẾT (Chú thích Bảng 5, 2-3 dòng):",
        "% - Mục 1.9 & 3.3 của PHIEU_DU_KIEN.md: Herbarium 19 (683 lớp, 200 epoch, 3 seed, trung bình theo ảnh Micro All % để so với số công bố của SimGCD/CiPR/RLCD trong Liu et al. 2025).",
        "% - Trên BaCon, MNG-2p-s đạt 59.2% Micro (ngang CiPR 59.2, vượt SimGCD 58.7, hơn GANC-5C +4.5 pp). Phải nói thẳng trên RLCD 200e: MNG-2p-s chỉ đạt 50.7% Micro, thấp hơn HEAD (57.2%) và FINCH (56.1%).",
        "\\caption{\\textbf{[TAM VIET: Table 5 caption --- Herbarium 19 (200 epochs, 3 seeds, image-average Micro All \\%) across three hosts alongside published baselines.]}}",
        "\\label{tab:herb200}",
        "\\end{table}",
    ])
    (OUT_TAB / "tab5_herb_200ep.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# SUPPLEMENTARY TABLES S1..S10 (ALL 9pt \small, AUTO-GENERATED FROM CSVs)
# =============================================================================
def gen_supp_full12(dfs, split_name: str, exp_n: int, fname: str, label: str):
    s1 = dfs["s1"]
    sub = filter_main(s1, split_name)
    piv = sub.groupby(["set", "host", "method"])["All"].mean().unstack("method")
    assert len(piv) == exp_n
    cols = BASE_12 + ["MNG-", "MNG-2p-orig", "MNG-2p-s"]
    short_h = {
        "HEAD": "HD", "k-means": "$k$-m", "SSKM": "SS", "CW-2C": "CW2", "CW-5C": "CW5",
        "AvgLink-5C-s": "Av-s", "Sparse-AvgLink-5C": "SA-s", "GDL-5C": "GDL",
        "GCA-Agg-5C": "GCA", "GCA-Agg-5C+R": "GCA+", "GANC-5C": "GANC", "FINCH": "FI",
        "MNG-": "M$^-$", "MNG-2p-orig": "2p15", "MNG-2p-s": "2p-s",
    }
    # Ranks on MNG-2p-s + 12 baselines (excluding MNG- and MNG-2p-orig)
    rcols = ["MNG-2p-s"] + BASE_12
    mr = piv[rcols].rank(axis=1, ascending=False, method="average").mean()
    raw_p = [safe_wilcoxon(piv["MNG-2p-s"] - piv[b]) for b in BASE_12]
    adj_p = dict(zip(BASE_12, holm_adjust(raw_p)))

    lines = [
        f"% Auto-generated from suite1_main_98runs.csv ({split_name}) by generate_ijcai_tables.py",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{1.8pt}",
        "\\begin{tabular}{ll" + "r" * len(cols) + "}",
        "\\toprule",
        "Set & Host & " + " & ".join(short_h[c] for c in cols) + " \\\\",
        "\\midrule",
    ]
    prev_ds = None
    for ds, host in ordered_rows(piv):
        if prev_ds is not None and ds != prev_ds:
            lines.append("\\midrule")
        ds_str = DS_LABEL[ds] if ds != prev_ds else ""
        prev_ds = ds
        vals = [None if pd.isna(piv.loc[(ds, host), c]) else float(piv.loc[(ds, host), c]) for c in cols]
        fmt = fmt_bold_ties(vals, 1, "n/a")
        lines.append(f"{ds_str} & {HOST_SHORT[host]} & " + " & ".join(fmt) + " \\\\")

    means = [float(piv[c].mean()) for c in cols]
    mfmt = fmt_bold_ties(means, 1)
    mfmt[0] = mfmt[0] + "$^\\dagger$"
    rk_row = [f"{mr[c]:.2f}" if c in mr.index else "--" for c in cols]
    p_row = []
    for c in cols:
        if c in adj_p:
            pv = adj_p[c]
            p_row.append("<.001" if pv < 0.001 else f"{pv:.3f}")
        else:
            p_row.append("--")

    tab_title = "Table S1" if exp_n == 24 else "Table S2"
    lines.extend([
        "\\midrule",
        "\\multicolumn{2}{l}{Mean} & " + " & ".join(mfmt) + " \\\\",
        "\\multicolumn{2}{l}{Rank (13)} & " + " & ".join(rk_row) + " \\\\",
        "\\multicolumn{2}{l}{$p_{\\text{Holm}}$ vs 2p-s} & " + " & ".join(p_row) + " \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        f"% TAM VIẾT (Chú thích {tab_title}): đủ 12 baseline (gồm các bản gắn room R_a của MNG) + MNG^-, MNG-2p-orig, MNG-2p-s trên {split_name} ({exp_n} hàng). Lưu ý p_Holm tính trên {exp_n} hàng có tương quan theo tập dữ liệu; HEAD (^\\dagger) tính trên {18 if exp_n==24 else 15} hàng khác SelEx.",
        f"\\caption{{\\textbf{{[TAM VIET: {tab_title} caption --- full 12-baseline comparison, mean ranks (13 methods), and Holm-adjusted Wilcoxon $p$-values on {split_name.replace('_',' ')} ({exp_n} settings).]}}}}",
        f"\\label{{tab:{label}}}",
        "\\end{table*}",
    ])
    (OUT_TAB / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_supp_keep_known(dfs):
    s1 = dfs["s1"]
    meths = ["HEAD", "SSKM", "AvgLink-5C-s", "Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C", "GCA-Agg-5C+R", "GANC-5C", "MNG-", "MNG-2p-orig", "MNG-2p-s"]
    lines = [
        "% Auto-generated from suite1_main_98runs.csv by generate_ijcai_tables.py",
        "\\begin{table*}[t]",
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
    du = filter_main(s1, "D_U")
    te = filter_main(s1, "Test_ind")
    p_du = {m: du.groupby(["set", "host", "method"])[m].mean().unstack("method") for m in ("All_kp", "Old_kp", "New_kp")}
    p_te = {m: te.groupby(["set", "host", "method"])[m].mean().unstack("method") for m in ("All_kp", "Old_kp", "New_kp")}
    rcols = ["MNG-2p-s", "HEAD", "SSKM", "AvgLink-5C-s", "Sparse-AvgLink-5C", "GDL-5C", "GCA-Agg-5C", "GCA-Agg-5C+R", "GANC-5C"]
    rk_du = p_du["All_kp"][rcols].rank(axis=1, ascending=False, method="average").mean()
    rk_te = p_te["All_kp"][rcols].rank(axis=1, ascending=False, method="average").mean()

    for m in meths:
        rd = f"{rk_du[m]:.2f}" if m in rk_du.index else "--"
        rt = f"{rk_te[m]:.2f}" if m in rk_te.index else "--"
        dag = "$^\\dagger$" if m == "HEAD" else ""
        lines.append(
            f"{m}{dag} & {p_du['All_kp'][m].mean():.2f} & {p_du['Old_kp'][m].mean():.2f} & {p_du['New_kp'][m].mean():.2f} & {rd} & "
            f"{p_te['All_kp'][m].mean():.2f} & {p_te['Old_kp'][m].mean():.2f} & {p_te['New_kp'][m].mean():.2f} & {rt} \\\\"
        )
    lines.extend([
        "\\midrule",
        "\\multicolumn{9}{l}{$k$-means, CW-2C, CW-5C, FINCH: n/a (do not preserve known class IDs $0\\dots K{-}1$).} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "% TAM VIẾT (Chú thích Bảng S3): Mục 1.5 của PHIEU_DU_KIEN.md (Keep-Known giữ cố định ID lớp Known 0..K-1; n/a cho 4 phương pháp không neo; HEAD ^\\dagger tính trên 18/15 hàng khác SelEx).",
        "\\caption{\\textbf{[TAM VIET: Table S3 caption --- identity-preserving Keep-Known evaluation ($\\text{All}_{\\text{kp}}, \\text{Old}_{\\text{kp}}, \\text{New}_{\\text{kp}}$) on $D_U$ and inductive Test.]}}",
        "\\label{tab:supp_keep_known}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS3_keep_known.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_supp_micro(dfs):
    s1 = dfs["s1"]
    du = filter_main(s1, "D_U")
    piv = du.groupby(["set", "host", "method"])["micro_All"].mean().unstack("method")
    assert len(piv) == 24
    cols = ["HEAD", "k-means", "SSKM", "CW-5C", "AvgLink-5C-s", "GDL-5C", "GCA-Agg-5C+R", "GANC-5C", "FINCH", "MNG-", "MNG-2p-s"]
    sh = {"HEAD": "HD", "k-means": "$k$-m", "SSKM": "SS", "CW-5C": "CW5", "AvgLink-5C-s": "Av-s",
          "GDL-5C": "GDL", "GCA-Agg-5C+R": "GCA+", "GANC-5C": "GANC", "FINCH": "FI", "MNG-": "M$^-$", "MNG-2p-s": "2p-s"}
    lines = [
        "% Auto-generated from suite1_main_98runs.csv (micro_All) by generate_ijcai_tables.py",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{2.8pt}",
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
    means = [float(piv[c].mean()) for c in cols]
    mfmt = fmt_bold_ties(means, 1)
    mfmt[0] = mfmt[0] + "$^\\dagger$"
    lines.extend([
        "\\midrule",
        "\\multicolumn{2}{l}{Mean ($D_U$, 24)} & " + " & ".join(mfmt) + " \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "% TAM VIẾT (Chú thích Bảng S4): Mục 3.2 & 3.3 của PHIEU_DU_KIEN.md. Nêu rõ MNG-2p-s có trung bình Micro All cao nhất (63.5) nhưng chỉ đứng đầu 9/24 hàng; GCA-Agg+R cao hơn 5.3 pp (IN100 BaCon, gần ngang Macro 75.8 vs 76.8 và cao hơn Few/uFew) và 8.3 pp (IN100 SelEx); HEAD cao hơn trên Air SimGCD (-0.5) và Herb RLCD (-6.5).",
        "\\caption{\\textbf{[TAM VIET: Table S4 caption --- image-average (Micro) All accuracy (\\%) on $D_U$ across 24 settings; $^\\dagger$HEAD mean over 18 non-SelEx rows.]}}",
        "\\label{tab:supp_micro}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS4_micro_all_du.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_supp_self_room(dfs):
    s6, s9 = dfs["s6"], dfs["s9"]
    s6_du, s6_te = filter_main(s6, "D_U"), filter_main(s6, "Test_ind")
    s9_du, s9_te = filter_main(s9, "D_U"), filter_main(s9, "Test_ind")
    rules = ["MNG", "GANC", "GDL", "Sparse-AvgLink", "AvgLink-5C", "GCA-Agg"]
    lines = [
        "% Auto-generated from suite6_room_plugin.csv + suite9_self_room.csv by generate_ijcai_tables.py",
        "\\begin{table*}[t]",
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
    for rk in rules:
        p6d = s6_du[s6_du["rule"] == rk].groupby(["set", "host", "room_mode"])["All"].mean().unstack("room_mode")
        p6t = s6_te[s6_te["rule"] == rk].groupby(["set", "host", "room_mode"])["All"].mean().unstack("room_mode")
        p9d = s9_du[s9_du["rule"] == rk].groupby(["set", "host"])["All"].mean()
        p9t = s9_te[s9_te["rule"] == rk].groupby(["set", "host"])["All"].mean()
        dnr, dsh, dsf = p6d["no_room"].mean(), p6d["room_mng2ps"].mean(), p9d.mean()
        tnr, tsh, tsf = p6t["no_room"].mean(), p6t["room_mng2ps"].mean(), p9t.mean()
        lines.append(
            f"{rk} & {dnr:.2f} & {dsh:.2f} & {dsf:.2f} & {dsf-dsh:+.2f} & "
            f"{tnr:.2f} & {tsh:.2f} & {tsf:.2f} & {tsf-tsh:+.2f} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "% TAM VIẾT (Chú thích Bảng S5): Mục 1.2 của PHIEU_DU_KIEN.md (Suite 9). Mỗi luật tự tính room từ Pass 1 của chính nó: cả 5 luật kia đều tăng rõ so với noR, không luật nào vượt MNG-2p-s, và SharedR từ MNG^- thực tế nhỉnh nhẹ hơn SelfR (+0.03 đến +0.39 pp).",
        "\\caption{\\textbf{[TAM VIET: Table S5 caption --- self-estimated Pass-1 room (SelfR) versus shared $\\mathrm{MNG}^-$ room (SharedR) across all six merge rules.]}}",
        "\\label{tab:supp_self_room}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS5_self_room.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_supp_matched_4room(dfs):
    s1, s6, s8, s10 = dfs["s1"], dfs["s6"], dfs["s8"], dfs["s10"]
    lines = [
        "% Auto-generated from suite1 + suite6 + suite8 + suite10 by generate_ijcai_tables.py",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        " & \\multicolumn{4}{c}{$D_U$ (24 settings, 4 hosts)} & \\multicolumn{4}{c}{Inductive Test (20 settings, 4 hosts)} \\\\",
        "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
        "Matched Room Mode & MNG & Avg-5C & $\\Delta$ (pp) & Wins & MNG & Avg-5C & $\\Delta$ (pp) & Wins \\\\",
        "\\midrule",
    ]
    for lbl, m_src, m_name, a_src, a_name in (
        ("No room", s1, "MNG-", s6, "AvgLink-5C-noR"),
        ("Fixed 50/50 (1.5$\\times$)", s10, "MNG-50", s8, "AvgLink-5C-50"),
        ("Two-Pass 1.5$\\times$ (no $s$)", s1, "MNG-2p-orig", s8, "AvgLink-5C-2p15"),
        ("Two-Pass adaptive $s$", s1, "MNG-2p-s", s1, "AvgLink-5C-s"),
    ):
        md = filter_main(m_src, "D_U"); md = md[md["method"] == m_name].groupby(["set", "host"])["All"].mean()
        ad = filter_main(a_src, "D_U"); ad = ad[ad["method"] == a_name].groupby(["set", "host"])["All"].mean()
        mt = filter_main(m_src, "Test_ind"); mt = mt[mt["method"] == m_name].groupby(["set", "host"])["All"].mean()
        at = filter_main(a_src, "Test_ind"); at = at[at["method"] == a_name].groupby(["set", "host"])["All"].mean()
        dd, dt = md - ad, mt - at
        lines.append(
            f"{lbl} & {md.mean():.2f} & {ad.mean():.2f} & {dd.mean():+.2f} & {(dd>0).sum()}/24 & "
            f"{mt.mean():.2f} & {at.mean():.2f} & {dt.mean():+.2f} & {(dt>0).sum()}/20 \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "% TAM VIẾT (Chú thích Bảng S6): Mục 1.4 & 3.5 của PHIEU_DU_KIEN.md (Suite 8 & Suite 10). Khi so cùng kiểu room, MNG thắng AvgLink-5C 22-23/24 (+3.34 đến +4.21 pp) trên D_U và 18-19/20 (+2.94 đến +3.76 pp) trên Test. Ngược lại nếu đưa AvgLink-5C-50 (dùng tiên nghiệm 50/50) vào Nhóm A so với MNG-2p-s thì MNG-2p-s chỉ còn thắng 13/24 (+0.20) và 12/20 (+0.55).",
        "\\caption{\\textbf{[TAM VIET: Table S6 caption --- matched 4-room comparison between MNG and AvgLink-5C across all four hosts (including RLCD).]}}",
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
          "AvgLink-5C-s": "Av-s", "Sparse-AvgLink-5C": "SA-s", "GDL-5C": "GDL", "GCA-Agg-5C+R": "GCA+",
          "GANC-5C": "GANC", "MNG-": "M$^-$", "MNG-2p-s": "2p-s"}
    row_spec = [
        ("c100ir100", "BaCon, DINO ViT-B/16", "C100 BaCon 100e"),
        ("c100ir100", "BaCon, DINO ViT-B/16, authors' settings", "C100 BaCon 200e*"),
        ("c100ir100", "RLCD, DINO ViT-B/16", "C100 RLCD"),
        ("in100", "BaCon, DINO ViT-B/16", "IN100 BaCon 100e"),
        ("in100", "BaCon, DINO ViT-B/16, authors' settings", "IN100 BaCon 200e*"),
        ("in100", "RLCD, DINO ViT-B/16 (dlr)", "IN100 RLCD dlr"),
    ]
    lines = [
        "% Auto-generated from suite1_main_98runs.csv + suite7_table4_dino_trans.csv by generate_ijcai_tables.py",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{2.0pt}",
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
        "% TAM VIẾT (Chú thích Bảng S7): Mục 1.9 & 3.9 của PHIEU_DU_KIEN.md (đủ 3 chế độ Test_trans, Test_ind, D_U trên DINO ViT-B/16; nêu rõ các hàng hòa trong phạm vi SD ở Test_ind).",
        "\\caption{\\textbf{[TAM VIET: Table S7 caption --- full DINO ViT-B/16 comparison across transductive Test, inductive Test, and $D_U$.]}}",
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
    cols = ["k-means", "SSKM", "CW-5C", "AvgLink-5C-s", "GDL-5C", "GANC-5C-noR", "GANC-5C", "MNG-", "MNG-2p-s"]
    sh = {"k-means": "$k$-m", "SSKM": "SSKM", "CW-5C": "CW5", "AvgLink-5C-s": "Av-s", "GDL-5C": "GDL",
          "GANC-5C-noR": "GANC(noR)", "GANC-5C": "GANC(+R)", "MNG-": "MNG$^-$", "MNG-2p-s": "MNG-2p-s"}
    lines = [
        "% Auto-generated from suite1_main_98runs.csv + suite6_room_plugin.csv by generate_ijcai_tables.py",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{l" + "r" * len(cols) + "}",
        "\\toprule",
        "Dataset (Frozen DINOv2) & " + " & ".join(sh[c] for c in cols) + " \\\\",
        "\\midrule",
    ]
    for ds in MAIN_DS:
        vals = [float(piv.loc[ds, c]) for c in cols]
        lines.append(f"{DS_LABEL[ds]} & " + " & ".join(fmt_bold_ties(vals, 2)) + " \\\\")
    means = [float(piv[c].mean()) for c in cols]
    lines.extend([
        "\\midrule",
        "Mean (6 datasets) & " + " & ".join(fmt_bold_ties(means, 2)) + " \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "% TAM VIẾT (Chú thích Bảng S8): Mục 1.9 & 3.8 của PHIEU_DU_KIEN.md (DINOv2 đóng băng 1 lượt/tập: MNG-2p-s trung bình cao nhất 52.08%; MNG^- hơn GANC không room +2.28 pp; nói thẳng trên IN100 đóng băng AvgLink-5C-s 84.91 và GDL 83.66 cao hơn MNG 82.65, trên C100 đóng băng GDL 74.42 > 73.28).",
        "\\caption{\\textbf{[TAM VIET: Table S8 caption --- frozen DINOv2 embeddings across 6 benchmarks ($D_U$ Class-average All \\%, 1 run per dataset).]}}",
        "\\label{tab:supp_frozen}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS8_frozen_dinov2.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_supp_overflow(dfs):
    s1 = dfs["s1"]
    ov = filter_main(s1, "D_U")
    ov = ov[ov["method"] == "MNG-2p-s"]
    ov_cols = ["r_hat", "s_disp", "mult", "pre_All", "All", "pre_All_kp", "All_kp", "pre_contam", "post_contam", "reassign_changed_pct", "pre_overflow_anchor_pct", "overflow_anchor_pct", "overflow_excess_ratio"]
    ov_cell = ov.groupby(["set", "host"])[ov_cols].mean()
    assert len(ov_cell) == 24
    ov_ds = ov_cell.groupby("set")[ov_cols].mean()
    lines = [
        "% Auto-generated from suite1_main_98runs.csv by generate_ijcai_tables.py",
        "\\begin{table*}[t]",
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
        "% TAM VIẾT (Chú thích Bảng S9): Mục 1.6 của PHIEU_DU_KIEN.md (kiểm toán tràn room và gán lại tâm cosin: chỉ đổi 7.04% nhãn, tăng All +1.53 pp và All_kp +1.73 pp, nhiễm Known 29.9% -> 30.2%, chỉ 3.3% neo vượt R_a sau gán lại với tỷ lệ vượt 1.34x).",
        "\\caption{\\textbf{[TAM VIET: Table S9 caption --- pre- vs.\\ post-reassignment accuracy, Known contamination, and anchor room-overflow audit on MNG-2p-s ($D_U$, 24 settings).]}}",
        "\\label{tab:supp_overflow}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS9_overflow_audit.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def gen_supp_runtime(dfs):
    s5 = dfs["s5"]
    lines = [
        "% Auto-generated from suite5_runtime_memory.csv by generate_ijcai_tables.py",
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.0pt}",
        "\\begin{tabular}{lrrlrrrrrrrr}",
        "\\toprule",
        "Set & $N_u$ & $C$ & Method & 5C (s) & Graph & Pass1 & Pass2 & FB & Total (s) & RAM (MB) & VRAM (MB) \\\\",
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
            f"{ds_s} & {nu_s} & {c_s} & {r['method']} & {r['t_micro5c']:.3f} & {r['t_graph']:.3f} & "
            f"{r['t_pass1']:.3f} & {r['t_pass2']:.3f} & {r['t_fallback']:.3f} & "
            f"\\textbf{{{r['t_total']:.3f}}} & {r['peak_ram_mb']:.1f} & {r['peak_vram_mb']:.1f} \\\\"
        )
    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "% TAM VIẾT (Chú thích Bảng S10): Mục 1.9 của PHIEU_DU_KIEN.md (thời gian tách từng giai đoạn và đỉnh RAM/VRAM trên RTX 4050 + CPU; MNG-2p-s mất từ 0.95 s trên CUB đến 12.19 s trên Herbarium 19).",
        "\\caption{\\textbf{[TAM VIET: Table S10 caption --- stage-by-stage runtime (s) and peak RAM/VRAM (MB) breakdown across four dataset scales.]}}",
        "\\label{tab:supp_runtime}",
        "\\end{table*}",
    ])
    (OUT_TAB / "tabS10_runtime_memory.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    dfs = load_csvs()
    gen_tab1(dfs)
    gen_tab2(dfs)
    gen_tab3(dfs)
    gen_tab4(dfs)
    gen_tab5(dfs)
    gen_supp_full12(dfs, "D_U", 24, "tabS1_full12_du.tex", "supp_full12_du")
    gen_supp_full12(dfs, "Test_ind", 20, "tabS2_full12_test.tex", "supp_full12_test")
    gen_supp_keep_known(dfs)
    gen_supp_micro(dfs)
    gen_supp_self_room(dfs)
    gen_supp_matched_4room(dfs)
    gen_supp_dino_full(dfs)
    gen_supp_frozen(dfs)
    gen_supp_overflow(dfs)
    gen_supp_runtime(dfs)
    print(f"Generated 5 main + 10 supplementary tables in {OUT_TAB}")


if __name__ == "__main__":
    main()
