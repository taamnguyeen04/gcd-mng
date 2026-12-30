"""Build revised v3 figures (print-legible fonts, no in-figure titles) and IJCAI-27 tables
implementing unified assumption-free Two-Pass MNG (MNG-2p) and addressing every item from the
Dec 30 evening peer review:
  - Unified assumption-free Two-Pass MNG as the single primary MNG method in Tables 1, 2, 3
  - Moves fixed 50/50 prior and Eq. 7 mutual-link ratio estimator into Table 5 (Ablation)
  - Full 0.33x..9.0x stress-test figure (Fig 5) with larger print-legible fonts, no in-figure title
  - Drops broken difflr=False RLCD DINO ViT-B/16 IN100 row from Table 4; discloses AvgLink-5C on C100
  - Adds Image-Average (micro) All on D_U table to Supplementary Section A
  - Unified ddof=1 sample std everywhere (no +/-0.0 on 1-seed rows)
"""
from __future__ import annotations

import csv
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PACK_V2 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v2")
PROJ = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ijcai27_mng_paper")
TAB_DIR = PROJ / "tables"
FIG_DIR = PROJ / "figures"

ALL_CSV = Path(r"D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v14\report_mng\all_scores.csv")
ABL_CSV = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\report_ablation2_full_3host\ablation_scores.csv")
PB_CSV = PACK_V2 / "part_b_scores.csv"
TP_CSV = PACK_V2 / "twopass_mng_scores.csv"
STRESS_2P_CSV = PACK_V2 / "exp4_stress_twopass.csv"
RT_CSV = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack\exp5_runtime.csv")
SHAP_CSV = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\shapley\shapley_summary.csv")

DS_MAIN_6 = [
    ("in100", "IN100-LT (213)"),
    ("c100ir100", "C100-LT (100)"),
    ("herb", "Herbarium (46)"),
    ("cars", "Cars (10)"),
    ("air", "Aircraft (10)"),
    ("cub", "CUB-200 (10)"),
]
HOSTS_4 = ("BaCon", "SimGCD", "SelEx", "RLCD", "DINOv2 frozen")
HOST_SHORT = {"BaCon": "BaCon", "SimGCD": "SimGCD", "SelEx": "SelEx", "RLCD": "RLCD", "DINOv2 frozen": "DINOv2 (0ep)"}
HOST_EP = {
    ("in100", "BaCon"): "100", ("in100", "SimGCD"): "100", ("in100", "SelEx"): "20", ("in100", "RLCD"): "100", ("in100", "DINOv2 frozen"): "0",
    ("c100ir100", "BaCon"): "100", ("c100ir100", "SimGCD"): "100", ("c100ir100", "SelEx"): "20", ("c100ir100", "RLCD"): "100", ("c100ir100", "DINOv2 frozen"): "0",
    ("herb", "BaCon"): "50", ("herb", "SimGCD"): "50", ("herb", "SelEx"): "50", ("herb", "RLCD"): "200", ("herb", "DINOv2 frozen"): "0",
    ("cars", "BaCon"): "100", ("cars", "SimGCD"): "100", ("cars", "SelEx"): "50", ("cars", "RLCD"): "100", ("cars", "DINOv2 frozen"): "0",
    ("air", "BaCon"): "100", ("air", "SimGCD"): "100", ("air", "SelEx"): "50", ("air", "RLCD"): "100", ("air", "DINOv2 frozen"): "0",
    ("cub", "BaCon"): "100", ("cub", "SimGCD"): "100", ("cub", "SelEx"): "50", ("cub", "RLCD"): "100", ("cub", "DINOv2 frozen"): "0",
}


def mean_std(arr: list[float]) -> tuple[float | None, float | None, int]:
    if not arr:
        return None, None, 0
    m = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else None
    return m, sd, len(arr)


def fmt_ranks(vals, stds=None, dec=1, bold_indices=None):
    """Rank-1 bold, rank-2 underline across non-None values; std omitted if None (1-seed)."""
    check_idx = range(len(vals)) if bold_indices is None else bold_indices
    valid = sorted({round(vals[i], dec) for i in check_idx if vals[i] is not None}, reverse=True)
    r1 = valid[0] if len(valid) >= 1 else None
    r2 = valid[1] if len(valid) >= 2 else None
    out = []
    for i, v in enumerate(vals):
        if v is None:
            out.append("--")
            continue
        rv = round(v, dec)
        s = f"{v:.{dec}f}"
        if stds is not None and stds[i] is not None:
            s = f"{v:.{dec}f}$\\pm${stds[i]:.{dec}f}"
        if i in check_idx:
            if rv == r1:
                s = f"\\textbf{{{s}}}"
            elif rv == r2:
                s = f"\\underline{{{s}}}"
        out.append(s)
    return out


def plot_stress_test_v3():
    """Print-legible Stress-Test Figure (0.33x..9.0x) with Two-Pass MNG, large fonts, NO in-figure title."""
    st = defaultdict(list)
    with open(STRESS_2P_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            st[(r["dataset"], float(r["ratio"]), r["method"])].append(float(r["All"]))

    ratios = [0.33, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 9.0]
    xidx = np.arange(len(ratios))
    xlabels = ["0.33×", "0.5×", "0.75×", "1×", "1.5×", "2×", "3×", "9×"]

    styles = [
        ("k-means", "#D55E00", "-", "o", 2.0, 6.0),
        ("SSKM", "#CC79A7", "-", "s", 2.0, 6.0),
        ("Cap-Ward", "#E69F00", "-", "^", 2.2, 6.5),
        ("MNG⁻ (no room)", "#56B4E9", "--", "D", 2.3, 6.0),
        ("MNG (50/50 prior)", "#0072B2", ":", "v", 2.5, 6.5),
        ("MNG (Two-Pass, ours)", "#009E73", "-", "o", 3.1, 7.2),
    ]
    key_map = {
        "MNG⁻ (no room)": "MNG-",
        "MNG (50/50 prior)": "MNG (50/50)",
        "MNG (Two-Pass, ours)": "MNG-2p",
    }

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    # Designed for single-column width in IJCAI-27 (3.3 in) -> render at 7.4x3.8 in with large 12-13pt fonts
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.85), sharey=False)
    for ax, (ds_k, ds_n) in zip(axes, (("in100", "IN100-LT (IR 213)"), ("c100ir100", "C100-LT (IR 100)"))):
        ax.axvline(ratios.index(1.0), color="#777777", linestyle=":", linewidth=1.3)
        ax.axvspan(ratios.index(1.5) + 0.5, len(ratios) - 0.4, color="#FFE8E8", alpha=0.45, zorder=0)
        for lbl, col, ls, mk, lw, ms in styles:
            mkey = key_map.get(lbl, lbl)
            ys = [float(np.mean(st[(ds_k, r, mkey)])) for r in ratios]
            ax.plot(xidx, ys, color=col, linestyle=ls, marker=mk, markersize=ms, linewidth=lw,
                    label=lbl if ds_k == "in100" else None, zorder=3 if "Two-Pass" in lbl else 2)
        ax.set_xticks(xidx)
        ax.set_xticklabels(xlabels, fontsize=10.5, rotation=30, ha="right")
        ax.tick_params(axis="y", labelsize=11.0)
        ax.set_xlabel("True Known $D_U / D_L$ ratio", fontsize=11.5, fontweight="bold")
        ax.set_title(ds_n, fontsize=12.5, fontweight="bold", pad=6)
        ax.grid(True, linestyle="--", alpha=0.30)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("$D_U$ Class-Avg All (%)", fontsize=11.5, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.02),
               frameon=True, fontsize=10.5, columnspacing=1.1, handlelength=2.2)
    fig.tight_layout(rect=[0, 0.14, 1, 1.0])
    for ext in ("png", "pdf"):
        out_p = PACK_V2 / f"fig4_room_stress_test.{ext}"
        fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
        shutil.copy2(out_p, FIG_DIR / f"fig4_room_stress_test.{ext}")
    plt.close(fig)
    print("[DONE] Wrote print-legible v3 fig4_room_stress_test (0.33x..9.0x, Two-Pass MNG, no suptitle)")


def plot_error_mechanism_v3():
    """Print-legible Diagnostic Breakdown Figure (larger fonts, NO redundant suptitle)."""
    data = defaultdict(list)
    with open(ALL_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            host = r.get("features of") or r.get("arm")
            if host in ("BaCon", "SimGCD", "SelEx") and r["scorer"] in ("RAW+KM", "SSKM", "RAW+CW", "MNG-", "MNG"):
                data[(r["split"], r["set"], host, r["scorer"])].append(r)

    scorers = ("RAW+KM", "SSKM", "RAW+CW", "MNG-", "MNG")
    sc_label = {"RAW+KM": "k-means", "SSKM": "SSKM", "RAW+CW": "Cap-Ward", "MNG-": "MNG⁻", "MNG": "MNG"}
    pal = {"RAW+KM": "#D55E00", "SSKM": "#CC79A7", "RAW+CW": "#E69F00", "MNG-": "#56B4E9", "MNG": "#0072B2"}
    metrics_cfg = [
        ("Few", "All-Class Tail (Few ↑)"),
        ("uFew", "Rare Novel (uFew ↑)"),
        ("N->K", "Novel→Known (N→K ↓)"),
        ("starved", "Starved Classes (% ↓)"),
    ]
    groups = [
        ("High-IR\n($D_U$)", "D_U", ("in100", "c100ir100", "herb")),
        ("FG\n($D_U$)", "D_U", ("air", "cars", "cub")),
        ("High-IR\n(Test)", "Test", ("in100", "c100ir100")),
        ("FG\n(Test)", "Test", ("air", "cars", "cub")),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 4, figsize=(12.6, 3.6))
    x = np.arange(len(groups))
    w = 0.155
    for mi, (col, title) in enumerate(metrics_cfg):
        ax = axes[mi]
        for si, sc in enumerate(scorers):
            vals = []
            for _, sp, dss in groups:
                cm = []
                for ds in dss:
                    for h in ("BaCon", "SimGCD", "SelEx"):
                        rs = data.get((sp, ds, h, sc), [])
                        if rs:
                            cm.append(float(np.mean([float(r[col]) for r in rs])))
                vals.append(float(np.mean(cm)) if cm else 0.0)
            ax.bar(x + (si - 2) * w, vals, width=w, color=pal[sc], edgecolor="white", linewidth=0.4,
                   label=sc_label[sc] if mi == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels([g[0] for g in groups], fontsize=10.0)
        ax.tick_params(axis="y", labelsize=10.0)
        ax.set_title(title, fontsize=11.2, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.25)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Percentage (%)", fontsize=11.0, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=10.8)
    fig.tight_layout(rect=[0, 0.11, 1, 1.0])
    for ext in ("png", "pdf"):
        out_p = PACK_V2 / f"fig5_error_mechanism.{ext}"
        fig.savefig(out_p, dpi=300, bbox_inches="tight", facecolor="white")
        shutil.copy2(out_p, FIG_DIR / f"fig5_error_mechanism.{ext}")
    plt.close(fig)
    print("[DONE] Wrote print-legible v3 fig5_error_mechanism (no suptitle)")


def build_all_tables():
    sc = defaultdict(list)
    for csv_p in (ALL_CSV, PACK_V2 / "frozen_air_cub_classic.csv", PACK_V2 / "rlcd_classic_scores.csv"):
        if not csv_p.is_file():
            continue
        with open(csv_p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                host = r.get("features of") or r.get("arm")
                sc[(r["split"], r["set"], host, r["scorer"])].append(r)

    pb = defaultdict(list)
    for csv_p in (PB_CSV, PACK_V2 / "rlcd_part_b_scores.csv", TP_CSV):
        if not csv_p.is_file():
            continue
        with open(csv_p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                pb[(r["split"], r["set"], r["features of"], r["method"])].append(r)

    def get_ms(src, split, ds, arm, meth, col="All"):
        rs = src.get((split, ds, arm, meth), [])
        return mean_std([float(r[col]) for r in rs])

    TAB_DIR.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # TABLE 1: Main D_U — Unified Assumption-Free Two-Pass MNG (MNG-2p)!
    # =========================================================================
    lines = [
        "\\begin{table*}[t]",
        "    \\centering",
        "    \\scriptsize",
        "    \\renewcommand{\\arraystretch}{0.82}",
        "    \\setlength{\\tabcolsep}{3.6pt}",
        "    \\begin{tabular}{llrrrrrrrrrr}",
        "        \\toprule",
        "        Dataset (IR) & Host (ep) & HEAD & $k$-m & SSKM & CW-2C & CW-5C & Avg-5C & FINCH & MNG$^-$ & MNG & Old / New \\\\",
        "        \\midrule",
    ]
    for di, (ds_k, ds_n) in enumerate(DS_MAIN_6):
        hosts_here = [h for h in HOSTS_4 if ("D_U", ds_k, h, "MNG-2p") in pb]
        for hi, h in enumerate(hosts_here):
            vals = []
            for m_sc in ("HEAD", "RAW+KM", "SSKM", "RAW+CW"):
                if (h in ("SelEx", "DINOv2 frozen")) and m_sc == "HEAD":
                    vals.append(None)
                else:
                    vals.append(get_ms(sc, "D_U", ds_k, h, m_sc, "All")[0])
            for m_pb in ("CW-5C", "AvgLink-5C", "FINCH"):
                vals.append(get_ms(pb, "D_U", ds_k, h, m_pb, "All")[0])
            vals.append(get_ms(sc, "D_U", ds_k, h, "MNG-", "All")[0])
            vals.append(get_ms(pb, "D_U", ds_k, h, "MNG-2p", "All")[0])
            cells = fmt_ranks(vals, None, 1)
            old_m = get_ms(pb, "D_U", ds_k, h, "MNG-2p", "Old")[0]
            new_m = get_ms(pb, "D_U", ds_k, h, "MNG-2p", "New")[0]
            on_str = f"{old_m:.1f}/{new_m:.1f}" if (old_m is not None and new_m is not None) else "--"
            ep = HOST_EP[(ds_k, h)]
            h_lbl = f"DINOv2 ({ep})" if h == "DINOv2 frozen" else f"{HOST_SHORT[h]} ({ep})"
            pref = f"\\multirow{{{len(hosts_here)}}}{{*}}{{{ds_n}}}" if hi == 0 else ""
            lines.append(f"        {pref} & {h_lbl} & " + " & ".join(cells) + f" & {on_str} \\\\")
        if di < len(DS_MAIN_6) - 1:
            lines.append("        \\midrule")
    lines += [
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\caption{Main results on unlabelled $D_U$ (class-average All \\%, DINOv2 ViT-B/14; rightmost column shows MNG Old/New). MNG uses our unified assumption-free two-pass ratio estimator $\\hat{r}_{\\mathrm{2p}}$ (no 50/50 split prior); MNG$^-$ disables anchor room ($R_a{=}+\\infty$). Trained hosts use 3 seeds (BaCon Cars/Air/CUB: 5 seeds); Frozen DINOv2 is 1 run (0ep). \\textbf{Bold}: best; \\underline{underline}: second-best. Full mean$\\pm$std ($\\mathrm{ddof}{=}1$) and image-average (micro) $D_U$ All appear in Supplementary Section~A.}",
        "    \\label{tab:main_du}",
        "\\end{table*}",
    ]
    (TAB_DIR / "main_du.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # =========================================================================
    # TABLE 2: Primary Test Table = STRICTLY INDUCTIVE (Two-Pass MNG-ind!)
    # =========================================================================
    lines = [
        "\\begin{table*}[t]",
        "    \\centering",
        "    \\scriptsize",
        "    \\renewcommand{\\arraystretch}{0.82}",
        "    \\setlength{\\tabcolsep}{4.0pt}",
        "    \\begin{tabular}{llrrrrrrrrr}",
        "        \\toprule",
        "        Dataset (IR) & Host & HEAD & $k$-m & SSKM & CW-2C & CW-5C & Avg-5C & FINCH & MNG-ind & Old / New \\\\",
        "        \\midrule",
    ]
    dss_t = [d for d in DS_MAIN_6 if d[0] != "herb"]
    for di, (ds_k, ds_n) in enumerate(dss_t):
        hosts_here = [h for h in HOSTS_4 if ("Test", ds_k, h, "MNG-2p-ind") in pb]
        for hi, h in enumerate(hosts_here):
            vals = []
            for m_sc in ("HEAD", "RAW+KM-ind", "SSKM-ind", "RAW+CW-ind"):
                if (h in ("SelEx", "DINOv2 frozen")) and m_sc == "HEAD":
                    vals.append(None)
                else:
                    vals.append(get_ms(sc, "Test", ds_k, h, m_sc, "All")[0])
            for m_pb in ("CW-5C-ind", "AvgLink-5C-ind", "FINCH-ind", "MNG-2p-ind"):
                vals.append(get_ms(pb, "Test", ds_k, h, m_pb, "All")[0])
            cells = fmt_ranks(vals, None, 1)
            old_m = get_ms(pb, "Test", ds_k, h, "MNG-2p-ind", "Old")[0]
            new_m = get_ms(pb, "Test", ds_k, h, "MNG-2p-ind", "New")[0]
            on_str = f"{old_m:.1f}/{new_m:.1f}" if (old_m is not None and new_m is not None) else "--"
            pref = f"\\multirow{{{len(hosts_here)}}}{{*}}{{{ds_n}}}" if hi == 0 else ""
            lines.append(f"        {pref} & {HOST_SHORT[h]} & " + " & ".join(cells) + f" & {on_str} \\\\")
        if di < len(dss_t) - 1:
            lines.append("        \\midrule")
    lines += [
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\caption{Primary Test evaluation under the strictly \\textbf{inductive} protocol (prototypes computed on $D_U$ via two-pass MNG and frozen; no clustering on Test; class-average All \\%, rightmost column shows MNG-ind Old/New). Transductive Test clustering (assuming balanced Test $e_a{=}N/C$) is reported separately in Supplementary Table~4.}",
        "    \\label{tab:main_test}",
        "\\end{table*}",
    ]
    (TAB_DIR / "main_test.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # =========================================================================
    # TABLE 3: Herbarium 19 (200ep, DINOv2 ViT-B/14, micro All %, ddof=1!)
    # =========================================================================
    lines = [
        "\\begin{table}[tb]",
        "    \\centering",
        "    \\scriptsize",
        "    \\renewcommand{\\arraystretch}{0.88}",
        "    \\setlength{\\tabcolsep}{3.5pt}",
        "    \\begin{tabular}{llr}",
        "        \\toprule",
        "        Method (DINOv2 ViT-B/14, 200ep) & Source / Grouping & All (\\%) \\\\",
        "        \\midrule",
        "        SimGCD~\\cite{wen2023simgcd} & Published~\\cite{liu2025rlcd} & 58.7 \\\\",
        "        CiPR~\\cite{hao2024cipr} & Published~\\cite{liu2025rlcd} & 59.2 \\\\",
        "        RLCD~\\cite{liu2025rlcd} & Published~\\cite{liu2025rlcd} & \\underline{60.2} \\\\",
        "        \\midrule",
    ]
    herb_arms = [("SimGCD, 200 epochs", "SimGCD (repro)"), ("BaCon, 200 epochs", "BaCon (repro)")]
    for ai, (arm, lbl) in enumerate(herb_arms):
        entries = [
            ("HEAD", get_ms(sc, "D_U", "herb", arm, "HEAD", "micro All")),
            ("CW-5C", get_ms(pb, "D_U", "herb", arm, "CW-5C", "micro All")),
            ("AvgLink-5C", get_ms(pb, "D_U", "herb", arm, "AvgLink-5C", "micro All")),
            ("MNG$^-$ (no room)", get_ms(sc, "D_U", "herb", arm, "MNG-", "micro All")),
            ("MNG (Two-Pass, ours)", get_ms(pb, "D_U", "herb", arm, "MNG-2p", "micro All")),
            ("MNG (50/50 prior*)", get_ms(sc, "D_U", "herb", arm, "MNG", "micro All")),
        ]
        for sc_lbl, (m, sd, _) in entries:
            if m is None:
                continue
            s = f"{m:.1f}$\\pm${sd:.1f}" if sd is not None else f"{m:.1f}"
            if arm.startswith("BaCon") and "50/50" in sc_lbl:
                s = f"\\textbf{{{s}}}"
            elif arm.startswith("BaCon") and "Two-Pass" in sc_lbl:
                s = f"\\underline{{{s}}}"
            lines.append(f"        {lbl} & {sc_lbl} & {s} \\\\")
        if ai < len(herb_arms) - 1:
            lines.append("        \\midrule")
    lines += [
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\caption{Herbarium 19 (200ep, 3 seeds, DINOv2 ViT-B/14, image-average All \\%, $\\mathrm{ddof}{=}1$). Assumption-free Two-Pass MNG on BaCon matches published RLCD ($60.2\\%$ vs.\\ $60.2\\%$); *adding the 50/50 split prior reaches $61.3\\%$.}",
        "    \\label{tab:herb200}",
        "\\end{table}",
    ]
    (TAB_DIR / "herb200.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # =========================================================================
    # TABLE 4: Controlled DINO ViT-B/16 SOTA — drops broken difflr=False RLCD IN100!
    # =========================================================================
    in100_100 = {m: get_ms(sc, "Test", "in100", "BaCon, DINO ViT-B/16", m, "All") for m in ("RAW+KM", "RAW+CW", "MNG-", "MNG")}
    c100_100 = {m: get_ms(sc, "Test", "c100ir100", "BaCon, DINO ViT-B/16", m, "All") for m in ("RAW+KM", "RAW+CW", "MNG-", "MNG")}
    in100_200 = {m: get_ms(sc, "Test", "in100", "BaCon, DINO ViT-B/16, authors' settings", m, "All") for m in ("RAW+KM", "MNG-", "MNG")}
    c100_200 = {m: get_ms(sc, "Test", "c100ir100", "BaCon, DINO ViT-B/16, authors' settings", m, "All") for m in ("RAW+KM", "MNG-", "MNG")}
    c100_rlcd_h = get_ms(sc, "Test", "c100ir100", "RLCD, DINO ViT-B/16", "HEAD", "All")
    c100_rlcd_avg = get_ms(pb, "Test", "c100ir100", "RLCD, DINO ViT-B/16", "AvgLink-5C", "All")
    c100_rlcd_mng = get_ms(sc, "Test", "c100ir100", "RLCD, DINO ViT-B/16", "MNG", "All")

    def fms(t):
        m, sd, _ = t
        return "--" if m is None else (f"{m:.1f}$\\pm${sd:.1f}" if sd is not None else f"{m:.1f}")

    lines = [
        "\\begin{table}[tb]",
        "    \\centering",
        "    \\scriptsize",
        "    \\renewcommand{\\arraystretch}{0.88}",
        "    \\setlength{\\tabcolsep}{3.5pt}",
        "    \\begin{tabular}{llrr}",
        "        \\toprule",
        "        Method (DINO ViT-B/16) & Protocol & IN100-LT & C100-LT \\\\",
        "        \\midrule",
        "        BaCon-S~\\cite{bacon2023dagcd} & Published (200ep, $k$-m) & \\underline{83.7} & 67.2 \\\\",
        "        LTL~\\cite{hoang2025ltl} & Published (200ep, $k$-m) & \\textbf{88.4} & \\textbf{74.4} \\\\",
        "        \\midrule",
        f"        BaCon repro (100ep, 3s) & $k$-means (last ep) & {fms(in100_100['RAW+KM'])} & {fms(c100_100['RAW+KM'])} \\\\",
        f"        BaCon repro + CW-2C & Cap-Ward & {fms(in100_100['RAW+CW'])} & {fms(c100_100['RAW+CW'])} \\\\",
        f"        BaCon repro + MNG$^-$ & No room (trans.) & {fms(in100_100['MNG-'])} & {fms(c100_100['MNG-'])} \\\\",
        f"        BaCon repro + MNG & Full (trans.) & {fms(in100_100['MNG'])} & {fms(c100_100['MNG'])} \\\\",
        "        \\midrule",
        f"        BaCon author cfg (200ep, 1s) & $k$-means (last ep) & {fms(in100_200['RAW+KM'])} & {fms(c100_200['RAW+KM'])} \\\\",
        f"        BaCon author cfg + MNG & Full (trans.) & {fms(in100_200['MNG'])} & \\underline{{{fms(c100_200['MNG'])}}} \\\\",
        "        \\midrule",
        f"        RLCD repro (200ep, 3s) & HEAD (last ep) & -- & {fms(c100_rlcd_h)} \\\\",
        f"        RLCD repro + AvgLink-5C & Transductive & -- & {fms(c100_rlcd_avg)} \\\\",
        f"        RLCD repro + MNG & Full (trans.) & -- & {fms(c100_rlcd_mng)} \\\\",
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\caption{Controlled DINO ViT-B/16 comparison on Test (All \\%, $\\mathrm{ddof}{=}1$). LTL remains highest overall; reproduced runs report last-epoch checkpoints without test-based selection. RLCD IN100-LT DINO ViT-B/16 is omitted due to a non-differential-LR configuration bug; on C100-LT RLCD DINO ViT-B/16, AvgLink-5C leads MNG on $D_U$ ($53.2$ vs.\\ $49.8$) and inductive Test ($56.1$ vs.\\ $52.4$).}",
        "    \\label{tab:sota_ltgcd}",
        "\\end{table}",
    ]
    (TAB_DIR / "sota_ltgcd.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # =========================================================================
    # TABLE 5: Leave-One-Out Ablation + Room-Ratio Estimator Ablation (3 plain hosts)
    # =========================================================================
    abl = defaultdict(list)
    with open(ABL_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["features of"] in ("BaCon", "SimGCD", "SelEx"):
                abl[(r["split"], r["set"], r["features of"], r["way"])].append(float(r["All"]))

    def avg_abl(sp, dss, way, from_pb=False):
        cell_diffs = []
        for ds in dss:
            for h in ("BaCon", "SimGCD", "SelEx"):
                if from_pb:
                    if (sp, ds, h, way) in pb and (sp, ds, h, "MNG") in sc:
                        v_full = float(np.mean([float(x["All"]) for x in sc[(sp, ds, h, "MNG")]]))
                        v_w = float(np.mean([float(x["All"]) for x in pb[(sp, ds, h, way)]]))
                        cell_diffs.append(v_w - v_full)
                else:
                    if (sp, ds, h, "+tail") in abl and (sp, ds, h, way) in abl:
                        v_full = float(np.mean(abl[(sp, ds, h, "+tail")]))
                        v_w = float(np.mean(abl[(sp, ds, h, way)]))
                        cell_diffs.append(v_w - v_full)
        return float(np.mean(cell_diffs)) if cell_diffs else None

    def avg_full(sp, dss):
        vs = [float(np.mean(abl[(sp, ds, h, "+tail")])) for ds in dss for h in ("BaCon", "SimGCD", "SelEx") if (sp, ds, h, "+tail") in abl]
        return float(np.mean(vs))

    def avg_method(src, sp, dss, m):
        vs = [float(np.mean([float(x["All"]) for x in src[(sp, ds, h, m)]])) for ds in dss for h in ("BaCon", "SimGCD", "SelEx") if (sp, ds, h, m) in src]
        return float(np.mean(vs))

    h_du, fg_du = ("in100", "c100ir100", "herb"), ("air", "cars", "cub")
    h_te, fg_te = ("in100", "c100ir100"), ("air", "cars", "cub")

    abl_rows = [
        ("$-$ Multi-Prototype ($C$ vs.\\ $5C$)", "-multi", False),
        ("$-$ Volume Ratio (raw links)", "-ratio", False),
        ("$-$ Internal Vol ($W_{aa}$ omitted)", "MNG-no-intvol", True),
        ("$-$ Anchors \\& Room (K/N off)", "+multi", False),
        ("$-$ Anchor Room only (MNG$^-$)", "+known", False),
        ("$-$ Jaccard Sharing (unit links)", "-shared", False),
    ]

    # Room-ratio estimator comparison on D_U and Inductive Test
    r_2p_h_du, r_2p_fg_du = avg_method(pb, "D_U", h_du, "MNG-2p"), avg_method(pb, "D_U", fg_du, "MNG-2p")
    r_50_h_du, r_50_fg_du = avg_method(sc, "D_U", h_du, "MNG"), avg_method(sc, "D_U", fg_du, "MNG")
    r_eq_h_du, r_eq_fg_du = avg_method(pb, "D_U", h_du, "MNG-est"), avg_method(pb, "D_U", fg_du, "MNG-est")

    r_2p_h_ind, r_2p_fg_ind = avg_method(pb, "Test", h_te, "MNG-2p-ind"), avg_method(pb, "Test", fg_te, "MNG-2p-ind")
    r_50_h_ind, r_50_fg_ind = avg_method(sc, "Test", h_te, "MNG-ind"), avg_method(sc, "Test", fg_te, "MNG-ind")
    r_eq_h_ind, r_eq_fg_ind = avg_method(pb, "Test", h_te, "MNG-est-ind"), avg_method(pb, "Test", fg_te, "MNG-est-ind")

    lines = [
        "\\begin{table}[tb]",
        "    \\centering",
        "    \\scriptsize",
        "    \\renewcommand{\\arraystretch}{0.88}",
        "    \\setlength{\\tabcolsep}{3.0pt}",
        "    \\begin{tabular}{lrrrr}",
        "        \\toprule",
        "        & \\multicolumn{2}{c}{$D_U$ ($\\Delta$ pp)} & \\multicolumn{2}{c}{Test ($\\Delta$ pp)} \\\\",
        "        \\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "        Ablated Component / Variant & High-IR & FG & High-IR & FG \\\\",
        "        \\midrule",
        f"        \\textbf{{Single-pass MNG (50/50 ref.)}} & \\textbf{{{avg_full('D_U', h_du):.1f}}} & \\textbf{{{avg_full('D_U', fg_du):.1f}}} & \\textbf{{{avg_full('Test', h_te):.1f}}} & \\textbf{{{avg_full('Test', fg_te):.1f}}} \\\\",
    ]
    for lbl, wkey, is_pb in abl_rows:
        d1 = avg_abl("D_U", h_du, wkey, is_pb)
        d2 = avg_abl("D_U", fg_du, wkey, is_pb)
        d3 = avg_abl("Test", h_te, wkey, is_pb)
        d4 = avg_abl("Test", fg_te, wkey, is_pb)
        lines.append(f"        {lbl} & {d1:+.1f} & {d2:+.1f} & {d3:+.1f} & {d4:+.1f} \\\\")
    lines += [
        "        \\midrule",
        "        \\multicolumn{5}{l}{\\textit{Room-ratio estimator ablation (Test columns = Inductive Test)}} \\\\",
        f"        \\textbf{{Two-Pass MNG ($\\hat{{r}}_{{\\mathrm{{2p}}}}$, default)}} & \\textbf{{{r_2p_h_du:.1f}}} & \\textbf{{{r_2p_fg_du:.1f}}} & \\textbf{{{r_2p_h_ind:.1f}}} & \\textbf{{{r_2p_fg_ind:.1f}}} \\\\",
        f"        Fixed 50/50 prior ($\\hat{{r}}{{=}}1.0$) & {r_50_h_du - r_2p_h_du:+.1f} & {r_50_fg_du - r_2p_fg_du:+.1f} & {r_50_h_ind - r_2p_h_ind:+.1f} & {r_50_fg_ind - r_2p_fg_ind:+.1f} \\\\",
        f"        Link-ratio ($\\hat{{r}}_{{\\mathrm{{link}}}}$, Eq.~\\ref{{eq:rlink}}) & {r_eq_h_du - r_2p_h_du:+.1f} & {r_eq_fg_du - r_2p_fg_du:+.1f} & {r_eq_h_ind - r_2p_h_ind:+.1f} & {r_eq_fg_ind - r_2p_fg_ind:+.1f} \\\\",
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\caption{Leave-one-out structural ablation (top, transductive Test) and room-ratio estimator ablation (bottom, inductive Test) averaged over 3 plain hosts (BaCon, SimGCD, SelEx). Omitting $W_{aa}$ drops $D_U$ by $-4.3$ pp; Two-Pass $\\hat{r}_{\\mathrm{2p}}$ matches the 50/50 prior within $0.2$ pp while outperforming link-ratio $\\hat{r}_{\\mathrm{link}}$ by $+4.3$ pp on High-IR $D_U$ and $+4.8$ pp on High-IR inductive Test.}",
        "    \\label{tab:ablation_main}",
        "\\end{table}",
    ]
    (TAB_DIR / "ablation_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # =========================================================================
    # TABLE 6: Runtime
    # =========================================================================
    with open(RT_CSV, encoding="utf-8-sig") as f:
        rrows = list(csv.DictReader(f))
    lines = [
        "\\begin{table}[tb]",
        "    \\centering",
        "    \\scriptsize",
        "    \\renewcommand{\\arraystretch}{0.90}",
        "    \\setlength{\\tabcolsep}{3.0pt}",
        "    \\begin{tabular}{lrrrrrr}",
        "        \\toprule",
        "        Dataset & $N_{D_U}$ & $C$ & $k$-m & SSKM & CW & MNG (5C+gr) \\\\",
        "        \\midrule",
    ]
    for r in rrows:
        lines.append(
            f"        {r['dataset']} & {r['N_du']} & {r['C']} & {float(r['kmeans_s']):.2f}s & {float(r['sskm_s']):.2f}s & "
            f"{float(r['cap_ward_s']):.2f}s & {float(r['mng_total_s']):.2f}s ({float(r['mng_5c_kmeans_s']):.2f}+{float(r['mng_graph_merge_s']):.2f}) \\\\"
        )
    lines += [
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\caption{Wall-clock inference time (seconds, 1 clustering seed, RTX 4050 GPU + CPU merge) on $D_U$; pass-2 heap merge adds $<0.1$s reusing the same $5C$ micros and graph $W$.}",
        "    \\label{tab:runtime}",
        "\\end{table}",
    ]
    (TAB_DIR / "runtime.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # =========================================================================
    # SUPPLEMENTARY TABLE 1: Full D_U mean +/- std (ddof=1) + Two-Pass MNG
    # =========================================================================
    lines = [
        "\\begin{table*}[t]",
        "    \\centering",
        "    \\scriptsize",
        "    \\renewcommand{\\arraystretch}{0.88}",
        "    \\setlength{\\tabcolsep}{2.8pt}",
        "    \\begin{tabular}{llrrrrrrrr}",
        "        \\toprule",
        "        Dataset (IR) & Host & $k$-means & SSKM & CW-2C & CW-5C & Avg-5C & MNG$^-$ & MNG (50/50) & MNG (Two-Pass, Old/New) \\\\",
        "        \\midrule",
    ]
    for di, (ds_k, ds_n) in enumerate(DS_MAIN_6):
        hosts_here = [h for h in HOSTS_4 if ("D_U", ds_k, h, "MNG-2p") in pb]
        for hi, h in enumerate(hosts_here):
            ms_list = []
            for m_sc in ("RAW+KM", "SSKM", "RAW+CW"):
                m, sd, _ = get_ms(sc, "D_U", ds_k, h, m_sc, "All")
                ms_list.append((m, sd))
            for m_pb in ("CW-5C", "AvgLink-5C"):
                m, sd, _ = get_ms(pb, "D_U", ds_k, h, m_pb, "All")
                ms_list.append((m, sd))
            for m_sc in ("MNG-", "MNG"):
                m, sd, _ = get_ms(sc, "D_U", ds_k, h, m_sc, "All")
                ms_list.append((m, sd))
            m_2p, sd_2p, _ = get_ms(pb, "D_U", ds_k, h, "MNG-2p", "All")
            ms_list.append((m_2p, sd_2p))
            old_m = get_ms(pb, "D_U", ds_k, h, "MNG-2p", "Old")[0]
            new_m = get_ms(pb, "D_U", ds_k, h, "MNG-2p", "New")[0]
            cells = fmt_ranks([x[0] for x in ms_list], [x[1] for x in ms_list], 1)
            on_s = f"{old_m:.1f}/{new_m:.1f}" if (old_m is not None and new_m is not None) else "--"
            pref = f"\\multirow{{{len(hosts_here)}}}{{*}}{{{ds_n}}}" if hi == 0 else ""
            lines.append(f"        {pref} & {HOST_SHORT[h]} & " + " & ".join(cells[:-1]) + f" & {cells[-1]} ({on_s}) \\\\")
        if di < len(DS_MAIN_6) - 1:
            lines.append("        \\midrule")
    lines += [
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\caption{Full $D_U$ class-average All mean$\\pm$std ($\\mathrm{ddof}{=}1$, omitted on 1-seed Frozen DINOv2) across all main-table baselines, fixed 50/50 MNG, and unified Two-Pass MNG, complementing Table~1 of the main paper.}",
        "    \\label{tab:supp_main_full_stats}",
        "\\end{table*}",
    ]
    (TAB_DIR / "supp_main_full_stats.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # =========================================================================
    # NEW SUPPLEMENTARY TABLE 2: Image-Average (micro) All on D_U!
    # =========================================================================
    lines = [
        "\\begin{table*}[t]",
        "    \\centering",
        "    \\scriptsize",
        "    \\renewcommand{\\arraystretch}{0.88}",
        "    \\setlength{\\tabcolsep}{3.8pt}",
        "    \\begin{tabular}{llrrrrrrrr}",
        "        \\toprule",
        "        Dataset (IR) & Host & HEAD & $k$-means & SSKM & CW-2C & CW-5C & Avg-5C & MNG$^-$ & MNG (Two-Pass) \\\\",
        "        \\midrule",
    ]
    for di, (ds_k, ds_n) in enumerate(DS_MAIN_6):
        hosts_here = [h for h in HOSTS_4 if ("D_U", ds_k, h, "MNG-2p") in pb]
        for hi, h in enumerate(hosts_here):
            ms_list = []
            for m_sc in ("HEAD", "RAW+KM", "SSKM", "RAW+CW"):
                if (h in ("SelEx", "DINOv2 frozen")) and m_sc == "HEAD":
                    ms_list.append((None, None))
                else:
                    m, sd, _ = get_ms(sc, "D_U", ds_k, h, m_sc, "micro All")
                    ms_list.append((m, sd))
            for m_pb in ("CW-5C", "AvgLink-5C"):
                m, sd, _ = get_ms(pb, "D_U", ds_k, h, m_pb, "micro All")
                ms_list.append((m, sd))
            m_m, sd_m, _ = get_ms(sc, "D_U", ds_k, h, "MNG-", "micro All")
            ms_list.append((m_m, sd_m))
            m_2p, sd_2p, _ = get_ms(pb, "D_U", ds_k, h, "MNG-2p", "micro All")
            ms_list.append((m_2p, sd_2p))
            cells = fmt_ranks([x[0] for x in ms_list], [x[1] for x in ms_list], 1)
            pref = f"\\multirow{{{len(hosts_here)}}}{{*}}{{{ds_n}}}" if hi == 0 else ""
            lines.append(f"        {pref} & {HOST_SHORT[h]} & " + " & ".join(cells) + " \\\\")
        if di < len(DS_MAIN_6) - 1:
            lines.append("        \\midrule")
    lines += [
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\caption{Image-average (micro) All accuracy (\\%) on unlabelled $D_U$ across all six benchmarks (mean$\\pm$std, $\\mathrm{ddof}{=}1$). Two-Pass MNG beats CW-5C on 19/23 trained rows ($+3.9$ pp mean; trailed on Aircraft SelEx and CUB SimGCD/SelEx/RLCD) and AvgLink-5C on 16/23 rows ($+2.8$ pp mean).}",
        "    \\label{tab:supp_micro_du}",
        "\\end{table*}",
    ]
    (TAB_DIR / "supp_micro_du.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # =========================================================================
    # SUPPLEMENTARY TABLE 3 & 4: Extra Benchmarks & Transductive Test
    # =========================================================================
    lines = [
        "\\begin{table*}[t]",
        "    \\centering",
        "    \\scriptsize",
        "    \\renewcommand{\\arraystretch}{0.92}",
        "    \\setlength{\\tabcolsep}{4.5pt}",
        "    \\begin{tabular}{llrrrrrrr}",
        "        \\toprule",
        "        Dataset (IR) & Host & HEAD & $k$-means & SSKM & CW-2C & CW-5C & MNG$^-$ & MNG (trans.) \\\\",
        "        \\midrule",
    ]
    for di, (ds_k, ds_n) in enumerate(dss_t):
        hosts_here = [h for h in HOSTS_4 if ("Test", ds_k, h, "MNG") in sc]
        for hi, h in enumerate(hosts_here):
            ms_list = []
            for m_sc in ("HEAD", "RAW+KM", "SSKM", "RAW+CW"):
                if (h in ("SelEx", "DINOv2 frozen")) and m_sc == "HEAD":
                    ms_list.append((None, None))
                else:
                    m, sd, _ = get_ms(sc, "Test", ds_k, h, m_sc, "All")
                    ms_list.append((m, sd))
            m5, sd5, _ = get_ms(pb, "Test", ds_k, h, "CW-5C", "All")
            ms_list.append((m5, sd5))
            for m_sc in ("MNG-", "MNG"):
                m, sd, _ = get_ms(sc, "Test", ds_k, h, m_sc, "All")
                ms_list.append((m, sd))
            cells = fmt_ranks([x[0] for x in ms_list], [x[1] for x in ms_list], 1)
            pref = f"\\multirow{{{len(hosts_here)}}}{{*}}{{{ds_n}}}" if hi == 0 else ""
            lines.append(f"        {pref} & {HOST_SHORT[h]} & " + " & ".join(cells) + " \\\\")
        if di < len(dss_t) - 1:
            lines.append("        \\midrule")
    lines += [
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\caption{Transductive Test clustering (clustering Test directly with $e_a{=}N/C$, mean$\\pm$std with $\\mathrm{ddof}{=}1$; Frozen DINOv2 has 1 run).}",
        "    \\label{tab:supp_trans_test}",
        "\\end{table*}",
    ]
    (TAB_DIR / "supp_trans_test.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        "\\begin{table*}[t]",
        "    \\centering",
        "    \\scriptsize",
        "    \\begin{tabular}{lllrrrrrr}",
        "        \\toprule",
        "        Split & Dataset (IR) & Host (seeds) & HEAD & $k$-means & SSKM & Cap-Ward & MNG$^-$ & MNG \\\\",
        "        \\midrule",
    ]
    extra_rows = [
        ("D_U", "in100", "IN100-LT (213)", "BaCon slow"),
        ("D_U", "c100ir100", "C100-LT (100)", "BaCon slow"),
        ("D_U", "c100", "C100-LT (50)", "BaCon"),
        ("D_U", "c100", "C100-LT (50)", "SelEx"),
        ("Test", "in100", "IN100-LT (213)", "BaCon slow"),
        ("Test", "c100ir100", "C100-LT (100)", "BaCon slow"),
        ("Test", "c100", "C100-LT (50)", "BaCon"),
        ("Test", "c100", "C100-LT (50)", "SelEx"),
    ]
    for sp, ds_k, ds_n, arm in extra_rows:
        ms_list = []
        n_s = 0
        for m_sc in ("HEAD", "RAW+KM", "SSKM", "RAW+CW", "MNG-", "MNG"):
            if arm == "SelEx" and m_sc == "HEAD":
                ms_list.append((None, None))
            else:
                m, sd, n = get_ms(sc, sp, ds_k, arm, m_sc, "All")
                ms_list.append((m, sd))
                n_s = max(n_s, n)
        sp_disp = "$D_U$" if sp == "D_U" else "Test"
        lines.append(f"        {sp_disp} & {ds_n} & {arm} ({n_s}s) & " + " & ".join(fmt_ranks([x[0] for x in ms_list], [x[1] for x in ms_list], 1)) + " \\\\")
    lines += [
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\caption{Additional benchmarks: slow-backbone BaCon (3 seeds) and CIFAR-100-LT IR 50 (BaCon 3 seeds, SelEx 1 seed; sample std $\\mathrm{ddof}{=}1$, omitted for 1-seed runs).}",
        "    \\label{tab:supp_extra}",
        "\\end{table*}",
    ]
    (TAB_DIR / "supp_extra_benchmarks.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Shapley summary table in Supplementary
    sdata = {}
    with open(SHAP_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["host"] in ("BaCon", "SimGCD", "SelEx"):
                sdata[(r["split"], r["host"], r["set"])] = r
    lines = [
        "\\begin{table}[t]",
        "    \\centering",
        "    \\scriptsize",
        "    \\begin{tabular}{llrrrr}",
        "        \\toprule",
        "        Split & Host & $\\phi_M$ (Multi) & $\\phi_T$ (Vol-Ratio) & $\\phi_K$ (K/N) & Net $\\Delta$ \\\\",
        "        \\midrule",
    ]
    for sp, dss in (("D_U", ("in100", "c100ir100", "herb", "air", "cars", "cub")), ("Test", ("in100", "c100ir100", "air", "cars", "cub"))):
        for hi, h in enumerate(("BaCon", "SimGCD", "SelEx")):
            rs = [sdata[(sp, h, d)] for d in dss if (sp, h, d) in sdata]
            pm = float(np.mean([float(x["phi_M_mean"]) for x in rs]))
            pt = float(np.mean([float(x["phi_T_mean"]) for x in rs]))
            pk = float(np.mean([float(x["phi_K_mean"]) for x in rs]))
            dl = float(np.mean([float(x["delta_mean"]) for x in rs]))
            sp_disp = "$D_U$" if sp == "D_U" else "Test"
            sp_lbl = f"\\multirow{{3}}{{*}}{{{sp_disp}}}" if hi == 0 else ""
            lines.append(f"        {sp_lbl} & {h} & {pm:+.2f} & {pt:+.2f} & {pk:+.2f} & \\textbf{{{dl:+.2f}}} \\\\")
        if sp == "D_U":
            lines.append("        \\midrule")
    lines += [
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\caption{Exact Shapley attribution over $2^3=8$ binary coalitions (pp, averaged over 6 shared datasets on $D_U$ and 5 on Test). Because $\\{T\\}$ alone equals $\\emptyset$ and $\\{M\\}$ without $T$ degrades sharply, $\\phi_M$ is negative on average while $\\phi_T$ and $\\phi_K$ absorb the joint gain.}",
        "    \\label{tab:supp_shapley}",
        "\\end{table}",
    ]
    (TAB_DIR / "supp_shapley_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[DONE] Built all revised v3 IJCAI-27 tables in", TAB_DIR)


def main():
    plot_stress_test_v3()
    plot_error_mechanism_v3()
    build_all_tables()


if __name__ == "__main__":
    main()
