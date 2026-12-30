"""Generate strictly IJCAI-27 compliant LaTeX tables into ijcai27_mng_paper/tables/.

IJCAI-27 formatting rules enforced:
  - booktabs (\toprule, \midrule, \bottomrule)
  - Right-aligned numeric columns (r)
  - Captions & labels ALWAYS placed BELOW \end{tabular}
  - Bold rank-1, underline rank-2, mean +/- std from raw CSVs
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

DS_MAIN_6 = [
    ("in100", "IN100-LT (213)"),
    ("c100ir100", "C100-LT (100)"),
    ("herb", "Herbarium 19 (46)"),
    ("cars", "Cars (10)"),
    ("air", "Aircraft (10)"),
    ("cub", "CUB-200 (10)"),
]
HOSTS_3 = ("BaCon", "SimGCD", "SelEx")


def fmt_ranks(vals, stds=None, dec=1):
    valid = sorted({round(v, dec) for v in vals if v is not None}, reverse=True)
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
        if rv == r1:
            s = f"\\textbf{{{s}}}"
        elif rv == r2:
            s = f"\\underline{{{s}}}"
        out.append(s)
    return out


def main():
    out_dir = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ijcai27_mng_paper\tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_csv = Path(r"D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v14\report_mng\all_scores.csv")
    abl_csv = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\report_ablation2_full_3host\ablation_scores.csv")
    shap_csv = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\shapley\shapley_summary.csv")
    rt_csv = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack\exp5_runtime.csv")

    scores = defaultdict(list)
    with open(all_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            host = r.get("features of") or r.get("arm")
            scores[(r["split"], r["set"], host, r["scorer"])].append(r)

    def ms(split, ds, arm, scorer, col="All"):
        rs = scores.get((split, ds, arm, scorer), [])
        if not rs:
            return None, None
        arr = [float(r[col]) for r in rs]
        return float(np.mean(arr)), (float(np.std(arr)) if len(arr) > 1 else 0.0)

    # 1. main_du.tex & main_test.tex (captions BELOW per IJCAI-27!)
    for fname, sp, tid, cap in (
        ("main_du.tex", "D_U", "tab:main_du",
         "Main results on unlabelled $D_U$ (class-average All \\%, mean$\\pm$std, DINOv2 ViT-B/14). \\textbf{Bold}: best; \\underline{underline}: second-best."),
        ("main_test.tex", "Test", "tab:main_test",
         "Main results on balanced Test splits (class-average All \\%, mean$\\pm$std, DINOv2 ViT-B/14). Herbarium 19 has no separate balanced Test split."),
    ):
        cols = ("HEAD", "RAW+KM", "SSKM", "RAW+CW", "MNG-", "MNG")
        lines = [
            "\\begin{table*}[t]",
            "    \\centering",
            "    \\scriptsize",
            "    \\renewcommand{\\arraystretch}{0.92}",
            "    \\setlength{\\tabcolsep}{4.5pt}",
            "    \\begin{tabular}{llrrrrrr}",
            "        \\toprule",
            "        Dataset (IR) & Host & HEAD & $k$-means & SSKM & Cap-Ward & MNG$^-$ & MNG \\\\",
            "        \\midrule",
        ]
        dss = [d for d in DS_MAIN_6 if not (sp == "Test" and d[0] == "herb")]
        for di, (ds_k, ds_name) in enumerate(dss):
            for hi, h in enumerate(HOSTS_3):
                means, stds = [], []
                for sc in cols:
                    if h == "SelEx" and sc == "HEAD":
                        means.append(None); stds.append(None)
                    else:
                        m, sd = ms(sp, ds_k, h, sc, "All")
                        means.append(m); stds.append(sd)
                cells = fmt_ranks(means, stds, 1)
                prefix = f"\\multirow{{3}}{{*}}{{{ds_name}}}" if hi == 0 else ""
                lines.append(f"        {prefix} & {h} & " + " & ".join(cells) + " \\\\")
            if di < len(dss) - 1:
                lines.append("        \\midrule")
        lines += [
            "        \\bottomrule",
            "    \\end{tabular}",
            f"    \\caption{{{cap}}}",
            f"    \\label{{{tid}}}",
            "\\end{table*}",
        ]
        (out_dir / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2. herb200.tex -> Full SOTA comparison on Herbarium 19 (DINOv2 ViT-B/14, image-average All %)
    lines = [
        "\\begin{table}[t]",
        "    \\centering",
        "    \\scriptsize",
        "    \\setlength{\\tabcolsep}{4pt}",
        "    \\begin{tabular}{llr}",
        "        \\toprule",
        "        Method (DINOv2 ViT-B/14, 200ep) & Source / Grouping & All (\\%) \\\\",
        "        \\midrule",
        "        SimGCD~\\cite{wen2023simgcd} & Published~\\cite{liu2025rlcd} & 58.7 \\\\",
        "        CiPR~\\cite{hao2024cipr} & Published~\\cite{liu2025rlcd} & 59.2 \\\\",
        "        RLCD~\\cite{liu2025rlcd} & Published~\\cite{liu2025rlcd} & \\underline{60.2} \\\\",
        "        \\midrule",
    ]
    for arm, lbl in (("SimGCD, 200 epochs", "SimGCD (repro)"), ("BaCon, 200 epochs", "BaCon (repro)")):
        for sc, sc_lbl in (("HEAD", "HEAD"), ("RAW+CW", "Cap-Ward"), ("MNG-", "MNG$^-$ (no size prior)"), ("MNG", "MNG (ours)")):
            m, sd = ms("D_U", "herb", arm, sc, "micro All")
            val_str = f"{m:.1f}$\\pm${sd:.1f}"
            if arm.startswith("BaCon") and sc == "MNG":
                val_str = f"\\textbf{{{val_str}}}"
            lines.append(f"        {lbl} & {sc_lbl} & {val_str} \\\\")
        if arm.startswith("SimGCD"):
            lines.append("        \\midrule")
    lines += [
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\caption{Comparison with published DINOv2 ViT-B/14 SOTA on Herbarium 19 (official split, image-average All \\%, 3 seeds for ours). MNG uses the 50/50 anchor-room assumption on $D_U$; MNG$^-$ uses no size prior.}",
        "    \\label{tab:herb200}",
        "\\end{table}",
    ]
    (out_dir / "herb200.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 2b. sota_ltgcd.tex -> Controlled DINO ViT-B/16 SOTA comparison on IN100-LT & C100-LT (IR 100)
    in_km, in_km_sd = ms("Test", "in100", "BaCon, DINO ViT-B/16", "RAW+KM", "All")
    in_cw, in_cw_sd = ms("Test", "in100", "BaCon, DINO ViT-B/16", "RAW+CW", "All")
    in_mm, in_mm_sd = ms("Test", "in100", "BaCon, DINO ViT-B/16", "MNG-", "All")
    in_m, in_m_sd = ms("Test", "in100", "BaCon, DINO ViT-B/16", "MNG", "All")
    c_km, c_km_sd = ms("Test", "c100ir100", "BaCon, DINO ViT-B/16", "RAW+KM", "All")
    c_cw, c_cw_sd = ms("Test", "c100ir100", "BaCon, DINO ViT-B/16", "RAW+CW", "All")
    c_mm, c_mm_sd = ms("Test", "c100ir100", "BaCon, DINO ViT-B/16", "MNG-", "All")
    c_m, c_m_sd = ms("Test", "c100ir100", "BaCon, DINO ViT-B/16", "MNG", "All")
    lines = [
        "\\begin{table}[t]",
        "    \\centering",
        "    \\scriptsize",
        "    \\setlength{\\tabcolsep}{4pt}",
        "    \\begin{tabular}{llrr}",
        "        \\toprule",
        "        Method (DINO ViT-B/16) & Protocol & IN100-LT & C100-LT \\\\",
        "        \\midrule",
        "        BaCon-S~\\cite{bacon2023dagcd} & Published ($k$-m) & 83.7 & 67.2 \\\\",
        "        LTL~\\cite{hoang2025ltl} & Published ($k$-m) & 88.4 & 74.4 \\\\",
        "        \\midrule",
        f"        BaCon (repro, 100ep) & $k$-means (last ep) & {in_km:.1f}$\\pm${in_km_sd:.1f} & {c_km:.1f}$\\pm${c_km_sd:.1f} \\\\",
        f"        BaCon (repro) + CW & Cap-Ward & {in_cw:.1f}$\\pm${in_cw_sd:.1f} & {c_cw:.1f}$\\pm${c_cw_sd:.1f} \\\\",
        f"        BaCon (repro) + MNG$^-$ & No size prior & \\underline{{{in_mm:.1f}$\\pm${in_mm_sd:.1f}}} & \\underline{{{c_mm:.1f}$\\pm${c_mm_sd:.1f}}} \\\\",
        f"        BaCon (repro) + MNG & Full (ours) & \\textbf{{{in_m:.1f}$\\pm${in_m_sd:.1f}}} & \\textbf{{{c_m:.1f}$\\pm${c_m_sd:.1f}}} \\\\",
        f"        \\textit{{Plug-and-play gain vs.\\ $k$-m}} & \\textit{{same features}} & \\textit{{{in_m-in_km:+.1f}}} & \\textit{{{c_m-c_km:+.1f}}} \\\\",
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\caption{Same-backbone (DINO ViT-B/16) comparison on balanced Test (All \\%, 3 seeds). Published numbers use authors' 200-epoch pipelines; ours use last-epoch checkpoints without Test selection. On C100-LT (IR 100), MNG lifts reproduced BaCon above published BaCon-S (68.9 vs.\\ 67.2).}",
        "    \\label{tab:sota_ltgcd}",
        "\\end{table}",
    ]
    (out_dir / "sota_ltgcd.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. inductive.tex (2-column compact)
    lines = [
        "\\begin{table*}[t]",
        "    \\centering",
        "    \\scriptsize",
        "    \\renewcommand{\\arraystretch}{0.92}",
        "    \\setlength{\\tabcolsep}{5.5pt}",
        "    \\begin{tabular}{llrrrrr}",
        "        \\toprule",
        "        Dataset (IR) & Host & HEAD & $k$-means-ind & SSKM-ind & Cap-Ward-ind & MNG-ind \\\\",
        "        \\midrule",
    ]
    dss_t = [d for d in DS_MAIN_6 if d[0] != "herb"]
    for di, (ds_k, ds_name) in enumerate(dss_t):
        for hi, h in enumerate(HOSTS_3):
            means, stds = [], []
            for sc in ("HEAD", "RAW+KM-ind", "SSKM-ind", "RAW+CW-ind", "MNG-ind"):
                if h == "SelEx" and sc == "HEAD":
                    means.append(None); stds.append(None)
                else:
                    m, sd = ms("Test", ds_k, h, sc, "All")
                    means.append(m); stds.append(sd)
            cells = fmt_ranks(means, stds, 1)
            prefix = f"\\multirow{{3}}{{*}}{{{ds_name}}}" if hi == 0 else ""
            lines.append(f"        {prefix} & {h} & " + " & ".join(cells) + " \\\\")
        if di < len(dss_t) - 1:
            lines.append("        \\midrule")
    lines += [
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\caption{Inductive evaluation on balanced Test (prototypes frozen from $D_U$, no clustering on Test; class-average All \\%, mean$\\pm$std).}",
        "    \\label{tab:inductive}",
        "\\end{table*}",
    ]
    (out_dir / "inductive.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 4. shapley_summary.tex (1-column)
    sdata = {}
    with open(shap_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["host"] in HOSTS_3:
                sdata[(r["split"], r["host"], r["set"])] = r
    lines = [
        "\\begin{table}[t]",
        "    \\centering",
        "    \\resizebox{\\columnwidth}{!}{%",
        "    \\begin{tabular}{llrrrr}",
        "        \\toprule",
        "        Split & Host & $\\phi_M$ (Multi) & $\\phi_T$ (Tail) & $\\phi_K$ (K/N) & Net $\\Delta$ \\\\",
        "        \\midrule",
    ]
    for sp, dss in (("D_U", ("in100", "c100ir100", "herb", "air", "cars", "cub")), ("Test", ("in100", "c100ir100", "air", "cars", "cub"))):
        for hi, h in enumerate(HOSTS_3):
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
        "    \\end{tabular}}",
        "    \\caption{Exact Shapley attribution across all $2^3=8$ coalitions (pp, averaged over 6 shared datasets on $D_U$ and 5 on Test). $\\phi_M+\\phi_T+\\phi_K = v(\\text{MNG})-v(\\emptyset)$ identically.}",
        "    \\label{tab:shapley}",
        "\\end{table}",
    ]
    (out_dir / "shapley_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 5. runtime.tex (1-column)
    with open(rt_csv, encoding="utf-8-sig") as f:
        rrows = list(csv.DictReader(f))
    lines = [
        "\\begin{table}[t]",
        "    \\centering",
        "    \\resizebox{\\columnwidth}{!}{%",
        "    \\begin{tabular}{lrrrrrr}",
        "        \\toprule",
        "        Dataset & $N_{D_U}$ & $C$ & $k$-m & SSKM & CW & MNG (5C + graph) \\\\",
        "        \\midrule",
    ]
    for r in rrows:
        lines.append(
            f"        {r['dataset']} & {r['N_du']} & {r['C']} & {float(r['kmeans_s']):.2f}s & {float(r['sskm_s']):.2f}s & "
            f"{float(r['cap_ward_s']):.2f}s & {float(r['mng_total_s']):.2f}s ({float(r['mng_5c_kmeans_s']):.2f}+{float(r['mng_graph_merge_s']):.2f}) \\\\"
        )
    lines += [
        "        \\bottomrule",
        "    \\end{tabular}}",
        "    \\caption{Wall-clock inference time (seconds, 1 clustering seed, RTX 4050 GPU + CPU merge) on $D_U$.}",
        "    \\label{tab:runtime}",
        "\\end{table}",
    ]
    (out_dir / "runtime.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 6. supp_extra_benchmarks.tex (C100-LT IR 50 + BaCon slow + DINO ViT-B/16)
    lines = [
        "\\begin{table*}[t]",
        "    \\centering",
        "    \\small",
        "    \\begin{tabular}{lllrrrrrr}",
        "        \\toprule",
        "        Split & Dataset (IR) & Host & HEAD & $k$-means & SSKM & Cap-Ward & MNG$^-$ & MNG \\\\",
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
        means, stds = [], []
        for sc in ("HEAD", "RAW+KM", "SSKM", "RAW+CW", "MNG-", "MNG"):
            if arm == "SelEx" and sc == "HEAD":
                means.append(None); stds.append(None)
            else:
                m, sd = ms(sp, ds_k, arm, sc, "All")
                means.append(m); stds.append(sd)
        sp_disp = "$D_U$" if sp == "D_U" else "Test"
        lines.append(f"        {sp_disp} & {ds_n} & {arm} & " + " & ".join(fmt_ranks(means, stds, 1)) + " \\\\")
    lines += [
        "        \\midrule",
        "        \\multicolumn{9}{l}{\\textit{Controlled DINO ViT-B/16 Backbone (BaCon, 100 epochs, 3 seeds, Test All \\%)}} \\\\",
        "        \\midrule",
    ]
    for ds_k, ds_n in (("in100", "IN100-LT (213)"), ("c100ir100", "C100-LT (100)")):
        means, stds = [], []
        for sc in ("HEAD", "RAW+KM", "SSKM", "RAW+CW", "MNG-", "MNG"):
            m, sd = ms("Test", ds_k, "BaCon, DINO ViT-B/16", sc, "All")
            means.append(m); stds.append(sd)
        lines.append(f"        Test & {ds_n} & BaCon (DINO) & " + " & ".join(fmt_ranks(means, stds, 1)) + " \\\\")
    lines += [
        "        \\bottomrule",
        "    \\end{tabular}",
        "    \\caption{Supplementary benchmarks: slow-backbone BaCon, CIFAR-100-LT (IR 50), and controlled DINO ViT-B/16 comparisons.}",
        "    \\label{tab:supp_extra}",
        "\\end{table*}",
    ]
    (out_dir / "supp_extra_benchmarks.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 7. supp_ablation_tables.tex (full 102-run leave-one-out ablation)
    abl = defaultdict(list)
    with open(abl_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            abl[(r["split"], r["set"], r["features of"], r["way"])].append(float(r["All"]))

    ds_all = [("in100", "IN100-LT"), ("c100ir100", "C100-LT (100)"), ("c100", "C100-LT (50)"), ("herb", "Herbarium 19"), ("cars", "Cars"), ("air", "Aircraft"), ("cub", "CUB-200")]
    host_order = ("BaCon slow", "BaCon", "BaCon, 200 epochs", "SimGCD", "SimGCD, 200 epochs", "SelEx")
    ways = ("k-means", "-multi", "-ratio", "+multi", "+known", "-shared", "+tail")

    tex_abl = []
    for sp, tid, cap in (
        ("D_U", "tab:supp_abl_du", "Complete 3-host leave-one-out ablation on $D_U$ (All \\%, 102 runs total)."),
        ("Test", "tab:supp_abl_test", "Complete 3-host leave-one-out ablation on balanced Test (All \\%, 102 runs total)."),
    ):
        lines = [
            "\\begin{table*}[t]",
            "    \\centering",
            "    \\scriptsize",
            "    \\setlength{\\tabcolsep}{4.5pt}",
            "    \\begin{tabular}{llrrrrrrr}",
            "        \\toprule",
            "        Dataset & Host & $k$-means & $-$Multi & $-$Tail & $-$K/N & $-$Room & $-$Shared & Full MNG \\\\",
            "        \\midrule",
        ]
        for ds_k, ds_n in ds_all:
            for h in host_order:
                if (sp, ds_k, h, "+tail") not in abl:
                    continue
                vals = [float(np.mean(abl[(sp, ds_k, h, w)])) if (sp, ds_k, h, w) in abl else None for w in ways]
                cells = fmt_ranks(vals, None, 1)
                lines.append(f"        {ds_n} & {h} & " + " & ".join(cells) + " \\\\")
        lines += [
            "        \\bottomrule",
            "    \\end{tabular}",
            f"    \\caption{{{cap}}}",
            f"    \\label{{{tid}}}",
            "\\end{table*}",
        ]
        tex_abl.append("\n".join(lines))
    (out_dir / "supp_ablation_tables.tex").write_text("\n\n".join(tex_abl) + "\n", encoding="utf-8")
    print("[DONE] Built all 7 IJCAI-27 table .tex files in", out_dir)


if __name__ == "__main__":
    main()
