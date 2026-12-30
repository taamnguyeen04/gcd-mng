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
            "    \\small",
            "    \\setlength{\\tabcolsep}{5pt}",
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

    # 2. herb200.tex (1-column compact)
    lines = [
        "\\begin{table}[t]",
        "    \\centering",
        "    \\resizebox{\\columnwidth}{!}{%",
        "    \\begin{tabular}{lrrrrrr}",
        "        \\toprule",
        "        Host (200ep) & HEAD & $k$-means & SSKM & Cap-Ward & MNG$^-$ & MNG \\\\",
        "        \\midrule",
    ]
    for arm, lbl in (("BaCon, 200 epochs", "BaCon"), ("SimGCD, 200 epochs", "SimGCD")):
        means, stds = [], []
        for sc in ("HEAD", "RAW+KM", "SSKM", "RAW+CW", "MNG-", "MNG"):
            m, sd = ms("D_U", "herb", arm, sc, "micro All")
            means.append(m); stds.append(sd)
        lines.append(f"        {lbl} & " + " & ".join(fmt_ranks(means, stds, 1)) + " \\\\")
    lines += [
        "        \\bottomrule",
        "    \\end{tabular}}",
        "    \\caption{Herbarium 19 (200 epochs, 3 seeds, DINOv2 ViT-B/14, image-average All \\%). Published baselines (\\texttt{arXiv:2506.02334}): SimGCD 58.7, CiPR 59.2, RLCD 60.2.}",
        "    \\label{tab:herb200}",
        "\\end{table}",
    ]
    (out_dir / "herb200.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 3. inductive.tex (2-column compact)
    lines = [
        "\\begin{table*}[t]",
        "    \\centering",
        "    \\small",
        "    \\setlength{\\tabcolsep}{6pt}",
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
