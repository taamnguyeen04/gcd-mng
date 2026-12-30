"""Export camera-ready LaTeX tables (booktabs, mean ± std, bold rank-1, underline rank-2)
and Algorithm 1 (algorithm2e / algorithmic) directly from verified CSVs.

Zero manual number transcription! Reads:
  - D:\\gcd-hosts\\Ke_hoach_y_tuong_1_2\\v14\\report_mng\\all_scores.csv
  - D:\\gcd-hosts\\Tong_hop_3_huong\\Huong_2_ProtoTail_MNG\\ket_qua_khong_train\\report_ablation2_full_3host\\ablation_scores.csv
  - D:\\gcd-hosts\\Tong_hop_3_huong\\Huong_2_ProtoTail_MNG\\ket_qua_khong_train\\shapley\\shapley_summary.csv
  - D:\\gcd-hosts\\Tong_hop_3_huong\\Huong_2_ProtoTail_MNG\\ket_qua_khong_train\\paper_pack\\exp5_runtime.csv (if present)
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

DS_MAIN_6 = [
    ("in100", "ImageNet-100-LT (IR 213)"),
    ("c100ir100", "CIFAR-100-LT (IR 100)"),
    ("herb", "Herbarium 19 (IR 46)"),
    ("cars", "Stanford Cars (IR 10)"),
    ("air", "FGVC-Aircraft (IR 10)"),
    ("cub", "CUB-200 (IR 10)"),
]
HOSTS_3 = ("BaCon", "SimGCD", "SelEx")


def fmt_row_ranks(vals: list[float | None], stds: list[float | None] | None = None, decimals: int = 1) -> list[str]:
    """Bold highest, underline second-highest among non-None numeric entries."""
    valid = sorted({round(v, decimals) for v in vals if v is not None}, reverse=True)
    r1 = valid[0] if len(valid) >= 1 else None
    r2 = valid[1] if len(valid) >= 2 else None
    out = []
    for i, v in enumerate(vals):
        if v is None:
            out.append("--")
            continue
        rv = round(v, decimals)
        s = f"{v:.{decimals}f}"
        if stds is not None and stds[i] is not None:
            s = f"{v:.{decimals}f} $\\pm$ {stds[i]:.{decimals}f}"
        if rv == r1:
            s = f"\\textbf{{{s}}}"
        elif rv == r2:
            s = f"\\underline{{{s}}}"
        out.append(s)
    return out


def build_tables(all_csv: Path, abl_csv: Path, shap_csv: Path, rt_csv: Path, out_dir: Path):
    # Load all_scores.csv
    scores = defaultdict(list)
    with open(all_csv, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            host = r.get("features of") or r.get("arm")
            scores[(r["split"], r["set"], host, r["scorer"])].append(r)

    def ms(split, ds, arm, scorer, col="All"):
        rs = scores.get((split, ds, arm, scorer), [])
        if not rs:
            return None, None, 0
        arr = [float(r[col]) for r in rs]
        return float(np.mean(arr)), (float(np.std(arr)) if len(arr) > 1 else 0.0), len(arr)

    tex = [
        "% Auto-generated from verified CSVs by export_paper_latex.py",
        "% Required packages: \\usepackage{booktabs, multirow, graphicx, amsmath}",
        "",
    ]

    # Table 1a & 1b: Main 6 datasets x 3 plain hosts (D_U and Test) with mean ± std
    for sp, tid, cap in (
        ("D_U", "tab:main_du", "Main results on unlabelled training splits ($D_U$, class-average All \\%, mean $\\pm$ std over seeds, DINOv2 ViT-B/14). \\textbf{Bold}: best; \\underline{underline}: second-best."),
        ("Test", "tab:main_test", "Main results on balanced Test splits (class-average All \\%, mean $\\pm$ std over seeds, DINOv2 ViT-B/14). Herbarium 19 has no separate balanced Test split."),
    ):
        cols = ("HEAD", "RAW+KM", "SSKM", "RAW+CW", "MNG-", "MNG")
        tex += [
            "\\begin{table*}[t]",
            "\\centering",
            f"\\caption{{{cap}}}",
            f"\\label{{{tid}}}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{llcccccc}",
            "\\toprule",
            "Dataset & Host & HEAD & k-means & SSKM & Cap-Ward & MNG$^-$ & MNG \\\\",
            "\\midrule",
        ]
        dss = [d for d in DS_MAIN_6 if not (sp == "Test" and d[0] == "herb")]
        for di, (ds_k, ds_name) in enumerate(dss):
            for hi, h in enumerate(HOSTS_3):
                means, stds = [], []
                for sc in cols:
                    if h == "SelEx" and sc == "HEAD":
                        means.append(None); stds.append(None)
                    else:
                        m, sd, _ = ms(sp, ds_k, h, sc, "All")
                        means.append(m); stds.append(sd)
                cells = fmt_row_ranks(means, stds, decimals=1)
                prefix = f"\\multirow{{3}}{{*}}{{{ds_name}}}" if hi == 0 else ""
                tex.append(f"{prefix} & {h} & " + " & ".join(cells) + " \\\\")
            if di < len(dss) - 1:
                tex.append("\\midrule")
        tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""]

    # Table 2: Herbarium 19 200 epochs (micro All, 3 seeds)
    tex += [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Herbarium 19 (200 epochs, 3 seeds, DINOv2 ViT-B/14, image-average All \\%). Published baselines (\\texttt{arXiv:2506.02334}): SimGCD 58.7, CiPR 59.2, RLCD 60.2.}",
        "\\label{tab:herb200}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Host (200 ep) & HEAD & k-means & SSKM & Cap-Ward & MNG$^-$ & MNG \\\\",
        "\\midrule",
    ]
    for arm, label in (("BaCon, 200 epochs", "BaCon"), ("SimGCD, 200 epochs", "SimGCD")):
        means, stds = [], []
        for sc in ("HEAD", "RAW+KM", "SSKM", "RAW+CW", "MNG-", "MNG"):
            m, sd, _ = ms("D_U", "herb", arm, sc, "micro All")
            means.append(m); stds.append(sd)
        tex.append(f"{label} & " + " & ".join(fmt_row_ranks(means, stds, 1)) + " \\\\")
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]

    # Table 3: Inductive Test evaluation (centres from D_U only)
    tex += [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Inductive evaluation on balanced Test (prototypes fixed from $D_U$, no clustering on Test; class-average All \\%, mean $\\pm$ std).}",
        "\\label{tab:inductive}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Dataset & Host & HEAD & k-means-ind & SSKM-ind & Cap-Ward-ind & MNG-ind \\\\",
        "\\midrule",
    ]
    dss_t = [d for d in DS_MAIN_6 if d[0] != "herb"]
    for di, (ds_k, ds_name) in enumerate(dss_t):
        for hi, h in enumerate(HOSTS_3):
            means, stds = [], []
            for sc in ("HEAD", "RAW+KM-ind", "SSKM-ind", "RAW+CW-ind", "MNG-ind"):
                if h == "SelEx" and sc == "HEAD":
                    means.append(None); stds.append(None)
                else:
                    m, sd, _ = ms("Test", ds_k, h, sc, "All")
                    means.append(m); stds.append(sd)
            cells = fmt_row_ranks(means, stds, 1)
            prefix = f"\\multirow{{3}}{{*}}{{{ds_name}}}" if hi == 0 else ""
            tex.append(f"{prefix} & {h} & " + " & ".join(cells) + " \\\\")
        if di < len(dss_t) - 1:
            tex.append("\\midrule")
    tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""]

    # Table 4: Exact Shapley Attribution summary by Host
    if shap_csv.is_file():
        sdata = defaultdict(list)
        with open(shap_csv, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["host"] in HOSTS_3:
                    sdata[(r["split"], r["host"], r["set"])] = r
        tex += [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Exact Shapley attribution across all $2^3=8$ coalitions of MNG modules (pp, averaged equally over 6 shared datasets on $D_U$ and 5 on Test). $\\phi_M + \\phi_T + \\phi_K = v(\\text{MNG}) - v(\\emptyset)$ exactly.}",
            "\\label{tab:shapley}",
            "\\begin{tabular}{llrrrr}",
            "\\toprule",
            "Split & Host & $\\phi_M$ (Multi) & $\\phi_T$ (Tail) & $\\phi_K$ (K/N) & Net $\\Delta$ \\\\",
            "\\midrule",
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
                tex.append(f"{sp_lbl} & {h} & {pm:+.2f} & {pt:+.2f} & {pk:+.2f} & \\textbf{{{dl:+.2f}}} \\\\")
            if sp == "D_U":
                tex.append("\\midrule")
        tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]

    # Table 5: Runtime benchmark (if exp5_runtime.csv exists)
    if rt_csv.is_file():
        with open(rt_csv, encoding="utf-8-sig") as f:
            rrows = list(csv.DictReader(f))
        tex += [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Wall-clock inference time (seconds, 1 clustering seed, single RTX 4050 Laptop GPU + CPU graph merge) on $D_U$.}",
            "\\label{tab:runtime}",
            "\\resizebox{\\columnwidth}{!}{%",
            "\\begin{tabular}{lrrrrrr}",
            "\\toprule",
            "Dataset & $N_{D_U}$ & $C$ & k-means & SSKM & Cap-Ward & MNG (5C-km + graph) \\\\",
            "\\midrule",
        ]
        for r in rrows:
            tex.append(
                f"{r['dataset']} & {r['N_du']} & {r['C']} & {float(r['kmeans_s']):.2f}s & {float(r['sskm_s']):.2f}s & "
                f"{float(r['cap_ward_s']):.2f}s & {float(r['mng_total_s']):.2f}s ({float(r['mng_5c_kmeans_s']):.2f} + {float(r['mng_graph_merge_s']):.2f}) \\\\"
            )
        tex += ["\\bottomrule", "\\end{tabular}}", "\\end{table}", ""]

    (out_dir / "paper_tables.tex").write_text("\n".join(tex), encoding="utf-8")

    # Algorithm 1 (exact match to mng_group.py)
    alg = r"""% Auto-generated Algorithm 1 matching mng_group.py line-by-line
% Required packages: \usepackage{algorithm, algorithmic}
\begin{algorithm}[t]
\caption{Mutual-Neighbour Grouping (MNG) — Size-Free Post-Hoc GCD Clustering}
\label{alg:mng}
\begin{algorithmic}[1]
\REQUIRE Labelled features/labels $(X_L, Y_L)$ with $K$ Known classes; unlabelled features $X_U$ ($N$ images); total classes $C$; mode $\text{balanced} \in \{\text{False}, \text{True}\}$; $\text{size\_check} \in \{\text{True}, \text{False}\}$.
\ENSURE Predicted cluster assignments $\hat{y} \in \{0, \dots, C-1\}^N$ and unit-norm group centres $P$.
\STATE $\ell_2$-normalize $X_L, X_U$; set $k \leftarrow \max(4, \text{round}(2.5\sqrt{N/C}))$, $m_{\min} \leftarrow \max(3, \text{round}(k/4))$.
\STATE \textbf{Multi-Prototype:} Run $k$-means on $X_U$ with $\min(N, 5C)$ centres to obtain micro-prototypes; assign $K$ Known anchors from $(X_L, Y_L)$ as ids $0\dots K-1$ and micro-prototypes as ids $K\dots M-1$.
\STATE \textbf{Mutual-kNN Jaccard Graph:} On $X_A = [X_L; X_U]$, compute $k$-NN adjacency $A$; form mutual links $M_{\text{mut}} = A \odot A^\top$ weighted by Jaccard overlap of $(k+1)$-neighbourhoods; aggregate weights $W \in \mathbb{R}^{M \times M}$ between micro-prototypes/anchors and node volumes $\text{vol}(a) = \sum_b W_{ab}$.
\STATE \textbf{Anchor Room:} For each Known anchor $a < K$, set expected count $e_a = N/C$ if $\text{balanced}$ else $n_{L,a}$; set room $R_a = 1.5\,e_a + 5$ if $\text{size\_check}$ else $+\infty$.
\STATE \textbf{Tail-Aware Agglomerative Merge:} Initialize max-heap over linked pairs $(a,b)$ (excluding anchor--anchor pairs) keyed by size-free affinity:
\[
s(a, b) = \frac{W_{ab}}{\max(\min(\text{vol}(a), \text{vol}(b)), \epsilon)}.
\]
\WHILE{heap is non-empty}
  \STATE Pop highest-affinity active pair $(a, b)$ (with $a < K$ kept as anchor if one is an anchor).
  \IF{$a < K$ and $\text{size}(a) + \text{size}(b) - n_{L,a} > R_a$}
    \STATE \textbf{continue} \COMMENT{skip merge exceeding Known anchor room}
  \ENDIF
  \STATE Merge $b$ into $a$; update $\text{size}, \text{sum}, \text{vol}, W$; record merge step and count of free Novel groups with $\text{size} \ge m_{\min}$.
\ENDWHILE
\STATE If remaining free Novel groups $> C - K$, greedily merge closest active cosine centres (excluding anchor--anchor pairs).
\STATE \textbf{Tree Cut \& Assignment:} Replay merges up to the last step with $\ge C - K$ free groups of size $\ge m_{\min}$; form $\ell_2$-normalized centres $P$ of kept groups; assign $\hat{y}_i = \arg\max_g \langle x_i, P_g \rangle$.
\RETURN $\hat{y}, P$
\end{algorithmic}
\end{algorithm}
"""
    (out_dir / "algorithm1_mng.tex").write_text(alg, encoding="utf-8")
    print(f"[DONE] Wrote paper_tables.tex and algorithm1_mng.tex to {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack")
    a = ap.parse_args()
    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    build_tables(
        Path(r"D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v14\report_mng\all_scores.csv"),
        Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\report_ablation2_full_3host\ablation_scores.csv"),
        Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\shapley\shapley_summary.csv"),
        out_dir / "exp5_runtime.csv",
        out_dir,
    )


if __name__ == "__main__":
    main()
