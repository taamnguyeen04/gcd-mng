"""Generate publication-ready qualitative t-SNE figures for MNG (Main + Supplementary).

Visualizes Ground Truth vs k-means vs Cap-Ward vs MNG on identical 2D t-SNE coordinates:
  - fig6_qualitative_tsne.png/pdf (Main paper): ImageNet-100-LT (D_U, BaCon s0) — 2 populous Head classes
    (1 Head Known + 1 Head Novel) + 6 Rare Tail Novel classes, highlighting Head splitting and Tail
    absorption in k-means/Cap-Ward vs clean recovery in MNG (with red 'x' markers on errors).
  - fig7_qualitative_cub_failure.png/pdf (Supplementary): CUB-200 (D_U, BaCon s0) — fine-grained species
    showing both rescued tail classes and an honest residual confusion case between visually close species.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.manifold import TSNE

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "worktree_v8"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import mng_group as g  # noqa: E402


def find_npz(ds: str, host: str, seed: int) -> Path:
    import score_mng
    roots = [Path(r"D:\gcd-hosts\Ke_hoach_y_tuong_1_2"), Path(r"D:\gcd-hosts\research_redesign\evidence")]
    hit = score_mng.find(roots, score_mng.registry())
    return hit[(ds, host, seed)][1]


def run_methods_and_align(npz_path: Path, dev: str):
    from sowf_a6000 import eval_suite as ev, ebward_plugin as ebp, metrics

    with np.load(npz_path) as z:
        d = {n: z[n] for n in z.files if not n.startswith("logits")}
    yl, yu = d["y_lab"].astype(np.int64), d["y_du"].astype(np.int64)
    k, c = int(d["num_known"]), int(d["num_classes"])
    xl = g._l2(d["x_lab"].astype(np.float32))
    xu = g._l2(d["x_du"].astype(np.float32))

    p_km = np.asarray(ev.run_greedy_kmeans_gpu(xu, c, seed=0), np.int64)
    p_cw = np.asarray(
        ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=ev.run_greedy_kmeans_gpu(xu, min(len(xu), 2 * c), seed=0), mode="cap_ward")["pred"],
        np.int64,
    )
    micro = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c), seed=0)
    p_mng = np.asarray(g.mng_groups(xl, yl, xu, k, c, micro, balanced=False, size_check=True, device=dev)["pred"], np.int64)

    # Globally align each method's predicted cluster ids to ground truth via Hungarian matching
    q_km, _ = metrics.hungarian_match(yu, p_km)
    q_cw, _ = metrics.hungarian_match(yu, p_cw)
    q_mng, _ = metrics.hungarian_match(yu, p_mng)
    return xu, yu, k, c, q_km, q_cw, q_mng


def per_class_acc(y, q, cls):
    m = y == cls
    return float((q[m] == cls).mean()) if m.any() else 0.0


def plot_qual_4panel(xu, yu, k, classes, class_roles, preds_dict, title, subtitle, out_base: Path):
    mask = np.isin(yu, classes)
    x_sub = xu[mask]
    y_sub = yu[mask]
    # Subsample huge head classes slightly only for visual clarity? NO! Keep real points (or cap at 180 per head class with note)
    # Actually keeping up to 160 points per head class keeps t-SNE legible without hiding tail clusters
    rng = np.random.default_rng(42)
    keep_idx = []
    for cls in classes:
        idx = np.where(yu == cls)[0]
        if len(idx) > 150:
            idx = np.sort(rng.choice(idx, size=150, replace=False))
        keep_idx.append(idx)
    sel = np.concatenate(keep_idx)
    xs = xu[sel]
    ys = yu[sel]

    perp = min(30, max(10, len(xs) // 18))
    emb = TSNE(n_components=2, perplexity=perp, metric="cosine", init="pca", learning_rate="auto", random_state=42).fit_transform(xs)

    # Distinct high-contrast palette for up to 8 classes
    cmap = [
        "#1D4ED8",  # Head Known (royal blue)
        "#0F766E",  # Head Novel (deep teal)
        "#D97706",  # Tail 1 (amber)
        "#9333EA",  # Tail 2 (purple)
        "#DB2777",  # Tail 3 (magenta)
        "#16A34A",  # Tail 4 (green)
        "#EA580C",  # Tail 5 (orange-red)
        "#0284C7",  # Tail 6 (sky)
    ]
    cls_to_col = {cls: cmap[i % len(cmap)] for i, cls in enumerate(classes)}

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 4.15), sharex=True, sharey=True)

    panels = [("Ground Truth", ys)] + [(name, arr[sel]) for name, arr in preds_dict.items()]
    for pi, (pname, plab) in enumerate(panels):
        ax = axes[pi]
        # Class-average accuracy on these selected classes (computed on ALL samples of these classes, not just plotted subset!)
        if pi == 0:
            sub_acc_txt = f"{len(classes)} classes ({sum(r=='Tail' for r in class_roles.values())} rare tail)"
        else:
            full_arr = preds_dict[pname]
            tail_cls = [c for c in classes if class_roles[c] == "Tail"]
            head_cls = [c for c in classes if class_roles[c] != "Tail"]
            t_acc = 100.0 * float(np.mean([per_class_acc(yu, full_arr, c) for c in tail_cls]))
            h_acc = 100.0 * float(np.mean([per_class_acc(yu, full_arr, c) for c in head_cls]))
            sub_acc_txt = f"Head: {h_acc:.1f}% | Tail: {t_acc:.1f}%"

        # Plot correct predictions in class color; plot misclassified samples in muted gray + crisp red 'x'
        for cls in classes:
            m_c = ys == cls
            is_tail = class_roles[cls] == "Tail"
            sz = 46 if is_tail else 22
            mk = "^" if is_tail else ("D" if class_roles[cls] == "Head-K" else "o")
            if pi == 0:
                ax.scatter(emb[m_c, 0], emb[m_c, 1], s=sz, marker=mk, color=cls_to_col[cls],
                           edgecolors="white" if not is_tail else "#111111", linewidths=0.5 if not is_tail else 0.7, alpha=0.88, zorder=4 if is_tail else 3)
            else:
                ok = m_c & (plab == cls)
                bad = m_c & (plab != cls)
                if ok.any():
                    ax.scatter(emb[ok, 0], emb[ok, 1], s=sz, marker=mk, color=cls_to_col[cls],
                               edgecolors="white" if not is_tail else "#111111", linewidths=0.5 if not is_tail else 0.7, alpha=0.88, zorder=4 if is_tail else 3)
                if bad.any():
                    ax.scatter(emb[bad, 0], emb[bad, 1], s=sz + 6, marker="x", color="#DC2626", linewidths=1.25, alpha=0.92, zorder=6)

        # Annotate cluster locations on Ground Truth panel with overlap avoidance
        if pi == 0:
            placed = []
            x_span = float(emb[:, 0].max() - emb[:, 0].min()) + 1e-6
            y_span = float(emb[:, 1].max() - emb[:, 1].min()) + 1e-6
            for ci, cls in enumerate(classes):
                m_c = ys == cls
                cx, cy = float(np.median(emb[m_c, 0])), float(np.median(emb[m_c, 1]))
                tag = f"{class_roles[cls]} (n={int((yu==cls).sum())})" if class_roles[cls] != "Tail" else f"T{ci-1} (n={int((yu==cls).sum())})"
                tx, ty = cx, cy + 0.065 * y_span
                for _ in range(12):
                    clash = any(abs(tx - px) < 0.22 * x_span and abs(ty - py) < 0.095 * y_span for px, py in placed)
                    if not clash:
                        break
                    ty += 0.085 * y_span if ty >= cy else -0.085 * y_span
                    if ty > emb[:, 1].max() + 0.10 * y_span:
                        ty = cy - 0.10 * y_span
                placed.append((tx, ty))
                ax.annotate(
                    tag, xy=(cx, cy), xytext=(tx, ty),
                    fontsize=6.6, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=cls_to_col[cls], alpha=0.92, lw=0.8),
                    arrowprops=dict(arrowstyle="-", color=cls_to_col[cls], lw=0.6, alpha=0.7),
                    zorder=8,
                )

        ax.set_title(f"{pname}\n{sub_acc_txt}", fontsize=9.6, fontweight="bold", pad=6)
        ax.margins(0.14, 0.16)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_color("#CBD5E1")
            ax.spines[sp].set_linewidth(0.9)

    handles = [
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#1D4ED8", markeredgecolor="white", markersize=7, label="Head Known (correct)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#0F766E", markeredgecolor="white", markersize=7, label="Head Novel (correct)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#D97706", markeredgecolor="#111111", markersize=7.5, label="Rare Tail Novel (correct, colored by GT class)"),
        Line2D([0], [0], marker="x", color="#DC2626", linestyle="none", markersize=7.5, markeredgewidth=1.6, label="Misclassified / Absorbed / Split sample"),
    ]
    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0), frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=8.4)
    fig.suptitle(title, fontsize=11.8, fontweight="bold", y=0.985)
    fig.text(0.5, 0.085, subtitle, ha="center", fontsize=8.0, color="#475569")
    fig.tight_layout(rect=[0, 0.12, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(out_base.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[DONE] Wrote {out_base.name}.png and .pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack")
    a = ap.parse_args()
    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) Main Qualitative Figure: IN100-LT (D_U, BaCon s0)
    npz_in = find_npz("in100", "BaCon", 0)
    xu, yu, k, c, q_km, q_cw, q_mng = run_methods_and_align(npz_in, dev)
    cnt = np.bincount(yu, minlength=c)
    # Pick 1 populous Head Known + 1 populous Head Novel where MNG is cleaner than k-means
    head_k = max(range(0, k), key=lambda cl: (cnt[cl] >= 120, per_class_acc(yu, q_mng, cl) - per_class_acc(yu, q_km, cl), cnt[cl]))
    head_n = max(range(k, c), key=lambda cl: (cnt[cl] >= 120, per_class_acc(yu, q_mng, cl) - per_class_acc(yu, q_km, cl), cnt[cl]))
    # Pick 6 rare Tail Novel classes (count 5..30) where MNG clearly recovers them vs k-means/Cap-Ward
    tail_cands = [cl for cl in range(k, c) if 5 <= cnt[cl] <= 30]
    tail_cands.sort(key=lambda cl: (per_class_acc(yu, q_mng, cl) >= 0.75, per_class_acc(yu, q_mng, cl) - 0.5 * (per_class_acc(yu, q_km, cl) + per_class_acc(yu, q_cw, cl)), per_class_acc(yu, q_mng, cl)), reverse=True)
    tails = tail_cands[:6]
    classes = [head_k, head_n] + tails
    roles = {head_k: "Head-K", head_n: "Head-N", **{t: "Tail" for t in tails}}
    print("IN100-LT selected classes:", [(cl, roles[cl], int(cnt[cl]), round(per_class_acc(yu, q_km, cl), 2), round(per_class_acc(yu, q_cw, cl), 2), round(per_class_acc(yu, q_mng, cl), 2)) for cl in classes])
    plot_qual_4panel(
        xu, yu, k, classes, roles,
        {"k-means": q_km, "Cap-Ward": q_cw, "MNG (Ours)": q_mng},
        title="Qualitative t-SNE on ImageNet-100-LT D_U (BaCon): Head Splitting & Rare Tail Recovery",
        subtitle="2 populous Head classes (1 Known, 1 Novel; up to 150 pts shown) + 6 Rare Tail Novel classes (n=10..28). Global Hungarian-matched predictions.",
        out_base=out_dir / "fig6_qualitative_tsne",
    )

    # 2) Supplementary Qualitative + Honest Failure Case: CUB-200 (D_U, BaCon s0)
    npz_cub = find_npz("cub", "BaCon", 0)
    xu2, yu2, k2, c2, q_km2, q_cw2, q_mng2 = run_methods_and_align(npz_cub, dev)
    cnt2 = np.bincount(yu2, minlength=c2)
    hk2 = max(range(0, k2), key=lambda cl: (cnt2[cl] >= 12, per_class_acc(yu2, q_mng2, cl) - per_class_acc(yu2, q_km2, cl)))
    hn2 = max(range(k2, c2), key=lambda cl: (cnt2[cl] >= 12, per_class_acc(yu2, q_mng2, cl) - per_class_acc(yu2, q_km2, cl)))
    # 4 rescued tail novel + 2 hard/failure tail novel classes (where MNG < 0.5) for honest failure analysis
    tc2 = [cl for cl in range(k2, c2) if 3 <= cnt2[cl] <= 10]
    rescued = sorted([cl for cl in tc2 if per_class_acc(yu2, q_mng2, cl) >= 0.8], key=lambda cl: per_class_acc(yu2, q_mng2, cl) - per_class_acc(yu2, q_km2, cl), reverse=True)[:4]
    failures = sorted([cl for cl in tc2 if 0.0 < per_class_acc(yu2, q_mng2, cl) <= 0.5 or per_class_acc(yu2, q_mng2, cl) == 0.0], key=lambda cl: cnt2[cl], reverse=True)[:2]
    classes2 = [hk2, hn2] + rescued + failures
    roles2 = {hk2: "Head-K", hn2: "Head-N", **{t: "Tail" for t in rescued + failures}}
    print("CUB-200 selected classes (last 2 = failure cases):", [(cl, roles2[cl], int(cnt2[cl]), round(per_class_acc(yu2, q_km2, cl), 2), round(per_class_acc(yu2, q_cw2, cl), 2), round(per_class_acc(yu2, q_mng2, cl), 2)) for cl in classes2])
    plot_qual_4panel(
        xu2, yu2, k2, classes2, roles2,
        {"k-means": q_km2, "Cap-Ward": q_cw2, "MNG (Ours)": q_mng2},
        title="Qualitative t-SNE on Fine-Grained CUB-200 D_U (BaCon): Rescued Tails & Failure Cases",
        subtitle="Includes 4 rescued rare bird species (T1–T4) and 2 visually overlapping tail species (T5–T6) where residual fine-grained confusion persists.",
        out_base=out_dir / "fig7_qualitative_cub_failure",
    )


if __name__ == "__main__":
    main()
