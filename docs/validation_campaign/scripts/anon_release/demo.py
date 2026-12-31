"""Quick CPU demonstration of MNG-2p-s and all post-hoc baselines on synthetic long-tail data.

Generates a small synthetic long-tail L2-normalized embedding dataset (K=10 Known, C=20 total,
imbalance ratio 15, 50% labelled Known split, plus balanced inductive Test split), runs MNG-2p-s,
MNG^-, and all baselines on CPU, and prints both D_U and inductive Test metrics in under 15 seconds.
"""
from __future__ import annotations

import time
import numpy as np

import mng_group as g
import mng_methods as mm


def make_synthetic_lt_gcd(
    k_known: int = 10,
    c_total: int = 20,
    dim: int = 64,
    ir: float = 15.0,
    max_per_class: int = 120,
    test_per_class: int = 30,
    noise_std: float = 0.20,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    class_centers = mm.l2_normalize(rng.standard_normal((c_total, dim)).astype(np.float32))
    # Exponentially decaying class sizes spanning [max_per_class / ir, max_per_class]
    ranks = rng.permutation(c_total)
    raw_sizes = np.array(
        [max(8, int(round(max_per_class * (ir ** (-r / max(c_total - 1, 1)))))) for r in ranks],
        dtype=np.int64,
    )

    xl_list, yl_list, xu_list, yu_list, xt_list, yt_list = [], [], [], [], [], []
    for cls in range(c_total):
        n_cls = int(raw_sizes[cls])
        # Slightly broader variance for tail / novel classes to mirror long-tail geometry
        std = noise_std * (1.15 if cls >= k_known else 1.0)
        pts = mm.l2_normalize(class_centers[cls] + rng.normal(0.0, std, size=(n_cls, dim)).astype(np.float32))
        if cls < k_known:
            n_lab = max(3, n_cls // 2)
            xl_list.append(pts[:n_lab])
            yl_list.append(np.full(n_lab, cls, dtype=np.int64))
            xu_list.append(pts[n_lab:])
            yu_list.append(np.full(n_cls - n_lab, cls, dtype=np.int64))
        else:
            xu_list.append(pts)
            yu_list.append(np.full(n_cls, cls, dtype=np.int64))

        pts_t = mm.l2_normalize(class_centers[cls] + rng.normal(0.0, std, size=(test_per_class, dim)).astype(np.float32))
        xt_list.append(pts_t)
        yt_list.append(np.full(test_per_class, cls, dtype=np.int64))

    xl = np.vstack(xl_list)
    yl = np.concatenate(yl_list)
    xu = np.vstack(xu_list)
    yu = np.concatenate(yu_list)
    xt = np.vstack(xt_list)
    yt = np.concatenate(yt_list)
    counts = np.bincount(np.concatenate([yl, yu]), minlength=c_total)
    return xl, yl, xu, yu, xt, yt, k_known, c_total, counts


def main() -> None:
    t_start = time.perf_counter()
    dev = "cpu"
    xl, yl, xu, yu, xt, yt, k, c, counts = make_synthetic_lt_gcd(seed=42)
    print(
        f"Synthetic long-tail GCD: K={k}, C={c}, |D_L|={len(yl)}, |D_U|={len(yu)}, "
        f"|Test|={len(yt)}, IR={counts.max()/counts.min():.1f} (device={dev})"
    )

    # Shared micro-prototypes & mutual k-NN graph
    mic2 = mm.run_greedy_kmeans(xu, min(len(xu), 2 * c), seed=0, device=dev)
    mic5 = mm.run_greedy_kmeans(xu, min(len(xu), g.MICRO * c), seed=0, device=dev)
    gctx = mm.build_shared_graph(xl, yl, xu, k, c, mic5, dev=dev)

    # Run MNG-2p-s first to obtain the shared dispersion-adaptive room R_a
    r_m2ps = mm.run_mng_twopass_s(gctx, use_dispersion_s=True, clip_upper=None, merge_mode="mng")
    room_s = r_m2ps["room_arr"]

    p_km = mm.run_greedy_kmeans(xu, c, seed=0, device=dev)
    c_km = mm.group_centres(xu, p_km, c)

    p_ss = mm.run_sskm(xu, xl, yl, c, k, seed=0, device=dev)
    c_ss = mm.group_centres(xu, p_ss, c)

    p_cw2, c_cw2 = mm.run_cap_ward(xu, c, xl, yl, mic2)
    p_cw5, c_cw5 = mm.run_cap_ward(xu, c, xl, yl, mic5)
    p_fi, c_fi = mm.run_finch(xu, c, dev=dev)

    p_al_nr, c_al_nr = mm.run_anchored_avg_linkage(xl, yl, xu, k, c, mic5, None, gctx["m_min"])
    p_al_r, c_al_r = mm.run_anchored_avg_linkage(xl, yl, xu, k, c, mic5, room_s, gctx["m_min"])

    r_sa_nr = mm.merge_graph(gctx, room_arr=None, mode="sparse_avglink")
    r_sa_r = mm.merge_graph(gctx, room_arr=room_s, mode="sparse_avglink")

    r_gdl_nr = mm.run_gdl_5c(xl, yl, xu, k, c, mic5, dev=dev, room_arr=None, m_min=gctx["m_min"])
    r_gdl_r = mm.run_gdl_5c(xl, yl, xu, k, c, mic5, dev=dev, room_arr=room_s, m_min=gctx["m_min"])

    r_gca_nr = mm.run_gca_agg_5c(xl, yl, xu, k, c, mic5, dev=dev, room_arr=None, m_min=gctx["m_min"])
    r_gca_r = mm.run_gca_agg_5c(xl, yl, xu, k, c, mic5, dev=dev, room_arr=room_s, m_min=gctx["m_min"])

    r_ganc_nr = mm.merge_graph(gctx, room_arr=None, mode="ganc")
    r_ganc_r = mm.merge_graph(gctx, room_arr=room_s, mode="ganc")

    runs = [
        ("k-means", p_km, c_km, False),
        ("SSKM", p_ss, c_ss, True),
        ("CW-2C", p_cw2, c_cw2, False),
        ("CW-5C", p_cw5, c_cw5, False),
        ("FINCH", p_fi, c_fi, False),
        ("AvgLink", p_al_nr, c_al_nr, True),
        ("AvgLink+R", p_al_r, c_al_r, True),
        ("Sparse-AvgLink", r_sa_nr["pred"], r_sa_nr["centres"], True),
        ("Sparse-AvgLink+R", r_sa_r["pred"], r_sa_r["centres"], True),
        ("GDL", r_gdl_nr["pred"], r_gdl_nr["centres"], True),
        ("GDL+R", r_gdl_r["pred"], r_gdl_r["centres"], True),
        ("GCA-Agg", r_gca_nr["pred"], r_gca_nr["centres"], True),
        ("GCA-Agg+R", r_gca_r["pred"], r_gca_r["centres"], True),
        ("GANC", r_ganc_nr["pred"], r_ganc_nr["centres"], True),
        ("GANC+R", r_ganc_r["pred"], r_ganc_r["centres"], True),
        ("MNG^-", r_m2ps["p1_pred"], r_m2ps["p1_centres"], True),
        ("MNG-2p-s", r_m2ps["pred"], r_m2ps["centres"], True),
    ]

    hdr = f"{'Method':<18s} | {'D_U All':>7s} {'Old':>6s} {'New':>6s} {'New_kp':>7s} | {'Test All':>8s} {'Old':>6s} {'New':>6s} {'New_kp':>7s}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for name, pred_u, cent, has_kp in runs:
        mu = mm.eval_all_metrics(yu, pred_u, k, c, counts)
        pred_t = mm.assign_inductive(xt, cent)
        mt = mm.eval_all_metrics(yt, pred_t, k, c, counts)
        nkp_u = f"{mu['New_kp']:7.2f}" if has_kp else f"{'n/a':>7s}"
        nkp_t = f"{mt['New_kp']:7.2f}" if has_kp else f"{'n/a':>7s}"
        print(
            f"{name:<18s} | {mu['All']:7.2f} {mu['Old']:6.2f} {mu['New']:6.2f} {nkp_u} | "
            f"{mt['All']:8.2f} {mt['Old']:6.2f} {mt['New']:6.2f} {nkp_t}"
        )

    ov = mm.audit_room_overflow(r_m2ps["pre_pred"], r_m2ps["pred"], yu, room_s, k)
    print(
        f"\nMNG-2p-s diagnostics: r_hat={r_m2ps['r_hat']:.2f}, s={r_m2ps['s_disp']:.2f}, "
        f"mult={r_m2ps['mult']:.2f}, overflow_anchors={ov['overflow_anchor_pct']:.1f}%"
    )
    print(f"Total CPU runtime: {time.perf_counter() - t_start:.2f} s")


if __name__ == "__main__":
    main()
