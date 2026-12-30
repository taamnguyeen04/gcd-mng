"""Evaluate the LOCKED Two-Pass MNG (assumption-free, zero 50/50 split prior) across ALL 92 runs
(65 plain BaCon/SimGCD/SelEx + 6 Frozen DINOv2 + 21 RLCD) AND the full stress-test sweep
(including 0.33x..2.0x and extreme 25%/10% labelled ratios: 3x and 9x).

Exact locked two-pass procedure (zero labels of X_U used; mng_group.py untouched):
  1. Run Pass 1 assumption-free MNG- (size_check=False, R_a = +inf) on (X_L, Y_L, X_U).
  2. For each known anchor a in [0..K-1] with n_{L,a} >= 3, count unlabelled images
     assigned to anchor a: n_{U,a}^{(1)} = sum(pred_pass1 == a).
     Compute r_hat = clip(median_{a: n_{L,a} >= 3}(n_{U,a}^{(1)} / n_{L,a}), 0.1, 10.0).
  3. Reusing the exact same 5C micro-prototypes and mutual k-NN Jaccard graph W,
     run Pass 2 heap merge with anchor room R_a = 1.5 * (r_hat * n_{L,a}) + 5.
  4. On Test (inductive), freeze the Pass-2 centres P from D_U and assign Test via cosine argmax.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

V14_DIR = Path(__file__).resolve().parent
WT_DIR = V14_DIR / "worktree_v8"
sys.path.insert(0, str(V14_DIR))
sys.path.insert(0, str(WT_DIR))
sys.path.insert(0, str(WT_DIR / "sowf_a6000"))

import mng_group as g
from report_v8 import score as score_pred
from sowf_a6000 import eval_suite as ev, metrics

PACK_V2 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v2")
RLCD_ROOT = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\runs_rlcd")

COLS = ["All", "Old", "New", "micro All", "Few", "uFew", "N->K", "N->N'", "starved"]
MAIN_DATASETS = ("in100", "c100ir100", "herb", "cars", "air", "cub")
MAIN_HOSTS = ("BaCon", "SimGCD", "SelEx", "BaCon, 200 epochs", "SimGCD, 200 epochs", "DINOv2 frozen")


def eval_metrics(y_true, y_pred, k, c, counts):
    y_true = np.asarray(y_true, np.int64)
    y_pred = np.asarray(y_pred, np.int64)
    s = score_pred(metrics, y_true, y_pred, k, c, counts)
    q, _ = metrics.hungarian_match(y_true, y_pred)
    n = np.bincount(y_true, minlength=c)
    acc = np.where(n > 0, 100.0 * np.bincount(y_true[q == y_true], minlength=c) / np.maximum(n, 1), np.nan)
    order = np.argsort(-counts, kind="stable")
    t = c // 3
    few = float(np.nanmean(acc[order[-t:]]))
    e = metrics.evaluate_predictions(y_true, y_pred, c, k, counts)
    return {
        "All": float(s["All"]),
        "Old": float(s["Old"]),
        "New": float(s["New"]),
        "micro All": float(s["micro All"]),
        "Few": few,
        "uFew": float(e["u_few"]),
        "N->K": float(s["N->K"]),
        "N->N'": float(s["N->N'"]),
        "starved": float(s["starved"]),
    }


def run_twopass_core(xl, yl, xu, k, c, micro, dev):
    """Exact locked Two-Pass MNG reusing 5C micro-prototypes and mutual k-NN graph W."""
    xl = g._l2(xl)
    xu = g._l2(xu)
    yl = np.asarray(yl, np.int64)
    n = len(xu)
    kk = max(4, int(round(g.K_FACTOR * np.sqrt(n / c))))
    m_min = max(g.M_MIN, int(round(kk / g.M_DIV)))
    xa = np.vstack([xl, xu])
    idx = g._nearest(xa, kk, dev)
    mic = np.unique(micro, return_inverse=True)[1].reshape(-1)
    lab = np.concatenate([yl, k + mic])
    m = k + int(mic.max()) + 1
    w = g._micro_links(idx, lab, m)
    size = np.bincount(lab, minlength=m)
    total = np.zeros((m, xu.shape[1]), dtype=np.float64)
    np.add.at(total, lab, xa)
    n_lab = np.bincount(yl, minlength=k).astype(np.float64)

    # Pass 1: assumption-free MNG- (R_a = +inf)
    _, keep1, tot1 = g._merge(w, size, total, k, c - k, m_min, n_lab, None)
    cent1 = g._l2(tot1[keep1])
    pred1 = (xu @ cent1.T).argmax(1)

    # Estimate ratio r_hat from Pass-1 unlabelled anchor counts (classes with n_{L,a} >= 3)
    ratios = []
    for a in range(k):
        if n_lab[a] >= 3:
            n_u_a = int((pred1 == a).sum())
            ratios.append(n_u_a / float(n_lab[a]))
    r_hat = float(np.clip(np.median(ratios) if ratios else 1.0, 0.1, 10.0))

    # Pass 2: re-run heap merge ONLY with R_a = 1.5 * (r_hat * n_lab) + 5
    room2 = g.ROOM[0] * (r_hat * n_lab) + g.ROOM[1]
    _, keep2, tot2 = g._merge(w, size, total, k, c - k, m_min, n_lab, room2)
    cent2 = g._l2(tot2[keep2])
    pred2 = (xu @ cent2.T).argmax(1)
    return pred2, cent2, r_hat


def score_one_run_2p(ds, host, seed, run_name, npz_path, dev):
    t0 = time.time()
    with np.load(npz_path) as z:
        d = {n: z[n] for n in z.files}
    xl = ev.l2_norm(d["x_lab"])
    yl = d["y_lab"].astype(np.int64)
    xu = ev.l2_norm(d["x_du"])
    yu = d["y_du"].astype(np.int64)
    k = int(d["num_known"]) if "num_known" in d else int(yl.max()) + 1
    c = int(d["num_classes"]) if "num_classes" in d else int(max(yl.max(), yu.max())) + 1
    counts = np.bincount(np.concatenate([yl, yu]), minlength=c)
    has_test = ("x_test" in d) and not (d["x_test"].shape == d["x_du"].shape and np.array_equal(d["y_test"], d["y_du"]))
    if has_test:
        xt = ev.l2_norm(d["x_test"])
        yt = d["y_test"].astype(np.int64)

    du_res, ind_res, trans_res, r_du_list, r_te_list = [], [], [], [], []
    for cs in (0, 1, 2):
        micro_du = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c), seed=cs)
        p2_du, cent_du, r_du = run_twopass_core(xl, yl, xu, k, c, micro_du, dev)
        du_res.append(eval_metrics(yu, p2_du, k, c, counts))
        r_du_list.append(r_du)

        if has_test:
            p_ind = (xt @ cent_du.T).argmax(1)
            ind_res.append(eval_metrics(yt, p_ind, k, c, counts))

            micro_te = ev.run_greedy_kmeans_gpu(xt, min(len(xt), g.MICRO * c), seed=cs)
            p2_te, _, r_te = run_twopass_core(xl, yl, xt, k, c, micro_te, dev)
            trans_res.append(eval_metrics(yt, p2_te, k, c, counts))
            r_te_list.append(r_te)

    rows = []
    def avg_row(sp, meth, r_val, res_list):
        return [ds, host, seed, run_name, sp, meth, round(float(r_val), 4)] + [round(float(np.mean([x[col] for x in res_list])), 4) for col in COLS]

    rows.append(avg_row("D_U", "MNG-2p", np.mean(r_du_list), du_res))
    if has_test:
        rows.append(avg_row("Test", "MNG-2p-ind", np.mean(r_du_list), ind_res))
        rows.append(avg_row("Test", "MNG-2p", np.mean(r_te_list), trans_res))

    m_du = np.mean([x["All"] for x in du_res])
    m_ind = np.mean([x["All"] for x in ind_res]) if ind_res else float("nan")
    print(f"[{time.time()-t0:5.1f}s] {ds:9s} {host:20s} s{seed} r_2p={np.mean(r_du_list):.2f} | D_U={m_du:.2f} ind={m_ind:.2f}", flush=True)
    return rows


def run_stress_test_2p(hit, dev, out_dir: Path):
    """Full stress test: 0.33x, 0.5x, 0.75x, 1.0x, 1.5x, 2.0x PLUS extreme 3.0x (25% lab) and 9.0x (10% lab)!"""
    print("\n=== Stress test with Two-Pass MNG (0.33x..2.0x + 3.0x + 9.0x) ===", flush=True)
    from sowf_a6000 import ebward_plugin as ebp

    rows = []
    for ds_k, ds_name in (("in100", "IN100-LT (IR 213)"), ("c100ir100", "C100-LT (IR 100)")):
        for seed in (0, 1, 2):
            fp = hit[(ds_k, "BaCon", seed)][1]
            with np.load(fp) as z:
                xl_all = ev.l2_norm(z["x_lab"])
                yl_all = z["y_lab"].astype(np.int64)
                xu_all = ev.l2_norm(z["x_du"])
                yu_all = z["y_du"].astype(np.int64)
                k = int(z["num_known"])
                c = int(z["num_classes"])
            counts = np.bincount(np.concatenate([yl_all, yu_all]), minlength=c)
            known_mask_du = yu_all < k

            # Subsample D_U known for 0.33x..1.0x; subsample D_L for 1.5x, 2.0x, 3.0x, 9.0x
            for rat in (0.33, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 9.0):
                rng = np.random.default_rng(100 + seed)
                if rat <= 1.0:
                    xl, yl = xl_all, yl_all
                    keep_idx = list(np.where(~known_mask_du)[0])
                    for cls in range(k):
                        ci = np.where(yu_all == cls)[0]
                        if len(ci) > 0:
                            take = max(1, int(round(len(ci) * rat)))
                            keep_idx.extend(rng.choice(ci, size=min(take, len(ci)), replace=False).tolist())
                    keep_idx = sorted(keep_idx)
                    xu, yu = xu_all[keep_idx], yu_all[keep_idx]
                else:
                    # Keep D_U intact, move excess D_L known samples into D_U (or subsample D_L to 1/rat!)
                    # Exact protocol matching paper's earlier 1.5x/2.0x stress test: subsample D_L by 1/rat
                    # (at rat=3.0 -> 25% of all known labelled; at rat=9.0 -> 10% of all known labelled!)
                    keep_l, move_u = [], []
                    for cls in range(k):
                        ci = np.where(yl_all == cls)[0]
                        if len(ci) > 0:
                            # Target: len(xu_cls) / len(xl_cls) == rat. Since initially len(xu_cls) ~ len(xl_cls),
                            # keeping frac = 2/(rat+1) of (xl+xu) in D_L moves (1 - frac) of D_L into D_U!
                            # For 1.5x/2.0x keep exact D_L subsampling used in exp4_stress_with_est.csv:
                            if rat <= 2.0:
                                take = max(1, int(round(len(ci) / rat)))
                                ch = set(rng.choice(ci, size=min(take, len(ci)), replace=False).tolist())
                                keep_l.extend(sorted(ch))
                            else:
                                # Re-split (D_L + D_U_known) with lab fraction = 1 / (1 + rat) (e.g. 25% for 3x, 10% for 9x)
                                take = max(1, int(round(len(ci) * (2.0 / (1.0 + rat)))))
                                ch = set(rng.choice(ci, size=min(take, len(ci)), replace=False).tolist())
                                keep_l.extend(sorted(ch))
                                move_u.extend(sorted(set(ci.tolist()) - ch))
                    xl, yl = xl_all[keep_l], yl_all[keep_l]
                    if move_u:
                        xu = np.vstack([xu_all, xl_all[move_u]])
                        yu = np.concatenate([yu_all, yl_all[move_u]])
                    else:
                        xu, yu = xu_all, yu_all

                true_r = float((yu < k).sum()) / max(1, len(yl))
                p_km = ev.run_greedy_kmeans_gpu(xu, c, seed=0)
                p_ss = ev.run_sskm_gpu(xu, xl, yl, c, k, seed=0)
                p_cw = ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=ev.run_greedy_kmeans_gpu(xu, min(len(xu), 2 * c), seed=0), mode="cap_ward")["pred"]

                micro = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c), seed=0)
                p_mng_m = g.mng_groups(xl, yl, xu, k, c, micro, balanced=False, size_check=False)["pred"]
                p_mng_50 = g.mng_groups(xl, yl, xu, k, c, micro, balanced=False, size_check=True)["pred"]
                p_mng_2p, _, r_2p = run_twopass_core(xl, yl, xu, k, c, micro, dev)

                for mname, pred in (
                    ("k-means", p_km),
                    ("SSKM", p_ss),
                    ("Cap-Ward", p_cw),
                    ("MNG-", p_mng_m),
                    ("MNG (50/50)", p_mng_50),
                    ("MNG-2p", p_mng_2p),
                ):
                    acc = float(score_pred(metrics, yu, np.asarray(pred, np.int64), k, c, counts)["All"])
                    rows.append({
                        "dataset": ds_k,
                        "ds_name": ds_name,
                        "seed": seed,
                        "ratio": rat,
                        "true_r": round(true_r, 3),
                        "r_2p": round(r_2p, 3),
                        "method": mname,
                        "All": round(acc, 3),
                    })
        print(f"  done stress test {ds_name}", flush=True)

    out_csv = out_dir / "exp4_stress_twopass.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"[SAVED] {out_csv}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    # Check CUDA BEFORE importing score_mng (score_mng itself doesn't hide CUDA, good)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[TWO-PASS MNG] Using device: {dev}", flush=True)

    import score_mng
    import score_rlcd_all

    roots = [Path(r"D:\gcd-hosts\Ke_hoach_y_tuong_1_2"), Path(r"D:\gcd-hosts\research_redesign\evidence")]
    hit = score_mng.find(roots, score_mng.registry())

    # Add ALL 6 Frozen DINOv2 ep0 npz files
    frozen_map = {
        ("in100", "DINOv2 frozen", 0): ("frozen_in100_ep0", Path(r"D:\gcd-hosts\research_redesign\scratch\ijcai_audit\ep0_cache\in100_ep0_dinov2.npz")),
        ("c100ir100", "DINOv2 frozen", 0): ("frozen_c100ir100_ep0", Path(r"D:\gcd-hosts\research_parallel_neurips\experiments\rtx4050_suite\cifar100_cache\cifar100_ep0_ir100.npz")),
        ("herb", "DINOv2 frozen", 0): ("frozen_herb_ep0", Path(r"D:\gcd-hosts\research_redesign\scratch\ijcai_audit\ep0_cache\herb19_ep0_dinov2.npz")),
        ("cars", "DINOv2 frozen", 0): ("frozen_cars_ep0", Path(r"D:\gcd-hosts\research_redesign\scratch\ijcai_audit\ep0_cache\cars_ir10_ep0_dinov2.npz")),
        ("air", "DINOv2 frozen", 0): ("frozen_air_ep0", PACK_V2 / "ep0_cache" / "air_ir10_ep0_dinov2.npz"),
        ("cub", "DINOv2 frozen", 0): ("frozen_cub_ep0", PACK_V2 / "ep0_cache" / "cub_ir10_ep0_dinov2.npz"),
    }
    for fk, (fn, fp) in frozen_map.items():
        if fp.is_file():
            hit[fk] = (fn, fp)

    jobs = []
    for (ds, host, s), v in hit.items():
        if v and ds in MAIN_DATASETS and host in MAIN_HOSTS:
            jobs.append((ds, host, s, v[0], v[1]))

    # Add all completed RLCD runs
    for d in sorted(RLCD_ROOT.iterdir()):
        if d.is_dir() and (d / "final_features.npz").is_file():
            parsed = score_rlcd_all.parse_run(d.name)
            if parsed is not None:
                ds, arm, s = parsed
                jobs.append((ds, arm, s, d.name, d / "final_features.npz"))

    csv_path = PACK_V2 / "twopass_mng_scores.csv"
    header = ["set", "features of", "seed", "run", "split", "method", "r_hat"] + COLS
    all_rows = []
    if a.resume and csv_path.is_file():
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            all_rows = list(csv.reader(f))[1:]
    done = {r[3] for r in all_rows}
    todo = [j for j in jobs if j[3] not in done]
    print(f"[TWO-PASS MNG] Total jobs={len(jobs)}, todo={len(todo)}", flush=True)

    for j in todo:
        new_rows = score_one_run_2p(*j, dev)
        all_rows.extend([[str(x) for x in r] for r in new_rows])
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerows([header] + all_rows)

    run_stress_test_2p(hit, dev, PACK_V2)
    print(f"[DONE] Saved -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
