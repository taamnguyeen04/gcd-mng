"""Suite 12 (Phase 6 Item 2): Stress-test for s_coef & offset + Held-out Host Sensitivity.

Part A (suite12a_stress_s_offset.csv):
  Tests why locked MNG-2p-s uses s_coef=2 and offset=5 right where they were designed to matter:
    - s_coef in {0.0, 1.0, 2.0, 3.0} (with offset=5.0, NO clip at 10; note s_coef=0 is 1.5x unclipped,
      distinct from old MNG-2p which clipped r_hat at 10)
    - offset in {0.0, 5.0, 10.0} (with s_coef=2.0)
    - Plus MNG- (no room) on the exact same graph/Pass-1 for reference.
  Evaluated on:
    1) Controlled IR sweep 1..200 (exact 4 pools & RNG from Suite 3: c100_bacon_ckpt, c100_frozen,
       in100_bacon_ckpt, in100_frozen; IR in {1, 10, 50, 100, 200}, 3 seeds).
    2) Split-ratio stress (exact 4 settings from Fig 2(b): IN100 BaCon, C100 BaCon, C100 SimGCD,
       IN100 SelEx at target ratios {0.33, 1.0, 3.0, 9.0, 18.0}, PLUS CUB BaCon at {9.0, 18.0}, 3 seeds).

Part B (suite12b_sensitivity_simgcd_rlcd.csv):
  Runs the exact same 6 one-at-a-time hyperparameter sweeps from Suite 11A on held-out hosts
  SimGCD and RLCD across IN100, C100, CUB (3 train seeds x 3 clustering seeds, D_U and Test_ind).
"""
from __future__ import annotations

import csv
import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

_HAS_CUDA = torch.cuda.is_available()
if _HAS_CUDA:
    _ = torch.zeros(1, device="cuda")

SCRIPTS_DIR = Path(__file__).resolve().parent
V14_DIR = Path(r"D:\gcd-hosts\gcd-mng\chung\v14")
WT_DIR = V14_DIR / "worktree_v8"
for _p in (str(SCRIPTS_DIR), str(V14_DIR), str(WT_DIR), str(WT_DIR / "sowf_a6000")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
import mng_group as g
import mng_v3_core as v3
import run_ijcai_v3_suites as s1mod
import run_ijcai_v3_suite11 as s11mod
from sowf_a6000 import eval_suite as ev
if _prev_cvd is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _prev_cvd

PACK_V3 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v3")
E3_POOLS = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\mng_validation_campaign\e3_pools")
OUT_STRESS = PACK_V3 / "suite12a_stress_s_offset.csv"
OUT_SENS_HO = PACK_V3 / "suite12b_sensitivity_simgcd_rlcd.csv"

STRESS_CONFIGS = [
    ("MNG-", "ref", -1.0, 0.0, 0.0, 0),
    ("s_coef=0", "s_coef", 0.0, 0.0, 5.0, 0),
    ("s_coef=1", "s_coef", 1.0, 1.0, 5.0, 0),
    ("s_coef=2*", "s_coef", 2.0, 2.0, 5.0, 1),
    ("s_coef=3", "s_coef", 3.0, 3.0, 5.0, 0),
    ("offset=0", "offset", 0.0, 2.0, 0.0, 0),
    ("offset=5*", "offset", 5.0, 2.0, 5.0, 1),
    ("offset=10", "offset", 10.0, 2.0, 10.0, 0),
]


def eval_stress_configs(gctx, yu, k, c, counts):
    """Run Pass 1 once and evaluate all 6 unique (s_coef, offset) configs + MNG-."""
    p1 = v3._merge_generic(gctx, room_arr=None, mode="mng")
    n_lab = gctx["n_lab"]
    valid = [a for a in range(k) if n_lab[a] >= 3]
    if len(valid) >= 5:
        r_vals = np.array([max(float((p1["pred"] == a).sum()), 0.5) / float(n_lab[a]) for a in valid], dtype=np.float64)
        r_hat = max(0.1, float(np.median(r_vals)))
        log_r = np.log(r_vals)
        s_disp = 1.4826 * float(np.median(np.abs(log_r - np.median(log_r))))
    else:
        r_hat, s_disp = float("nan"), float("nan")

    # Cache unique (s_coef, offset) evaluations so (2.0, 5.0) is computed once
    cache = {}
    out = []
    for label, param, val, sc, of, is_def in STRESS_CONFIGS:
        if param == "ref":
            pred = p1["pred"]
            mult = float("nan")
            fb = 1
        else:
            key = (sc, of)
            if key not in cache:
                rm = s11mod.compute_room_param(p1["pred"], n_lab, k, floor=1.5, s_coef=sc, offset=of)
                if rm is None:
                    cache[key] = (p1["pred"], float("nan"), 1)
                else:
                    p2 = v3._merge_generic(gctx, room_arr=rm, mode="mng")
                    mult_v = max(1.5, float(np.exp(sc * s_disp))) if np.isfinite(s_disp) else float("nan")
                    cache[key] = (p2["pred"], mult_v, 0)
            pred, mult, fb = cache[key]
        m = v3.eval_all_metrics(yu, pred, k, c, counts)
        out.append({
            "config": label, "param": param, "value": val, "s_coef": sc, "offset": of,
            "is_default": is_def, "r_hat": round(r_hat, 3) if np.isfinite(r_hat) else "",
            "s_disp": round(s_disp, 3) if np.isfinite(s_disp) else "",
            "mult": round(mult, 3) if np.isfinite(mult) else "",
            "fb_mng_minus": fb,
            **{col: round(m[col], 4) for col in v3.METRIC_COLS},
        })
    return out


def run_part_a(hit, dev: str):
    t0 = time.time()
    rows = []

    # 1) Controlled IR sweep 1..200 (exact Suite 3 pools & RNG)
    pools = [
        ("c100_bacon_ckpt", E3_POOLS / "c100_bacon_ckpt.npz", 80, 100, 10),
        ("c100_frozen", E3_POOLS / "c100_frozen.npz", 80, 100, 10),
        ("in100_bacon_ckpt", E3_POOLS / "in100_bacon_ckpt.npz", 50, 100, 20),
        ("in100_frozen", E3_POOLS / "in100_frozen.npz", 50, 100, 20),
    ]
    irs = [1, 10, 50, 100, 200]
    print("=== SUITE 12A-1: IR Sweep 1..200 (s_coef & offset) ===", flush=True)
    for pname, ppath, k, c, n_lab_cls in pools:
        with np.load(ppath) as z:
            x_tr, y_tr = g._l2(z["x_train"].astype(np.float32)), z["y_train"].astype(np.int64)
        n_max_du = 700 if "in100" in pname else 480
        cls_avail = np.array([int((y_tr == cls).sum()) - (n_lab_cls if cls < k else 0) for cls in range(c)])
        raw_200 = np.array([n_max_du * (200.0 ** (-i / (c - 1))) for i in range(c)])
        n_du_target = int(np.sum(np.minimum(np.maximum(1, np.round(raw_200)), cls_avail)))

        for ir in irs:
            for rseed in (0, 1, 2):
                rng = np.random.default_rng(1000 + 31 * ir + rseed)
                rng_l = np.random.default_rng(777 + rseed)
                lab_idx, rem_by_cls = [], {}
                for cls in range(c):
                    ci = np.where(y_tr == cls)[0]
                    perm = rng_l.permutation(ci)
                    if cls < k:
                        lab_idx.extend(perm[:n_lab_cls].tolist())
                        rem_by_cls[cls] = perm[n_lab_cls:]
                    else:
                        rem_by_cls[cls] = perm
                xl, yl = x_tr[lab_idx], y_tr[lab_idx]

                freq_order = rng.permutation(c)
                weights = np.array([float(ir) ** (-rank / (c - 1)) for rank in range(c)], dtype=np.float64)
                cap = np.array([len(rem_by_cls[freq_order[r]]) for r in range(c)], dtype=np.int64)
                lo, hi = 1e-6, 1e6
                for _ in range(50):
                    mid = 0.5 * (lo + hi)
                    alloc = np.minimum(cap, np.maximum(1, np.round(mid * weights).astype(np.int64)))
                    if alloc.sum() < n_du_target:
                        lo = mid
                    else:
                        hi = mid
                alloc = np.minimum(cap, np.maximum(1, np.round(hi * weights).astype(np.int64)))
                diff = int(alloc.sum() - n_du_target)
                if diff > 0:
                    for r in np.argsort(-alloc):
                        if diff <= 0: break
                        if alloc[r] > 1:
                            alloc[r] -= 1; diff -= 1
                elif diff < 0:
                    for r in np.argsort(-(cap - alloc)):
                        if diff >= 0: break
                        if alloc[r] < cap[r]:
                            alloc[r] += 1; diff += 1

                du_idx = []
                for rank, cls in enumerate(freq_order):
                    du_idx.extend(rem_by_cls[cls][:alloc[rank]].tolist())
                xu, yu = x_tr[du_idx], y_tr[du_idx]
                real_ir = float(alloc.max()) / max(1.0, float(alloc.min()))
                counts = np.bincount(np.concatenate([yl, yu]), minlength=c)

                mic5 = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c), seed=0)
                gctx = v3.build_shared_graph(xl, yl, xu, k, c, mic5, dev)
                for res in eval_stress_configs(gctx, yu, k, c, counts):
                    rows.append({
                        "track": "ir_sweep", "setting": pname, "seed": rseed,
                        "level": ir, "true_level": round(real_ir, 2),
                        "n_valid_anchors": int((gctx["n_lab"] >= 3).sum()),
                        **res,
                    })
            print(f"  IR {pname:17s} IR={ir:3d} ({time.time()-t0:5.1f}s)", flush=True)

    # 2) Split-ratio stress (exact Suite 4 RNG for 4 Fig 2b configs + CUB low-label)
    cases = [
        ("in100", "BaCon", (0, 1, 2), [0.33, 1.0, 3.0, 9.0, 18.0]),
        ("c100ir100", "BaCon", (0, 1, 2), [0.33, 1.0, 3.0, 9.0, 18.0]),
        ("c100ir100", "SimGCD", (0, 1, 2), [0.33, 1.0, 3.0, 9.0, 18.0]),
        ("in100", "SelEx", (0, 1, 2), [0.33, 1.0, 3.0, 9.0, 18.0]),
        ("cub", "BaCon", (0, 1, 2), [9.0, 18.0]),
    ]
    print("=== SUITE 12A-2: Split-Ratio Stress (0.33/1/3/9/18x + CUB) ===", flush=True)
    for ds_k, host, seeds, ratios in cases:
        for seed in seeds:
            fp = hit[(ds_k, host, seed)][1]
            xl_all, yl_all, xu_all, yu_all, k, c, counts, *_ = s1mod.load_npz(fp)
            known_mask_du = yu_all < k
            for rat in ratios:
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
                    keep_l, move_u = [], []
                    for cls in range(k):
                        ci = np.where(yl_all == cls)[0]
                        if len(ci) > 0:
                            take = max(1, int(round(len(ci) * (2.0 / (1.0 + rat)))))
                            ch = set(rng.choice(ci, size=min(take, len(ci)), replace=False).tolist())
                            keep_l.extend(sorted(ch))
                            move_u.extend(sorted(set(ci.tolist()) - ch))
                    xl, yl = xl_all[keep_l], yl_all[keep_l]
                    xu = np.vstack([xu_all, xl_all[move_u]]) if move_u else xu_all
                    yu = np.concatenate([yu_all, yl_all[move_u]]) if move_u else yu_all

                true_r = float((yu < k).sum()) / max(1, len(yl))
                mic5 = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c), seed=0)
                gctx = v3.build_shared_graph(xl, yl, xu, k, c, mic5, dev)
                for res in eval_stress_configs(gctx, yu, k, c, counts):
                    rows.append({
                        "track": "split_ratio", "setting": f"{ds_k}_{host}", "seed": seed,
                        "level": rat, "true_level": round(true_r, 3),
                        "n_valid_anchors": int((gctx["n_lab"] >= 3).sum()),
                        **res,
                    })
        print(f"  Ratio {ds_k:9s} {host:6s} done ({time.time()-t0:5.1f}s)", flush=True)

    with open(OUT_STRESS, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"[DONE SUITE 12A] {OUT_STRESS} ({len(rows)} rows, {time.time()-t0:.1f}s)", flush=True)


def run_part_b(jobs_all, dev: str):
    TARGET_DS = ("in100", "c100ir100", "cub")
    TARGET_HOSTS = ("SimGCD", "RLCD")
    jobs = [j for j in jobs_all if j[0] in TARGET_DS and j[1] in TARGET_HOSTS and j[2] in (0, 1, 2)]
    print(f"\n=== SUITE 12B: Held-Out Sensitivity on {len(jobs)} SimGCD & RLCD runs (dev={dev}) ===", flush=True)

    SWEEPS = [
        ("MICRO", [3, 5, 7, 10]),
        ("k_factor", [1.5, 2.0, 2.5, 3.0, 4.0]),
        ("m_div", [2.0, 3.0, 4.0, 6.0]),
        ("floor", [1.2, 1.5, 2.0, 3.0]),
        ("s_coef", [0.0, 1.0, 2.0, 3.0]),
        ("offset", [0.0, 5.0, 10.0]),
    ]
    DEFAULTS = {"MICRO": 5, "k_factor": 2.5, "m_div": 4.0, "floor": 1.5, "s_coef": 2.0, "offset": 5.0}
    sens_fields = ["set", "host", "seed", "run", "split", "param", "value", "is_default"] + v3.METRIC_COLS
    sens_rows = []

    t_all = time.time()
    for ds, host, seed, rn, npz_path in jobs:
        t0 = time.time()
        xl, yl, xu, yu, k, c, counts, has_test, xt, yt, _, _ = s1mod.load_npz(npz_path)
        buckets: dict[tuple[str, str, float], list[dict]] = {}

        for cs in (0, 1, 2):
            mic_cache = {m_val: ev.run_greedy_kmeans_gpu(xu, min(len(xu), int(m_val * c)), seed=cs) for m_val in (3, 5, 7, 10)}
            gctx_def = s11mod.build_graph_param(xl, yl, xu, k, c, mic_cache[5], dev, k_factor=2.5, m_div=4.0)
            p1_def = v3._merge_generic(gctx_def, room_arr=None, mode="mng")

            for pname, vals in SWEEPS:
                for val in vals:
                    if pname == "MICRO":
                        gctx = gctx_def if val == 5 else s11mod.build_graph_param(xl, yl, xu, k, c, mic_cache[val], dev, 2.5, 4.0)
                        pred, cent = s11mod.run_mng_param(gctx, 1.5, 2.0, 5.0)
                    elif pname == "k_factor":
                        gctx = gctx_def if val == 2.5 else s11mod.build_graph_param(xl, yl, xu, k, c, mic_cache[5], dev, val, 4.0)
                        pred, cent = s11mod.run_mng_param(gctx, 1.5, 2.0, 5.0)
                    elif pname == "m_div":
                        gctx = gctx_def if val == 4.0 else s11mod.build_graph_param(xl, yl, xu, k, c, mic_cache[5], dev, 2.5, val)
                        pred, cent = s11mod.run_mng_param(gctx, 1.5, 2.0, 5.0)
                    else:
                        fl = val if pname == "floor" else 1.5
                        sc = val if pname == "s_coef" else 2.0
                        of = val if pname == "offset" else 5.0
                        rm = s11mod.compute_room_param(p1_def["pred"], gctx_def["n_lab"], k, floor=fl, s_coef=sc, offset=of)
                        if rm is None:
                            pred, cent = p1_def["pred"], p1_def["centres"]
                        else:
                            p2 = v3._merge_generic(gctx_def, room_arr=rm, mode="mng")
                            pred, cent = p2["pred"], p2["centres"]

                    buckets.setdefault(("D_U", pname, val), []).append(v3.eval_all_metrics(yu, pred, k, c, counts))
                    if has_test:
                        p_ind = s1mod.assign_inductive(xt, cent)
                        buckets.setdefault(("Test_ind", pname, val), []).append(v3.eval_all_metrics(yt, p_ind, k, c, counts))

        for (sp, pname, val), items in sorted(buckets.items()):
            sens_rows.append({
                "set": ds, "host": host, "seed": seed, "run": rn, "split": sp,
                "param": pname, "value": val, "is_default": int(abs(val - DEFAULTS[pname]) < 1e-9),
                **s11mod._avg(items),
            })
        print(f"[SENS-HO {time.time()-t0:5.1f}s] {ds:9s} {host:6s} s{seed} done ({len(buckets)} entries)", flush=True)
        gc.collect()

    with open(OUT_SENS_HO, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=sens_fields)
        wr.writeheader()
        wr.writerows(sens_rows)
    print(f"[DONE SUITE 12B] {OUT_SENS_HO} ({len(sens_rows)} rows, {time.time()-t_all:.1f}s)", flush=True)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    jobs_all, hit = s1mod.discover_all_runs()
    run_part_a(hit, dev)
    run_part_b(jobs_all, dev)


if __name__ == "__main__":
    main()
