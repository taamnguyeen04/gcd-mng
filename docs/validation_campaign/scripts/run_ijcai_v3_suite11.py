"""Suite 11 (Phase 5 B2): Sensitivity & Estimated Class Count (C_hat/C) using locked MNG-2p-s.

Evaluates on BaCon (IN100, C100, CUB, 3 seeds 0/1/2, both D_U and strictly inductive Test_ind):
  1. Sensitivity (suite11a_sensitivity.csv): One-at-a-time around locked defaults
     (MICRO=5, k_factor=2.5, m_div=4, floor=1.5, s_coef=2.0, offset=5.0):
       - MICRO    in {3, 5, 7, 10}
       - k_factor in {1.5, 2.0, 2.5, 3.0, 4.0}
       - m_div    in {2, 3, 4, 6}
       - floor    in {1.2, 1.5, 2.0, 3.0}
       - s_coef   in {0.0, 1.0, 2.0, 3.0}
       - offset   in {0.0, 5.0, 10.0}
  2. Unknown C_hat/C (suite11b_chat_sweep.csv): C_hat = round(ratio * C) for ratio in {0.8, 0.9, 1.0, 1.1, 1.2}:
       Methods: k-means, SSKM, CW-5C, GANC (noR), GANC+R, MNG-, MNG-2p-s.
       (Shared 5*C_hat micro-prototypes & mutual k-NN graph W for all 5C methods at each C_hat.)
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
from sowf_a6000 import ebward_plugin as ebp, eval_suite as ev
if _prev_cvd is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _prev_cvd

PACK_V3 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v3")
OUT_SENS = PACK_V3 / "suite11a_sensitivity.csv"
OUT_CHAT = PACK_V3 / "suite11b_chat_sweep.csv"

TARGET_DS = ("in100", "c100ir100", "cub")


def build_graph_param(xl, yl, xu, k_known: int, c_eff: int, micro: np.ndarray, dev: str, k_factor: float = 2.5, m_div: float = 4.0):
    xl = g._l2(np.asarray(xl, np.float32))
    xu = g._l2(np.asarray(xu, np.float32))
    yl = np.asarray(yl, np.int64)
    n = len(xu)
    kk = max(4, int(round(k_factor * np.sqrt(n / max(c_eff, 1)))))
    m_min = max(g.M_MIN, int(round(kk / m_div)))
    xa = np.vstack([xl, xu])
    idx = g._nearest(xa, kk, dev)
    mic = np.unique(micro, return_inverse=True)[1].reshape(-1)
    lab = np.concatenate([yl, k_known + mic])
    m = k_known + int(mic.max()) + 1
    w = g._micro_links(idx, lab, m)
    size = np.bincount(lab, minlength=m)
    total = np.zeros((m, xu.shape[1]), dtype=np.float64)
    np.add.at(total, lab, xa)
    n_lab = np.bincount(yl, minlength=k_known).astype(np.float64)
    return {
        "xl": xl, "yl": yl, "xu": xu, "xa": xa, "mic": mic, "lab": lab,
        "k_known": k_known, "c": c_eff, "kk": kk, "m_min": m_min, "m": m,
        "w": w, "size": size, "total": total, "n_lab": n_lab, "idx": idx,
    }


def compute_room_param(pred1: np.ndarray, n_lab: np.ndarray, k_known: int, floor: float = 1.5, s_coef: float = 2.0, offset: float = 5.0):
    valid = [a for a in range(k_known) if n_lab[a] >= 3]
    if len(valid) < 5:
        return None
    r_vals = np.array([max(float((pred1 == a).sum()), 0.5) / float(n_lab[a]) for a in valid], dtype=np.float64)
    r_hat = max(0.1, float(np.median(r_vals)))
    log_r = np.log(r_vals)
    s_disp = 1.4826 * float(np.median(np.abs(log_r - np.median(log_r))))
    mult = max(floor, float(np.exp(s_coef * s_disp)))
    return r_hat * n_lab * mult + offset


def run_mng_param(gctx, floor: float = 1.5, s_coef: float = 2.0, offset: float = 5.0):
    p1 = v3._merge_generic(gctx, room_arr=None, mode="mng")
    room_arr = compute_room_param(p1["pred"], gctx["n_lab"], gctx["k_known"], floor=floor, s_coef=s_coef, offset=offset)
    if room_arr is None:
        return p1["pred"], p1["centres"]
    p2 = v3._merge_generic(gctx, room_arr=room_arr, mode="mng")
    return p2["pred"], p2["centres"]


def _avg(items: list[dict[str, float]]) -> dict[str, float]:
    return {col: round(float(np.mean([it[col] for it in items])), 4) for col in v3.METRIC_COLS}


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    jobs_all, _ = s1mod.discover_all_runs()
    jobs = [j for j in jobs_all if j[0] in TARGET_DS and j[1] == "BaCon" and j[2] in (0, 1, 2)]
    print(f"Suite 11 on {len(jobs)} BaCon runs (IN100/C100/CUB x 3 seeds, dev={dev})", flush=True)

    # =========================================================================
    # PART 1: SENSITIVITY (ONE-AT-A-TIME AROUND LOCKED DEFAULTS)
    # =========================================================================
    SWEEPS = [
        ("MICRO", [3, 5, 7, 10]),
        ("k_factor", [1.5, 2.0, 2.5, 3.0, 4.0]),
        ("m_div", [2.0, 3.0, 4.0, 6.0]),
        ("floor", [1.2, 1.5, 2.0, 3.0]),
        ("s_coef", [0.0, 1.0, 2.0, 3.0]),
        ("offset", [0.0, 5.0, 10.0]),
    ]
    sens_fields = ["set", "host", "seed", "run", "split", "param", "value", "is_default"] + v3.METRIC_COLS
    sens_rows = []

    DEFAULTS = {"MICRO": 5, "k_factor": 2.5, "m_div": 4.0, "floor": 1.5, "s_coef": 2.0, "offset": 5.0}

    for ds, host, seed, rn, npz_path in jobs:
        t0 = time.time()
        xl, yl, xu, yu, k, c, counts, has_test, xt, yt, _, _ = s1mod.load_npz(npz_path)
        buckets: dict[tuple[str, str, float], list[dict]] = {}

        for cs in (0, 1, 2):
            # Cache micro-prototypes per MICRO value and default graph
            mic_cache = {m_val: ev.run_greedy_kmeans_gpu(xu, min(len(xu), int(m_val * c)), seed=cs) for m_val in (3, 5, 7, 10)}
            gctx_def = build_graph_param(xl, yl, xu, k, c, mic_cache[5], dev, k_factor=2.5, m_div=4.0)
            p1_def = v3._merge_generic(gctx_def, room_arr=None, mode="mng")

            for pname, vals in SWEEPS:
                for val in vals:
                    if pname == "MICRO":
                        gctx = gctx_def if val == 5 else build_graph_param(xl, yl, xu, k, c, mic_cache[val], dev, 2.5, 4.0)
                        pred, cent = run_mng_param(gctx, 1.5, 2.0, 5.0)
                    elif pname == "k_factor":
                        gctx = gctx_def if val == 2.5 else build_graph_param(xl, yl, xu, k, c, mic_cache[5], dev, val, 4.0)
                        pred, cent = run_mng_param(gctx, 1.5, 2.0, 5.0)
                    elif pname == "m_div":
                        gctx = gctx_def if val == 4.0 else build_graph_param(xl, yl, xu, k, c, mic_cache[5], dev, 2.5, val)
                        pred, cent = run_mng_param(gctx, 1.5, 2.0, 5.0)
                    else:
                        # Reuse p1_def & gctx_def directly!
                        fl = val if pname == "floor" else 1.5
                        sc = val if pname == "s_coef" else 2.0
                        of = val if pname == "offset" else 5.0
                        rm = compute_room_param(p1_def["pred"], gctx_def["n_lab"], k, floor=fl, s_coef=sc, offset=of)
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
                **_avg(items),
            })
        print(f"[SENS {time.time()-t0:5.1f}s] {ds:9s} s{seed} done ({len(buckets)} entries)", flush=True)
        gc.collect()

    with open(OUT_SENS, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=sens_fields)
        wr.writeheader()
        wr.writerows(sens_rows)
    print(f"[DONE SUITE 11A] {OUT_SENS} ({len(sens_rows)} rows)", flush=True)

    # =========================================================================
    # PART 2: ESTIMATED CLASS COUNT C_hat / C in {0.8, 0.9, 1.0, 1.1, 1.2}
    # =========================================================================
    chat_fields = ["set", "host", "seed", "run", "split", "c_ratio", "c_hat", "method"] + v3.METRIC_COLS
    chat_rows = []
    C_RATIOS = [0.8, 0.9, 1.0, 1.1, 1.2]

    for ds, host, seed, rn, npz_path in jobs:
        t0 = time.time()
        xl, yl, xu, yu, k, c, counts, has_test, xt, yt, _, _ = s1mod.load_npz(npz_path)
        buckets_c: dict[tuple[str, float, int, str], list[dict]] = {}

        for cr in C_RATIOS:
            c_hat = max(k + 1, int(round(cr * c)))
            for cs in (0, 1, 2):
                # 1) k-means
                p_km = ev.run_greedy_kmeans_gpu(xu, c_hat, seed=cs)
                c_km = s1mod.group_centres(xu, p_km, c_hat)
                # 2) SSKM
                p_ss = ev.run_sskm_gpu(xu, xl, yl, c_hat, k, seed=cs)
                c_ss = s1mod.group_centres(xu, p_ss, c_hat)
                # 3) Shared 5*c_hat micros & graph W
                mic = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c_hat), seed=cs)
                p_cw5 = ebp.eb_ward_merge(xu, c_hat, xl=xl, yl=yl, fine_labels=mic, mode="cap_ward")["pred"]
                c_cw5 = s1mod.group_centres(xu, p_cw5, c_hat)

                gctx = build_graph_param(xl, yl, xu, k, c_hat, mic, dev, 2.5, 4.0)
                r_mng = v3.run_mng_twopass_s(gctx, use_dispersion_s=True, clip_upper=None, merge_mode="mng")
                room_s = r_mng["room_arr"]
                r_ganc_nr = v3._merge_generic(gctx, room_arr=None, mode="ganc")
                r_ganc_r = v3._merge_generic(gctx, room_arr=room_s, mode="ganc")

                for meth, pred, cent in (
                    ("k-means", p_km, c_km),
                    ("SSKM", p_ss, c_ss),
                    ("CW-5C", p_cw5, c_cw5),
                    ("GANC", r_ganc_nr["pred"], r_ganc_nr["centres"]),
                    ("GANC+R", r_ganc_r["pred"], r_ganc_r["centres"]),
                    ("MNG-", r_mng["p1_pred"], r_mng["p1_centres"]),
                    ("MNG-2p-s", r_mng["pred"], r_mng["centres"]),
                ):
                    buckets_c.setdefault(("D_U", cr, c_hat, meth), []).append(v3.eval_all_metrics(yu, pred, k, c, counts))
                    if has_test:
                        p_ind = s1mod.assign_inductive(xt, cent)
                        buckets_c.setdefault(("Test_ind", cr, c_hat, meth), []).append(v3.eval_all_metrics(yt, p_ind, k, c, counts))

        for (sp, cr, c_hat, meth), items in sorted(buckets_c.items()):
            chat_rows.append({
                "set": ds, "host": host, "seed": seed, "run": rn, "split": sp,
                "c_ratio": cr, "c_hat": c_hat, "method": meth,
                **_avg(items),
            })
        print(f"[CHAT {time.time()-t0:5.1f}s] {ds:9s} s{seed} done ({len(buckets_c)} entries)", flush=True)
        gc.collect()

    with open(OUT_CHAT, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=chat_fields)
        wr.writeheader()
        wr.writerows(chat_rows)
    print(f"[DONE SUITE 11B] {OUT_CHAT} ({len(chat_rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
