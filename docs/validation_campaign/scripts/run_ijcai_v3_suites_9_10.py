"""IJCAI-27 v3 Supplementary Suites 9 & 10 (GPU-accelerated, ZERO edits to mng_group.py or suites 1-8).

  - Suite 9 (suite9_self_room.csv):
      On the 78 main trained runs (exact 24 D_U rows & 20 Test_ind rows):
      For each of GANC, GDL, Sparse-AvgLink, AvgLink-5C, GCA-Agg:
        Pass 1 = run that rule with room_arr=None -> pred1
        Estimate (r_hat, s_disp, mult, R_a) from pred1 via locked v3.compute_room_from_pass1
        Pass 2 = run that same rule with its own self-estimated R_a (or None if |A_val| < 5).
      Also includes MNG-2p-s (already self-estimated) reused verbatim from suite1_main_98runs.csv.

  - Suite 10 (suite10_mng_room50.csv):
      On the same 78 main trained runs (exact 24 D_U rows & 20 Test_ind rows):
      MNG with fixed 50/50 room (1.5 * n_lab + 5) on D_U & Test_ind, completing the exact
      4-room matched matrix (no_room, 50/50 1.5x, 2p-1.5x, 2p-s) for MNG vs AvgLink-5C
      across all 4 hosts (BaCon, SimGCD, SelEx, RLCD).
"""
from __future__ import annotations

import argparse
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
import run_part_b_revision as pb
from sowf_a6000 import eval_suite as ev
if _prev_cvd is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _prev_cvd

PACK_V3 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v3")
SUITE1_CSV = PACK_V3 / "suite1_main_98runs.csv"
SUITE9_CSV = PACK_V3 / "suite9_self_room.csv"
SUITE10_CSV = PACK_V3 / "suite10_mng_room50.csv"

MAIN_DS = {"in100", "c100ir100", "herb", "cars", "air", "cub"}
MAIN_HOSTS = {"BaCon", "SimGCD", "SelEx", "RLCD", "RLCD, 200 epochs"}

S9_FIELDS = ["set", "host", "seed", "run", "split", "rule", "method", "source"] + v3.METRIC_COLS + ["r_hat", "s_disp", "mult", "fb_minus"]
S10_FIELDS = ["set", "host", "seed", "run", "split", "method"] + v3.METRIC_COLS


def _avg_bucket(items: list[dict[str, float]], cols: list[str]) -> dict[str, float]:
    out = {}
    for col in cols:
        vals = [it[col] for it in items if col in it and np.isfinite(it[col])]
        out[col] = round(float(np.mean(vals)), 4) if vals else ""
    return out


def run_rule(rule: str, xl, yl, xu, k, c, mic_du, gctx, dev: str, room_arr):
    if rule == "GANC":
        r = v3._merge_generic(gctx, room_arr=room_arr, mode="ganc")
        return r["pred"], r["centres"]
    elif rule == "Sparse-AvgLink":
        r = v3._merge_generic(gctx, room_arr=room_arr, mode="sparse_avglink")
        return r["pred"], r["centres"]
    elif rule == "GDL":
        r = v3.run_gdl_5c(xl, yl, xu, k, c, mic_du, dev, room_arr=room_arr, m_min=gctx["m_min"])
        return r["pred"], r["centres"]
    elif rule == "AvgLink-5C":
        return pb.anchored_avg_linkage(xl, yl, xu, k, c, mic_du, room_arr, gctx["m_min"])
    elif rule == "GCA-Agg":
        r = v3.run_gca_agg_5c(xl, yl, xu, k, c, mic_du, dev, room_arr=room_arr, m_min=gctx["m_min"])
        return r["pred"], r["centres"]
    raise ValueError(rule)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    jobs_all, _ = s1mod.discover_all_runs()
    jobs = [
        j for j in jobs_all
        if j[0] in MAIN_DS and j[1] in MAIN_HOSTS and not (j[0] != "herb" and j[1] == "RLCD, 200 epochs")
    ]
    print(f"Device: {dev} | Main trained jobs (24 D_U / 20 Test_ind rows): {len(jobs)}", flush=True)

    # Load MNG-2p-s rows from Suite 1 for Suite 9 reference
    with open(SUITE1_CSV, newline="", encoding="utf-8-sig") as f:
        s1_rows = list(csv.DictReader(f))
    mng_ref_by_run: dict[str, list[dict]] = {}
    for r in s1_rows:
        if r["split"] in ("D_U", "Test_ind") and r["method"] == "MNG-2p-s":
            rec = {
                "set": r["set"], "host": r["host"], "seed": r["seed"], "run": r["run"],
                "split": r["split"], "rule": "MNG", "method": "MNG-2p-s", "source": "suite1_reused",
                "r_hat": r.get("r_hat", ""), "s_disp": r.get("s_disp", ""),
                "mult": r.get("mult", ""), "fb_minus": "0.0" if r.get("r_hat", "") != "" else "",
            }
            for col in v3.METRIC_COLS:
                rec[col] = r[col]
            mng_ref_by_run.setdefault(r["run"], []).append(rec)

    s9_rows, s9_done = [], set()
    if args.resume and SUITE9_CSV.is_file():
        with open(SUITE9_CSV, newline="", encoding="utf-8-sig") as f:
            s9_rows = list(csv.DictReader(f))
        s9_done = {r["run"] for r in s9_rows if r.get("source") == "suite9_new"}

    s10_rows, s10_done = [], set()
    if args.resume and SUITE10_CSV.is_file():
        with open(SUITE10_CSV, newline="", encoding="utf-8-sig") as f:
            s10_rows = list(csv.DictReader(f))
        s10_done = {r["run"] for r in s10_rows}

    todo = [j for j in jobs if (j[3] not in s9_done) or (j[3] not in s10_done)]
    if args.limit > 0:
        todo = todo[:args.limit]
    print(f"=== SUITES 9 & 10: {len(jobs)} runs total, {len(todo)} todo ===", flush=True)

    RULES_S9 = [
        ("GANC", "GANC-5C-selfR"),
        ("GDL", "GDL-5C-selfR"),
        ("Sparse-AvgLink", "Sparse-AvgLink-5C-selfR"),
        ("AvgLink-5C", "AvgLink-5C-selfR"),
        ("GCA-Agg", "GCA-Agg-5C-selfR"),
    ]

    for ds, host, seed, rn, npz_path in todo:
        t0 = time.time()
        need_s9 = rn not in s9_done
        need_s10 = rn not in s10_done
        xl, yl, xu, yu, k, c, counts, has_test, xt, yt, _, _ = s1mod.load_npz(npz_path)
        n_lab = np.bincount(yl, minlength=k).astype(np.float64)
        room_50 = g.ROOM[0] * n_lab + g.ROOM[1]

        b9: dict[tuple[str, str, str], list[dict]] = {}
        b10: dict[str, list[dict]] = {}

        for cs in (0, 1, 2):
            mic_du = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c), seed=cs)
            gctx = v3.build_shared_graph(xl, yl, xu, k, c, mic_du, dev)

            if need_s10:
                r_m50 = v3._merge_generic(gctx, room_arr=room_50, mode="mng")
                b10.setdefault("D_U", []).append(v3.eval_all_metrics(yu, r_m50["pred"], k, c, counts))
                if has_test:
                    p_ind = s1mod.assign_inductive(xt, r_m50["centres"])
                    b10.setdefault("Test_ind", []).append(v3.eval_all_metrics(yt, p_ind, k, c, counts))

            if need_s9:
                for rule, meth in RULES_S9:
                    # Pass 1 of THIS rule (no room)
                    pred1, cent1 = run_rule(rule, xl, yl, xu, k, c, mic_du, gctx, dev, room_arr=None)
                    room_self, r_hat, s_disp, mult, fb = v3.compute_room_from_pass1(
                        pred1, n_lab, k, use_dispersion_s=True, clip_upper=None
                    )
                    if fb or room_self is None:
                        pred2, cent2 = pred1, cent1
                    else:
                        pred2, cent2 = run_rule(rule, xl, yl, xu, k, c, mic_du, gctx, dev, room_arr=room_self)
                    meta = {"r_hat": r_hat, "s_disp": s_disp, "mult": mult, "fb_minus": float(fb)}
                    b9.setdefault(("D_U", rule, meth), []).append({**v3.eval_all_metrics(yu, pred2, k, c, counts), **meta})
                    if has_test:
                        p_ind = s1mod.assign_inductive(xt, cent2)
                        b9.setdefault(("Test_ind", rule, meth), []).append({**v3.eval_all_metrics(yt, p_ind, k, c, counts), **meta})

        if need_s9:
            s9_rows = [r for r in s9_rows if r["run"] != rn]
            s9_rows.extend(mng_ref_by_run.get(rn, []))
            for (sp, rule, meth), items in sorted(b9.items()):
                rec = {
                    "set": ds, "host": host, "seed": seed, "run": rn,
                    "split": sp, "rule": rule, "method": meth, "source": "suite9_new",
                    **_avg_bucket(items, v3.METRIC_COLS + ["r_hat", "s_disp", "mult", "fb_minus"]),
                }
                s9_rows.append(rec)
            with open(SUITE9_CSV, "w", newline="", encoding="utf-8-sig") as f:
                wr = csv.DictWriter(f, fieldnames=S9_FIELDS)
                wr.writeheader()
                wr.writerows(s9_rows)

        if need_s10:
            s10_rows = [r for r in s10_rows if r["run"] != rn]
            for sp, items in sorted(b10.items()):
                rec = {
                    "set": ds, "host": host, "seed": seed, "run": rn,
                    "split": sp, "method": "MNG-50",
                    **_avg_bucket(items, v3.METRIC_COLS),
                }
                s10_rows.append(rec)
            with open(SUITE10_CSV, "w", newline="", encoding="utf-8-sig") as f:
                wr = csv.DictWriter(f, fieldnames=S10_FIELDS)
                wr.writeheader()
                wr.writerows(s10_rows)

        ga = _avg_bucket(b9[("D_U", "GANC", "GANC-5C-selfR")], ["All"])["All"] if need_s9 else 0.0
        gd = _avg_bucket(b9[("D_U", "GDL", "GDL-5C-selfR")], ["All"])["All"] if need_s9 else 0.0
        al = _avg_bucket(b9[("D_U", "AvgLink-5C", "AvgLink-5C-selfR")], ["All"])["All"] if need_s9 else 0.0
        m50 = _avg_bucket(b10["D_U"], ["All"])["All"] if need_s10 else 0.0
        print(f"[{time.time()-t0:5.1f}s] {ds:9s} {host:18s} s{seed} | selfR(GANC={ga:5.2f} GDL={gd:5.2f} Avg={al:5.2f}) | MNG50={m50:5.2f}", flush=True)
        gc.collect()

    print(f"[DONE SUITE 9 ] {SUITE9_CSV} ({len(s9_rows)} rows)", flush=True)
    print(f"[DONE SUITE 10] {SUITE10_CSV} ({len(s10_rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
