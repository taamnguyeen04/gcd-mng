"""IJCAI-27 v3 Supplementary Zero-Training Suites 6, 7, 8 (GPU-accelerated, ZERO edits to mng_group.py or suites 1-5).

  - Suite 6 (suite6_room_plugin.csv):
      105 runs x (D_U, Test_ind) x 6 merge rules (MNG, GANC, GDL, Sparse-AvgLink, AvgLink-5C, GCA-Agg)
      x 2 room modes (no_room vs shared MNG-2p-s Pass-1 room R_a).
      Reuses exact Suite 1 rows where identical (MNG-, MNG-2p-s, GCA-Agg-5C, GCA-Agg-5C+R,
      GANC-5C, GDL-5C, Sparse-AvgLink-5C, AvgLink-5C-s) and computes the 4 missing no-room rules
      (GANC-5C-noR, GDL-5C-noR, Sparse-AvgLink-5C-noR, AvgLink-5C-noR) on the exact same
      5C micro-prototypes, locked Known anchors, graph W, and seeds (0, 1, 2).

  - Suite 7 (suite7_table4_dino_trans.csv):
      Complete Table 4 Transductive Test (Test_trans) baselines for all DINO ViT-B/16 runs
      (plus IN100/C100 BaCon & RLCD for completeness):
      CW-2C, CW-5C, SSKM, GDL-5C, GDL-5C-noR, GCA-Agg-5C, GCA-Agg-5C+R
      (complementing HEAD, k-means, FINCH, AvgLink-5C-s, Sparse-AvgLink-5C, GANC-5C,
       MNG-, MNG-2p-orig, MNG-2p-s already in suite1_main_98runs.csv).

  - Suite 8 (suite8_avglink_old_room.csv):
      105 runs x (D_U, Test_ind) for AvgLink-5C with old 1.5x room definitions:
        * AvgLink-5C-50   : fixed 50/50 room (1.5 * n_lab + 5, exact paper_pack_v2 definition)
        * AvgLink-5C-2p15 : two-pass 1.5x room without s (1.5 * clip(r_hat, 0.1, 10) * n_lab + 5,
                            exact MNG-2p-orig room).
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
from sowf_a6000 import ebward_plugin as ebp, eval_suite as ev
if _prev_cvd is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _prev_cvd

PACK_V3 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v3")
SUITE1_CSV = PACK_V3 / "suite1_main_98runs.csv"
SUITE6_CSV = PACK_V3 / "suite6_room_plugin.csv"
SUITE7_CSV = PACK_V3 / "suite7_table4_dino_trans.csv"
SUITE8_CSV = PACK_V3 / "suite8_avglink_old_room.csv"

S6_FIELDS = ["set", "host", "seed", "run", "split", "rule", "room_mode", "method", "source"] + v3.METRIC_COLS
S7_FIELDS = ["set", "host", "seed", "run", "split", "method"] + v3.METRIC_COLS
S8_FIELDS = ["set", "host", "seed", "run", "split", "method"] + v3.METRIC_COLS

# Exact mapping of Suite 1 methods reused verbatim in Suite 6
REUSE_MAP = {
    "MNG-": ("MNG", "no_room"),
    "MNG-2p-s": ("MNG", "room_mng2ps"),
    "GANC-5C": ("GANC", "room_mng2ps"),
    "GDL-5C": ("GDL", "room_mng2ps"),
    "Sparse-AvgLink-5C": ("Sparse-AvgLink", "room_mng2ps"),
    "AvgLink-5C-s": ("AvgLink-5C", "room_mng2ps"),
    "GCA-Agg-5C": ("GCA-Agg", "no_room"),
    "GCA-Agg-5C+R": ("GCA-Agg", "room_mng2ps"),
}


def _avg_bucket(items: list[dict[str, float]]) -> dict[str, float]:
    return {col: round(float(np.mean([it[col] for it in items])), 4) for col in v3.METRIC_COLS}


def run_suites_6_and_8(jobs, dev: str, resume: bool, limit: int = 0):
    # Load Suite 1 rows to reuse for Suite 6 (exact D_U & Test_ind rows)
    with open(SUITE1_CSV, newline="", encoding="utf-8-sig") as f:
        s1_rows = list(csv.DictReader(f))
    reused_by_run: dict[str, list[dict]] = {}
    for r in s1_rows:
        if r["split"] in ("D_U", "Test_ind") and r["method"] in REUSE_MAP:
            rule, rmode = REUSE_MAP[r["method"]]
            rec = {
                "set": r["set"], "host": r["host"], "seed": r["seed"], "run": r["run"],
                "split": r["split"], "rule": rule, "room_mode": rmode,
                "method": r["method"], "source": "suite1_reused",
            }
            for col in v3.METRIC_COLS:
                rec[col] = r[col]
            reused_by_run.setdefault(r["run"], []).append(rec)

    s6_rows, s6_done = [], set()
    if resume and SUITE6_CSV.is_file():
        with open(SUITE6_CSV, newline="", encoding="utf-8-sig") as f:
            s6_rows = list(csv.DictReader(f))
        # A run is complete in s6 when it has newly computed no_room rows
        s6_done = {r["run"] for r in s6_rows if r.get("source") == "suite6_new"}

    s8_rows, s8_done = [], set()
    if resume and SUITE8_CSV.is_file():
        with open(SUITE8_CSV, newline="", encoding="utf-8-sig") as f:
            s8_rows = list(csv.DictReader(f))
        s8_done = {r["run"] for r in s8_rows}

    todo = [j for j in jobs if (j[3] not in s6_done) or (j[3] not in s8_done)]
    if limit > 0:
        todo = todo[:limit]
    print(f"\n=== SUITES 6 & 8: {len(jobs)} total runs, {len(todo)} todo (dev={dev}) ===", flush=True)

    for ds, host, seed, rn, npz_path in todo:
        t0 = time.time()
        need_s6 = rn not in s6_done
        need_s8 = rn not in s8_done
        xl, yl, xu, yu, k, c, counts, has_test, xt, yt, _, _ = s1mod.load_npz(npz_path)

        b6: dict[tuple[str, str, str, str], list[dict]] = {}
        b8: dict[tuple[str, str], list[dict]] = {}
        n_lab = np.bincount(yl, minlength=k).astype(np.float64)
        room_50 = g.ROOM[0] * n_lab + g.ROOM[1]

        for cs in (0, 1, 2):
            mic_du = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c), seed=cs)
            gctx = v3.build_shared_graph(xl, yl, xu, k, c, mic_du, dev)

            if need_s6:
                r_ganc_nr = v3._merge_generic(gctx, room_arr=None, mode="ganc")
                r_spal_nr = v3._merge_generic(gctx, room_arr=None, mode="sparse_avglink")
                r_gdl_nr = v3.run_gdl_5c(xl, yl, xu, k, c, mic_du, dev, room_arr=None, m_min=gctx["m_min"])
                p_al_nr, c_al_nr = pb.anchored_avg_linkage(xl, yl, xu, k, c, mic_du, None, gctx["m_min"])

                for rule, meth, pred, cent in (
                    ("GANC", "GANC-5C-noR", r_ganc_nr["pred"], r_ganc_nr["centres"]),
                    ("Sparse-AvgLink", "Sparse-AvgLink-5C-noR", r_spal_nr["pred"], r_spal_nr["centres"]),
                    ("GDL", "GDL-5C-noR", r_gdl_nr["pred"], r_gdl_nr["centres"]),
                    ("AvgLink-5C", "AvgLink-5C-noR", p_al_nr, c_al_nr),
                ):
                    b6.setdefault(("D_U", rule, "no_room", meth), []).append(
                        v3.eval_all_metrics(yu, pred, k, c, counts)
                    )
                    if has_test:
                        p_ind = s1mod.assign_inductive(xt, cent)
                        b6.setdefault(("Test_ind", rule, "no_room", meth), []).append(
                            v3.eval_all_metrics(yt, p_ind, k, c, counts)
                        )

            if need_s8:
                # 1) Fixed 50/50 1.5x room (exact paper_pack_v2 AvgLink-5C)
                p_al_50, c_al_50 = pb.anchored_avg_linkage(xl, yl, xu, k, c, mic_du, room_50, gctx["m_min"])
                # 2) Two-Pass 1.5x room without s (exact MNG-2p-orig room)
                p1_mng = v3._merge_generic(gctx, room_arr=None, mode="mng")
                room_2p15, _, _, _, _ = v3.compute_room_from_pass1(
                    p1_mng["pred"], n_lab, k, use_dispersion_s=False, clip_upper=10.0
                )
                p_al_2p15, c_al_2p15 = pb.anchored_avg_linkage(xl, yl, xu, k, c, mic_du, room_2p15, gctx["m_min"])

                for meth, pred, cent in (
                    ("AvgLink-5C-50", p_al_50, c_al_50),
                    ("AvgLink-5C-2p15", p_al_2p15, c_al_2p15),
                ):
                    b8.setdefault(("D_U", meth), []).append(v3.eval_all_metrics(yu, pred, k, c, counts))
                    if has_test:
                        p_ind = s1mod.assign_inductive(xt, cent)
                        b8.setdefault(("Test_ind", meth), []).append(v3.eval_all_metrics(yt, p_ind, k, c, counts))

        if need_s6:
            # Ensure reused Suite 1 rows for this run are included once
            s6_rows = [r for r in s6_rows if r["run"] != rn]
            s6_rows.extend(reused_by_run.get(rn, []))
            for (sp, rule, rmode, meth), items in sorted(b6.items()):
                rec = {
                    "set": ds, "host": host, "seed": seed, "run": rn,
                    "split": sp, "rule": rule, "room_mode": rmode,
                    "method": meth, "source": "suite6_new",
                    **_avg_bucket(items),
                }
                s6_rows.append(rec)
            with open(SUITE6_CSV, "w", newline="", encoding="utf-8-sig") as f:
                wr = csv.DictWriter(f, fieldnames=S6_FIELDS)
                wr.writeheader()
                wr.writerows(s6_rows)

        if need_s8:
            s8_rows = [r for r in s8_rows if r["run"] != rn]
            for (sp, meth), items in sorted(b8.items()):
                rec = {"set": ds, "host": host, "seed": seed, "run": rn, "split": sp, "method": meth, **_avg_bucket(items)}
                s8_rows.append(rec)
            with open(SUITE8_CSV, "w", newline="", encoding="utf-8-sig") as f:
                wr = csv.DictWriter(f, fieldnames=S8_FIELDS)
                wr.writeheader()
                wr.writerows(s8_rows)

        # Print compact progress line
        msg = [f"[{time.time()-t0:5.1f}s] {ds:9s} {host:24s} s{seed}"]
        if need_s6:
            ga_nr = _avg_bucket(b6[("D_U", "GANC", "no_room", "GANC-5C-noR")])["All"]
            gd_nr = _avg_bucket(b6[("D_U", "GDL", "no_room", "GDL-5C-noR")])["All"]
            sp_nr = _avg_bucket(b6[("D_U", "Sparse-AvgLink", "no_room", "Sparse-AvgLink-5C-noR")])["All"]
            al_nr = _avg_bucket(b6[("D_U", "AvgLink-5C", "no_room", "AvgLink-5C-noR")])["All"]
            msg.append(f"noR(GANC={ga_nr:5.2f} GDL={gd_nr:5.2f} SpA={sp_nr:5.2f} Avg={al_nr:5.2f})")
        if need_s8:
            a50 = _avg_bucket(b8[("D_U", "AvgLink-5C-50")])["All"]
            a15 = _avg_bucket(b8[("D_U", "AvgLink-5C-2p15")])["All"]
            msg.append(f"Avg50={a50:5.2f} Avg2p15={a15:5.2f}")
        print(" | ".join(msg), flush=True)
        gc.collect()

    print(f"[DONE SUITE 6] {SUITE6_CSV} ({len(s6_rows)} rows)", flush=True)
    print(f"[DONE SUITE 8] {SUITE8_CSV} ({len(s8_rows)} rows)", flush=True)


def run_suite7(jobs, dev: str, resume: bool, limit: int = 0):
    """Complete Table 4 Test_trans baselines on DINO ViT-B/16 (and IN100/C100 BaCon & RLCD)."""
    s7_rows, s7_done = [], set()
    if resume and SUITE7_CSV.is_file():
        with open(SUITE7_CSV, newline="", encoding="utf-8-sig") as f:
            s7_rows = list(csv.DictReader(f))
        s7_done = {r["run"] for r in s7_rows}

    t4_jobs = [
        j for j in jobs
        if ("DINO ViT-B/16" in j[1]) or (j[0] in ("in100", "c100ir100") and j[1] in ("BaCon", "RLCD"))
    ]
    todo = [j for j in t4_jobs if j[3] not in s7_done]
    if limit > 0:
        todo = todo[:limit]
    print(f"\n=== SUITE 7 (Table 4 Test_trans full baselines): {len(t4_jobs)} runs, {len(todo)} todo (dev={dev}) ===", flush=True)

    for ds, host, seed, rn, npz_path in todo:
        t0 = time.time()
        xl, yl, xu, yu, k, c, counts, has_test, xt, yt, _, _ = s1mod.load_npz(npz_path)
        if not has_test:
            continue
        b7: dict[str, list[dict]] = {}
        for cs in (0, 1, 2):
            # SSKM on Test_trans
            p_ss = ev.run_sskm_gpu(xt, xl, yl, c, k, seed=cs)
            b7.setdefault("SSKM", []).append(v3.eval_all_metrics(yt, p_ss, k, c, counts))

            # CW-2C on Test_trans
            two_te = ev.run_greedy_kmeans_gpu(xt, min(len(xt), 2 * c), seed=cs)
            p_cw2 = ebp.eb_ward_merge(xt, c, xl=xl, yl=yl, fine_labels=two_te, mode="cap_ward")["pred"]
            b7.setdefault("CW-2C", []).append(v3.eval_all_metrics(yt, p_cw2, k, c, counts))

            # Shared 5C micro-prototypes & Pass-1 MNG- room_s on Test_trans
            mic_te = ev.run_greedy_kmeans_gpu(xt, min(len(xt), g.MICRO * c), seed=cs)
            p_cw5 = ebp.eb_ward_merge(xt, c, xl=xl, yl=yl, fine_labels=mic_te, mode="cap_ward")["pred"]
            b7.setdefault("CW-5C", []).append(v3.eval_all_metrics(yt, p_cw5, k, c, counts))

            gctx_t = v3.build_shared_graph(xl, yl, xt, k, c, mic_te, dev)
            rt_s = v3.run_mng_twopass_s(gctx_t, use_dispersion_s=True, clip_upper=None, merge_mode="mng")
            room_t = rt_s["room_arr"]

            r_gdl = v3.run_gdl_5c(xl, yl, xt, k, c, mic_te, dev, room_arr=room_t, m_min=gctx_t["m_min"])
            b7.setdefault("GDL-5C", []).append(v3.eval_all_metrics(yt, r_gdl["pred"], k, c, counts))

            r_gdl_nr = v3.run_gdl_5c(xl, yl, xt, k, c, mic_te, dev, room_arr=None, m_min=gctx_t["m_min"])
            b7.setdefault("GDL-5C-noR", []).append(v3.eval_all_metrics(yt, r_gdl_nr["pred"], k, c, counts))

            r_gca = v3.run_gca_agg_5c(xl, yl, xt, k, c, mic_te, dev, room_arr=None, m_min=gctx_t["m_min"])
            b7.setdefault("GCA-Agg-5C", []).append(v3.eval_all_metrics(yt, r_gca["pred"], k, c, counts))

            r_gca_r = v3.run_gca_agg_5c(xl, yl, xt, k, c, mic_te, dev, room_arr=room_t, m_min=gctx_t["m_min"])
            b7.setdefault("GCA-Agg-5C+R", []).append(v3.eval_all_metrics(yt, r_gca_r["pred"], k, c, counts))

        for meth, items in sorted(b7.items()):
            s7_rows.append({
                "set": ds, "host": host, "seed": seed, "run": rn,
                "split": "Test_trans", "method": meth, **_avg_bucket(items),
            })
        with open(SUITE7_CSV, "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=S7_FIELDS)
            wr.writeheader()
            wr.writerows(s7_rows)

        s_ss = _avg_bucket(b7["SSKM"])["All"]
        s_cw5 = _avg_bucket(b7["CW-5C"])["All"]
        s_gdl = _avg_bucket(b7["GDL-5C"])["All"]
        s_gca = _avg_bucket(b7["GCA-Agg-5C"])["All"]
        s_gcar = _avg_bucket(b7["GCA-Agg-5C+R"])["All"]
        print(f"[{time.time()-t0:5.1f}s] {ds:9s} {host:34s} s{seed} | SSKM={s_ss:5.2f} CW5={s_cw5:5.2f} GDL={s_gdl:5.2f} GCA={s_gca:5.2f} GCA+R={s_gcar:5.2f}", flush=True)
        gc.collect()

    print(f"[DONE SUITE 7] {SUITE7_CSV} ({len(s7_rows)} rows)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="7,68", help="Comma-separated: 7, 68")
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {dev} | CUDA={torch.cuda.is_available()} | Output: {PACK_V3}", flush=True)
    jobs, _ = s1mod.discover_all_runs()
    print(f"Discovered {len(jobs)} total runs.", flush=True)
    want = {x.strip() for x in args.suites.split(",")}
    if "7" in want:
        run_suite7(jobs, dev, args.resume, args.limit)
    if "68" in want:
        run_suites_6_and_8(jobs, dev, args.resume, args.limit)


if __name__ == "__main__":
    main()
