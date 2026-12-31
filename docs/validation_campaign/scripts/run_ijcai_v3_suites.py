"""Master IJCAI-27 v3 Zero-Training Evaluation Suite (0 USD, local RTX 4050 + i7 CPU).

Executes 5 resumable suites into ket_qua_khong_train/paper_pack_v3/:
  --suites 1 : All 98 runs (65 plain + 6 Frozen DINOv2 + 27 RLCD + slow/ir50) across 13 methods:
               HEAD, k-means, SSKM, CW-2C, CW-5C, AvgLink-5C-s (FAIR), Sparse-AvgLink-5C (NEW),
               GANC-5C (NEW), FINCH, GCA (NEW), MNG-, MNG-2p-orig, MNG-2p-s (LOCKED DEFAULT).
               Evaluates D_U, strictly Inductive Test (ALL baselines fit on D_U!), Transductive Test,
               full Keep-Known (All_kp, Old_kp, New_kp), and room-overflow / pre-reassignment audits!
  --suites 2 : Unified Table 5 Leave-One-Out + Estimator Ablation under the SINGLE default protocol
               (Two-Pass with s on D_U and strictly Inductive Test) across all 3 plain hosts.
  --suites 3 : Fair E3 Controlled IR Sweep (IR 1..200, fixed common N_DU, balanced D_L) with
               AvgLink-5C-s (same room), Sparse-AvgLink-5C, GANC-5C, MNG-, MNG-2p-orig, MNG-2p-s.
  --suites 4 : Extended Split-Ratio Stress Test (0.33x..9x PLUS 18x / 5% lab + CUB 10% lab)
               with AvgLink-5C-s, Sparse-AvgLink-5C, GANC-5C, MNG-, MNG (50/50), MNG-2p-orig, MNG-2p-s.
  --suites 5 : Detailed Runtime & Peak RAM/VRAM Breakdown (Table 6) on CUB, C100, IN100, Herbarium 19.
"""
from __future__ import annotations

import argparse
import csv
import gc
import os
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import torch

_HAS_CUDA = torch.cuda.is_available()
if _HAS_CUDA:
    _ = torch.zeros(1, device="cuda")

SCRIPT_DIR = Path(__file__).resolve().parent
V14_DIR = Path(r"D:\gcd-hosts\gcd-mng\chung\v14")
WT_DIR = V14_DIR / "worktree_v8"
for _p in (str(SCRIPT_DIR), str(V14_DIR), str(WT_DIR), str(WT_DIR / "sowf_a6000")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
import mng_group as g
import mng_v3_core as v3
import run_part_b_revision as pb
import score_mng
import score_rlcd_all
from sowf_a6000 import ebward_plugin as ebp, eval_suite as ev
if _prev_cvd is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _prev_cvd

PACK_V2 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v2")
PACK_V3 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v3")
RLCD_ROOT = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\runs_rlcd")
E3_POOLS = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\mng_validation_campaign\e3_pools")

MAIN_DATASETS = ("in100", "c100ir100", "herb", "cars", "air", "cub")
MAIN_HOSTS = (
    "BaCon", "SimGCD", "SelEx", "BaCon, 200 epochs", "SimGCD, 200 epochs",
    "DINOv2 frozen", "BaCon, slow backbone",
)


def discover_all_runs():
    """Discover all ~98 runs (plain + 6 frozen + 27 RLCD + slow + c100ir50)."""
    roots = [Path(r"D:\gcd-hosts\Ke_hoach_y_tuong_1_2"), Path(r"D:\gcd-hosts\research_redesign\evidence")]
    hit = score_mng.find(roots, score_mng.registry())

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
    seen = set()
    for (ds, host, s), v in sorted(hit.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        if v and (ds in MAIN_DATASETS or ds == "c100ir50") and (host in MAIN_HOSTS or "DINO" in host or "author" in host):
            if v[0] not in seen:
                jobs.append((ds, host, s, v[0], v[1]))
                seen.add(v[0])

    # Add ALL RLCD runs (including rlcd_herb_200ep and rlcd_in100_200ep_dino1_dlr)
    for d in sorted(RLCD_ROOT.iterdir()):
        if not d.is_dir() or not (d / "final_features.npz").is_file():
            continue
        rn = d.name
        if rn in seen or "smoke" in rn or rn.startswith("_"):
            continue
        if rn.endswith("_dino1_dlr"):
            parts = rn.split("_")
            ds, s = parts[1], int(parts[2].lstrip("s"))
            arm = "RLCD, DINO ViT-B/16 (dlr)"
        else:
            parsed = score_rlcd_all.parse_run(rn)
            if parsed is None:
                continue
            ds, arm, s = parsed
            # Skip broken non-dlr in100 dino1
            if ds == "in100" and arm == "RLCD, DINO ViT-B/16":
                continue
        jobs.append((ds, arm, s, rn, d / "final_features.npz"))
        seen.add(rn)
    return jobs, hit


def load_npz(path: Path):
    with np.load(path) as z:
        d = {n: z[n] for n in z.files}
    xl = g._l2(d["x_lab"].astype(np.float32))
    yl = d["y_lab"].astype(np.int64)
    xu = g._l2(d["x_du"].astype(np.float32))
    yu = d["y_du"].astype(np.int64)
    k = int(d["num_known"]) if "num_known" in d else int(yl.max()) + 1
    c = int(d["num_classes"]) if "num_classes" in d else int(max(yl.max(), yu.max())) + 1
    counts = np.bincount(np.concatenate([yl, yu]), minlength=c)
    has_test = ("x_test" in d) and not (d["x_test"].shape == d["x_du"].shape and np.array_equal(d["y_test"], d["y_du"]))
    xt = g._l2(d["x_test"].astype(np.float32)) if has_test else None
    yt = d["y_test"].astype(np.int64) if has_test else None
    logits_du = d["logits_du"] if "logits_du" in d else None
    logits_te = d["logits_test"] if ("logits_test" in d and has_test) else None
    return xl, yl, xu, yu, k, c, counts, has_test, xt, yt, logits_du, logits_te


def group_centres(x: np.ndarray, pred: np.ndarray, k_or_c: int | None = None) -> np.ndarray:
    """Compute unit centroids preserving exact label IDs (important for Keep-Known!)."""
    p = np.asarray(pred, np.int64)
    m = max(int(p.max()) + 1, k_or_c or 0)
    tot = np.zeros((m, x.shape[1]), dtype=np.float32)
    cnt = np.bincount(p, minlength=m)
    np.add.at(tot, p, x)
    # Empty clusters get zero vector so argmax won't falsely pick them
    norms = np.linalg.norm(tot, axis=1, keepdims=True)
    out = np.where(norms > 1e-12, tot / np.maximum(norms, 1e-12), 0.0)
    return out.astype(np.float32)


def assign_inductive(xt: np.ndarray, centres: np.ndarray) -> np.ndarray:
    # Mask zero-norm centres with -9 so empty IDs are never picked
    norms = np.linalg.norm(centres, axis=1)
    sim = xt @ centres.T
    sim[:, norms < 1e-8] = -9.0
    return sim.argmax(1).astype(np.int64)


# =============================================================================
# SUITE 1: ALL 98 RUNS x 13 METHODS (D_U, STRICT INDUCTIVE TEST, TRANSDUCTIVE)
# =============================================================================
def score_one_run_suite1(ds, host, seed, run_name, npz_path: Path, dev: str):
    t0 = time.time()
    xl, yl, xu, yu, k, c, counts, has_test, xt, yt, logits_du, logits_te = load_npz(npz_path)
    buckets = {}

    def add(sp, meth, m_dict, extra=None):
        buckets.setdefault((sp, meth), []).append((m_dict, extra or {}))

    # 1) HEAD
    if logits_du is not None:
        add("D_U", "HEAD", v3.eval_all_metrics(yu, logits_du.argmax(1), k, c, counts))
    if has_test and logits_te is not None:
        add("Test_ind", "HEAD", v3.eval_all_metrics(yt, logits_te.argmax(1), k, c, counts))
        add("Test_trans", "HEAD", v3.eval_all_metrics(yt, logits_te.argmax(1), k, c, counts))

    # 2) Deterministic FINCH (fit on D_U -> inductive Test; fit on Test -> transductive)
    p_fi_du, c_fi_du = pb.run_finch(xu, c, dev)
    add("D_U", "FINCH", v3.eval_all_metrics(yu, p_fi_du, k, c, counts))
    if has_test:
        add("Test_ind", "FINCH", v3.eval_all_metrics(yt, (xt @ c_fi_du.T).argmax(1), k, c, counts))
        p_fi_te, _ = pb.run_finch(xt, c, dev)
        add("Test_trans", "FINCH", v3.eval_all_metrics(yt, p_fi_te, k, c, counts))

    # 3) 3 clustering seeds (0, 1, 2) sharing exact 5C micro-prototypes & graph W
    for cs in (0, 1, 2):
        # Classic baselines (strictly inductive on Test by freezing D_U centroids!)
        p_km = ev.run_greedy_kmeans_gpu(xu, c, seed=cs)
        c_km = group_centres(xu, p_km, c)
        add("D_U", "k-means", v3.eval_all_metrics(yu, p_km, k, c, counts))

        p_ss = ev.run_sskm_gpu(xu, xl, yl, c, k, seed=cs)
        c_ss = group_centres(xu, p_ss, c)
        add("D_U", "SSKM", v3.eval_all_metrics(yu, p_ss, k, c, counts))

        two_du = ev.run_greedy_kmeans_gpu(xu, min(len(xu), 2 * c), seed=cs)
        p_cw2 = ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=two_du, mode="cap_ward")["pred"]
        c_cw2 = group_centres(xu, p_cw2, c)
        add("D_U", "CW-2C", v3.eval_all_metrics(yu, p_cw2, k, c, counts))

        # Shared 5C micro-prototypes + cached mutual k-NN Jaccard graph W
        mic_du = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c), seed=cs)
        p_cw5 = ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=mic_du, mode="cap_ward")["pred"]
        c_cw5 = group_centres(xu, p_cw5, c)
        add("D_U", "CW-5C", v3.eval_all_metrics(yu, p_cw5, k, c, counts))

        gctx = v3.build_shared_graph(xl, yl, xu, k, c, mic_du, dev)

        # LOCKED NEW DEFAULT: Dispersion-adaptive Two-Pass MNG-2p-s
        r_m2ps = v3.run_mng_twopass_s(gctx, use_dispersion_s=True, clip_upper=None, merge_mode="mng")
        room_s = r_m2ps["room_arr"]
        ov_audit = v3.audit_room_overflow(r_m2ps["pre_pred"], r_m2ps["pred"], yu, room_s, k)
        pre_m = v3.eval_all_metrics(yu, r_m2ps["pre_pred"], k, c, counts)
        extra_s = {
            "r_hat": r_m2ps["r_hat"], "s_disp": r_m2ps["s_disp"], "mult": r_m2ps["mult"],
            "n_fallback": r_m2ps["n_fallback"],
            "pre_All": pre_m["All"], "pre_All_kp": pre_m["All_kp"],
            **ov_audit,
        }
        add("D_U", "MNG-2p-s", v3.eval_all_metrics(yu, r_m2ps["pred"], k, c, counts), extra_s)
        add("D_U", "MNG-", v3.eval_all_metrics(yu, r_m2ps["p1_pred"], k, c, counts))

        # Old paper Two-Pass MNG (without s, clipped at 10) for direct comparison
        r_m2po = v3.run_mng_twopass_s(gctx, use_dispersion_s=False, clip_upper=10.0, merge_mode="mng")
        add("D_U", "MNG-2p-orig", v3.eval_all_metrics(yu, r_m2po["pred"], k, c, counts), {"r_hat": r_m2po["r_hat"]})

        # FAIR AvgLink-5C-s (exact same 5C micros & exact same room_s!)
        p_al_s, c_al_s = pb.anchored_avg_linkage(xl, yl, xu, k, c, mic_du, room_s, gctx["m_min"])
        add("D_U", "AvgLink-5C-s", v3.eval_all_metrics(yu, p_al_s, k, c, counts))

        # NEW Review 2 baselines on exact same 5C micros, anchors, and room_s:
        r_spal = v3._merge_generic(gctx, room_arr=room_s, mode="sparse_avglink")
        add("D_U", "Sparse-AvgLink-5C", v3.eval_all_metrics(yu, r_spal["pred"], k, c, counts))

        r_ganc = v3._merge_generic(gctx, room_arr=room_s, mode="ganc")
        add("D_U", "GANC-5C", v3.eval_all_metrics(yu, r_ganc["pred"], k, c, counts))

        r_gdl = v3.run_gdl_5c(xl, yl, xu, k, c, mic_du, dev, room_arr=room_s, m_min=gctx["m_min"])
        add("D_U", "GDL-5C", v3.eval_all_metrics(yu, r_gdl["pred"], k, c, counts))

        r_gca_nr = v3.run_gca_agg_5c(xl, yl, xu, k, c, mic_du, dev, room_arr=None, m_min=gctx["m_min"])
        add("D_U", "GCA-Agg-5C", v3.eval_all_metrics(yu, r_gca_nr["pred"], k, c, counts))

        r_gca_r = v3.run_gca_agg_5c(xl, yl, xu, k, c, mic_du, dev, room_arr=room_s, m_min=gctx["m_min"])
        add("D_U", "GCA-Agg-5C+R", v3.eval_all_metrics(yu, r_gca_r["pred"], k, c, counts))

        if has_test:
            # Strictly Inductive Test (ALL baselines fit 100% on D_U!)
            for mname, Cmat in (
                ("k-means", c_km), ("SSKM", c_ss), ("CW-2C", c_cw2), ("CW-5C", c_cw5),
                ("AvgLink-5C-s", c_al_s), ("Sparse-AvgLink-5C", r_spal["centres"]),
                ("GANC-5C", r_ganc["centres"]), ("GDL-5C", r_gdl["centres"]),
                ("GCA-Agg-5C", r_gca_nr["centres"]), ("GCA-Agg-5C+R", r_gca_r["centres"]),
                ("MNG-", r_m2ps["p1_centres"]), ("MNG-2p-orig", r_m2po["centres"]),
                ("MNG-2p-s", r_m2ps["centres"]),
            ):
                p_ind = assign_inductive(xt, Cmat)
                add("Test_ind", mname, v3.eval_all_metrics(yt, p_ind, k, c, counts))

            # Transductive Test (ONLY for Table 4 DINO1/BaCon/RLCD & fair comparison — NO balanced=True prior!)
            if "DINO ViT-B/16" in host or (ds in ("in100", "c100ir100") and host in ("BaCon", "RLCD")):
                mic_te = ev.run_greedy_kmeans_gpu(xt, min(len(xt), g.MICRO * c), seed=cs)
                gctx_t = v3.build_shared_graph(xl, yl, xt, k, c, mic_te, dev)
                rt_s = v3.run_mng_twopass_s(gctx_t, use_dispersion_s=True, clip_upper=None, merge_mode="mng")
                rt_o = v3.run_mng_twopass_s(gctx_t, use_dispersion_s=False, clip_upper=10.0, merge_mode="mng")
                pt_al_s, _ = pb.anchored_avg_linkage(xl, yl, xt, k, c, mic_te, rt_s["room_arr"], gctx_t["m_min"])
                rt_spal = v3._merge_generic(gctx_t, room_arr=rt_s["room_arr"], mode="sparse_avglink")
                rt_ganc = v3._merge_generic(gctx_t, room_arr=rt_s["room_arr"], mode="ganc")
                pt_km = ev.run_greedy_kmeans_gpu(xt, c, seed=cs)
                add("Test_trans", "k-means", v3.eval_all_metrics(yt, pt_km, k, c, counts))
                add("Test_trans", "AvgLink-5C-s", v3.eval_all_metrics(yt, pt_al_s, k, c, counts))
                add("Test_trans", "Sparse-AvgLink-5C", v3.eval_all_metrics(yt, rt_spal["pred"], k, c, counts))
                add("Test_trans", "GANC-5C", v3.eval_all_metrics(yt, rt_ganc["pred"], k, c, counts))
                add("Test_trans", "MNG-", v3.eval_all_metrics(yt, rt_s["p1_pred"], k, c, counts))
                add("Test_trans", "MNG-2p-orig", v3.eval_all_metrics(yt, rt_o["pred"], k, c, counts), {"r_hat": rt_o["r_hat"]})
                add("Test_trans", "MNG-2p-s", v3.eval_all_metrics(yt, rt_s["pred"], k, c, counts), {"r_hat": rt_s["r_hat"], "s_disp": rt_s["s_disp"], "mult": rt_s["mult"]})

    EXTRA_COLS = [
        "r_hat", "s_disp", "mult", "n_fallback", "pre_All", "pre_All_kp",
        "pre_contam", "post_contam", "reassign_changed_pct",
        "overflow_anchor_pct", "overflow_excess_ratio", "pre_overflow_anchor_pct",
    ]
    rows = []
    for (sp, meth), items in sorted(buckets.items()):
        rec = {"set": ds, "host": host, "seed": seed, "run": run_name, "split": sp, "method": meth}
        for col in v3.METRIC_COLS:
            rec[col] = round(float(np.mean([it[0][col] for it in items])), 4)
        for ec in EXTRA_COLS:
            vals = [it[1][ec] for it in items if ec in it[1] and np.isfinite(it[1][ec])]
            rec[ec] = round(float(np.mean(vals)), 4) if vals else ""
        rows.append(rec)

    du_s = next(r["All"] for r in rows if r["split"] == "D_U" and r["method"] == "MNG-2p-s")
    du_al = next(r["All"] for r in rows if r["split"] == "D_U" and r["method"] == "AvgLink-5C-s")
    du_sp = next(r["All"] for r in rows if r["split"] == "D_U" and r["method"] == "Sparse-AvgLink-5C")
    du_ga = next(r["All"] for r in rows if r["split"] == "D_U" and r["method"] == "GANC-5C")
    du_gdl = next(r["All"] for r in rows if r["split"] == "D_U" and r["method"] == "GDL-5C")
    du_gca = next(r["All"] for r in rows if r["split"] == "D_U" and r["method"] == "GCA-Agg-5C")
    print(f"[{time.time()-t0:5.1f}s] {ds:9s} {host:24s} s{seed} | MNG2ps={du_s:5.2f} Avg5s={du_al:5.2f} SpAvg={du_sp:5.2f} GANC={du_ga:5.2f} GDL={du_gdl:5.2f} GCA={du_gca:5.2f}", flush=True)
    return rows


def run_suite1(jobs, dev: str, resume: bool, limit: int = 0):
    out_csv = PACK_V3 / "suite1_main_98runs.csv"
    EXTRA_COLS = [
        "r_hat", "s_disp", "mult", "n_fallback", "pre_All", "pre_All_kp",
        "pre_contam", "post_contam", "reassign_changed_pct",
        "overflow_anchor_pct", "overflow_excess_ratio", "pre_overflow_anchor_pct",
    ]
    fields = ["set", "host", "seed", "run", "split", "method"] + v3.METRIC_COLS + EXTRA_COLS
    all_rows, done = [], set()
    if resume and out_csv.is_file():
        with open(out_csv, newline="", encoding="utf-8-sig") as f:
            all_rows = list(csv.DictReader(f))
        done = {r["run"] for r in all_rows}
    todo = [j for j in jobs if j[3] not in done]
    if limit > 0:
        todo = todo[:limit]
    print(f"\n=== SUITE 1: {len(jobs)} total runs, {len(todo)} todo (dev={dev}) ===", flush=True)
    for j in todo:
        new_rows = score_one_run_suite1(*j, dev)
        all_rows.extend(new_rows)
        with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(all_rows)
        gc.collect()
    print(f"[DONE SUITE 1] {out_csv} ({len(all_rows)} rows)", flush=True)


# =============================================================================
# SUITE 2: UNIFIED TABLE 5 ABLATION (SINGLE DEFAULT PROTOCOL: MNG-2p-s + IND TEST)
# =============================================================================
def run_suite2(jobs, dev: str, resume: bool):
    out_csv = PACK_V3 / "suite2_unified_ablation.csv"
    fields = ["set", "host", "seed", "run", "split", "variant"] + v3.METRIC_COLS
    all_rows, done = [], set()
    if resume and out_csv.is_file():
        with open(out_csv, newline="", encoding="utf-8-sig") as f:
            all_rows = list(csv.DictReader(f))
        done = {r["run"] for r in all_rows}

    plain_jobs = [j for j in jobs if j[0] in MAIN_DATASETS and j[1] in ("BaCon", "SimGCD", "SelEx") and j[2] in (0, 1, 2)]
    todo = [j for j in plain_jobs if j[3] not in done]
    print(f"\n=== SUITE 2 (Unified Table 5 Ablation): {len(plain_jobs)} runs, {len(todo)} todo ===", flush=True)

    for ds, host, seed, rn, npz_path in todo:
        t0 = time.time()
        xl, yl, xu, yu, k, c, counts, has_test, xt, yt, _, _ = load_npz(npz_path)
        buckets = {}

        def add(sp, var, m_dict):
            buckets.setdefault((sp, var), []).append(m_dict)

        for cs in (0, 1, 2):
            mic5 = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c), seed=cs)
            mic1 = ev.run_greedy_kmeans_gpu(xu, min(len(xu), c), seed=cs)
            gctx = v3.build_shared_graph(xl, yl, xu, k, c, mic5, dev)
            gctx_1c = v3.build_shared_graph(xl, yl, xu, k, c, mic1, dev)

            # Build unit-weight mutual k-NN graph (no Jaccard)
            idx = gctx["idx"]
            n_tot = len(gctx["xa"])
            kk = gctx["kk"]
            from scipy.sparse import csr_matrix
            a_sp = csr_matrix((np.ones(n_tot * kk, dtype=np.float32), (np.repeat(np.arange(n_tot), kk), idx.ravel())), shape=(n_tot, n_tot))
            mut_unit = a_sp.multiply(a_sp.T).tocsr()
            q_mat = csr_matrix((np.ones(n_tot, dtype=np.float32), (np.arange(n_tot), gctx["lab"])), shape=(n_tot, gctx["m"]))
            w_unit = (q_mat.T @ mut_unit @ q_mat).tocsr()
            gctx_unit = dict(gctx, w=w_unit)

            # Default MNG-2p-s
            r_def = v3.run_mng_twopass_s(gctx, use_dispersion_s=True, clip_upper=None, merge_mode="mng")
            room_s = r_def["room_arr"]
            variants = [
                ("MNG-2p-s (default)", r_def["pred"], r_def["centres"]),
                ("-MultiProto (C vs 5C)", None, None),
                ("-VolRatio (raw links)", None, None),
                ("-InternalVol (no W_aa)", None, None),
                ("-Anchors&Room (K/N off)", None, None),
                ("-RoomOnly (MNG-)", r_def["p1_pred"], r_def["p1_centres"]),
                ("-Jaccard (unit links)", None, None),
                ("Room: Fixed 50/50", None, None),
                ("Room: Link-ratio Eq.8", None, None),
                ("Room: Two-Pass no-s", None, None),
            ]
            r_1c = v3.run_mng_twopass_s(gctx_1c, use_dispersion_s=True, clip_upper=None, merge_mode="mng")
            r_raw = v3._merge_generic(gctx, room_arr=room_s, mode="mng_raw")
            r_ni = v3._merge_generic(gctx, room_arr=room_s, mode="mng_no_intvol")
            # K/N off: run MNG with k_known=0 on X_U only
            gctx_u = v3.build_shared_graph(np.zeros((0, xu.shape[1]), np.float32), np.zeros(0, np.int64), xu, 0, c, mic5, dev)
            r_nokn = v3._merge_generic(gctx_u, room_arr=None, mode="mng")
            r_unit = v3.run_mng_twopass_s(gctx_unit, use_dispersion_s=True, clip_upper=None, merge_mode="mng")
            room_50 = 1.5 * gctx["n_lab"] + 5.0
            r_50 = v3._merge_generic(gctx, room_arr=room_50, mode="mng")
            r_med, _ = pb.estimate_known_ratio(gctx["idx"], yl, k)
            room_lk = 1.5 * (r_med * gctx["n_lab"]) + 5.0
            r_lk = v3._merge_generic(gctx, room_arr=room_lk, mode="mng")
            r_nos = v3.run_mng_twopass_s(gctx, use_dispersion_s=False, clip_upper=10.0, merge_mode="mng")

            out_map = {
                "MNG-2p-s (default)": (r_def["pred"], r_def["centres"]),
                "-MultiProto (C vs 5C)": (r_1c["pred"], r_1c["centres"]),
                "-VolRatio (raw links)": (r_raw["pred"], r_raw["centres"]),
                "-InternalVol (no W_aa)": (r_ni["pred"], r_ni["centres"]),
                "-Anchors&Room (K/N off)": (r_nokn["pred"], r_nokn["centres"]),
                "-RoomOnly (MNG-)": (r_def["p1_pred"], r_def["p1_centres"]),
                "-Jaccard (unit links)": (r_unit["pred"], r_unit["centres"]),
                "Room: Fixed 50/50": (r_50["pred"], r_50["centres"]),
                "Room: Link-ratio Eq.8": (r_lk["pred"], r_lk["centres"]),
                "Room: Two-Pass no-s": (r_nos["pred"], r_nos["centres"]),
            }
            for vname, (pr, ct) in out_map.items():
                add("D_U", vname, v3.eval_all_metrics(yu, pr, k, c, counts))
                if has_test:
                    add("Test_ind", vname, v3.eval_all_metrics(yt, assign_inductive(xt, ct), k, c, counts))

        for (sp, vname), items in sorted(buckets.items()):
            rec = {"set": ds, "host": host, "seed": seed, "run": rn, "split": sp, "variant": vname}
            for col in v3.METRIC_COLS:
                rec[col] = round(float(np.mean([it[col] for it in items])), 4)
            all_rows.append(rec)
        with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=fields)
            wr.writeheader()
            wr.writerows(all_rows)
        print(f"[{time.time()-t0:5.1f}s] abl {ds:9s} {host:6s} s{seed}", flush=True)
    print(f"[DONE SUITE 2] {out_csv} ({len(all_rows)} rows)", flush=True)


# =============================================================================
# SUITE 3: FAIR E3 CONTROLLED IR SWEEP (WITH SAME ROOM FOR AvgLink/Sparse/GANC)
# =============================================================================
def run_suite3(dev: str):
    out_csv = PACK_V3 / "suite3_e3_fair_ir_sweep.csv"
    import extract_and_run_e3 as e3mod
    pools = [
        ("c100_bacon_ckpt", E3_POOLS / "c100_bacon_ckpt.npz", 80, 100, 10),
        ("c100_frozen", E3_POOLS / "c100_frozen.npz", 80, 100, 10),
        ("in100_bacon_ckpt", E3_POOLS / "in100_bacon_ckpt.npz", 50, 100, 20),
        ("in100_frozen", E3_POOLS / "in100_frozen.npz", 50, 100, 20),
    ]
    irs = [1, 10, 50, 100, 200]
    rows = []
    print("\n=== SUITE 3: Fair E3 Controlled IR Sweep (4 pools x 5 IRs x 3 seeds) ===", flush=True)
    for pname, ppath, k, c, n_lab_cls in pools:
        if not ppath.is_file():
            print(f"  [SKIP] missing {ppath}")
            continue
        with np.load(ppath) as z:
            x_tr, y_tr = g._l2(z["x_train"].astype(np.float32)), z["y_train"].astype(np.int64)
        # Replicate exact E3 balanced D_L + fixed common N_DU sampling from extract_and_run_e3.py
        n_max_du = 700 if "in100" in pname else 480
        # Compute exact common N_DU across IRs (using target IR=200 curve sum)
        cls_avail = np.array([int((y_tr == cls).sum()) - (n_lab_cls if cls < k else 0) for cls in range(c)])
        # Build exact exponential curves matching extract_and_run_e3.py
        raw_200 = np.array([n_max_du * (200.0 ** (-i / (c - 1))) for i in range(c)])
        n_du_target = int(np.sum(np.minimum(np.maximum(1, np.round(raw_200)), cls_avail)))

        for ir in irs:
            for rseed in (0, 1, 2):
                rng = np.random.default_rng(1000 + 31 * ir + rseed)
                # Sample fixed balanced D_L (same across IRs for given rseed)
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

                # Permute class frequency order deterministically per seed, allocate exact N_DU
                freq_order = rng.permutation(c)
                weights = np.array([float(ir) ** (-rank / (c - 1)) for rank in range(c)], dtype=np.float64)
                # Scale weights to hit exact n_du_target respecting per-class availability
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
                # Adjust exact total to n_du_target
                diff = int(alloc.sum() - n_du_target)
                if diff > 0:
                    for r in np.argsort(-alloc):
                        if diff <= 0: break
                        if alloc[r] > 1:
                            alloc[r] -= 1; diff -= 1
                elif diff < 0:
                    for r in np.argsort(- (cap - alloc)):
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
                r_m2ps = v3.run_mng_twopass_s(gctx, use_dispersion_s=True, clip_upper=None, merge_mode="mng")
                r_m2po = v3.run_mng_twopass_s(gctx, use_dispersion_s=False, clip_upper=10.0, merge_mode="mng")
                room_s = r_m2ps["room_arr"]
                room_50 = 1.5 * gctx["n_lab"] + 5.0

                p_km = ev.run_greedy_kmeans_gpu(xu, c, seed=0)
                p_ss = ev.run_sskm_gpu(xu, xl, yl, c, k, seed=0)
                p_cw5 = ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=mic5, mode="cap_ward")["pred"]
                p_al50, _ = pb.anchored_avg_linkage(xl, yl, xu, k, c, mic5, room_50, gctx["m_min"])
                p_als, _ = pb.anchored_avg_linkage(xl, yl, xu, k, c, mic5, room_s, gctx["m_min"])
                r_spal = v3._merge_generic(gctx, room_arr=room_s, mode="sparse_avglink")
                r_ganc = v3._merge_generic(gctx, room_arr=room_s, mode="ganc")

                for mname, pred in (
                    ("k-means", p_km), ("SSKM", p_ss), ("CW-5C", p_cw5),
                    ("AvgLink-5C (50/50)", p_al50), ("AvgLink-5C-s (fair)", p_als),
                    ("Sparse-AvgLink-5C", r_spal["pred"]), ("GANC-5C", r_ganc["pred"]),
                    ("MNG-", r_m2ps["p1_pred"]), ("MNG-2p-orig", r_m2po["pred"]), ("MNG-2p-s", r_m2ps["pred"]),
                ):
                    m = v3.eval_all_metrics(yu, pred, k, c, counts)
                    rows.append({
                        "pool": pname, "target_ir": ir, "real_ir": round(real_ir, 2),
                        "N_du": len(yu), "seed": rseed, "method": mname,
                        "r_hat": round(r_m2ps["r_hat"], 3) if np.isfinite(r_m2ps["r_hat"]) else "",
                        "s_disp": round(r_m2ps["s_disp"], 3) if np.isfinite(r_m2ps["s_disp"]) else "",
                        "mult": round(r_m2ps["mult"], 3) if np.isfinite(r_m2ps["mult"]) else "",
                        **{col: round(m[col], 4) for col in v3.METRIC_COLS},
                    })
            print(f"  E3 {pname:17s} IR={ir:3d} done", flush=True)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"[DONE SUITE 3] {out_csv} ({len(rows)} rows)", flush=True)


# =============================================================================
# SUITE 4: EXTENDED SPLIT-RATIO STRESS TEST (0.33x..18x + CUB 10% LABELLED!)
# =============================================================================
def run_suite4(hit, dev: str):
    out_csv = PACK_V3 / "suite4_stress_033_to_18x.csv"
    cases = [
        ("in100", "BaCon", (0, 1, 2), [0.33, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 9.0, 18.0]),
        ("c100ir100", "BaCon", (0, 1, 2), [0.33, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 9.0, 18.0]),
        ("c100ir100", "SimGCD", (0, 1, 2), [0.33, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 9.0, 18.0]),
        ("in100", "SelEx", (0, 1, 2), [0.33, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 9.0, 18.0]),
        ("c100ir100", "BaCon, slow backbone", (0, 1), [3.0, 9.0, 18.0]),
        ("in100", "BaCon, slow backbone", (0, 1), [3.0, 9.0, 18.0]),
        ("cub", "BaCon", (0, 1, 2), [9.0, 18.0]),  # Tests |A_val| < 5 fallback to MNG-!
    ]
    rows = []
    print("\n=== SUITE 4: Extended Stress-Test (0.33x..18x + CUB 10% lab + Fair AvgLink-5C) ===", flush=True)
    for ds_k, host, seeds, ratios in cases:
        for seed in seeds:
            if (ds_k, host, seed) not in hit or hit[(ds_k, host, seed)] is None:
                continue
            fp = hit[(ds_k, host, seed)][1]
            xl_all, yl_all, xu_all, yu_all, k, c, counts, *_ = load_npz(fp)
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
                            if rat <= 2.0:
                                take = max(1, int(round(len(ci) / rat)))
                                ch = set(rng.choice(ci, size=min(take, len(ci)), replace=False).tolist())
                                keep_l.extend(sorted(ch))
                            else:
                                # Keep lab fraction = 1/(1+rat) of total known (D_L + D_U_known)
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
                mic5 = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c), seed=0)
                gctx = v3.build_shared_graph(xl, yl, xu, k, c, mic5, dev)
                r_m2ps = v3.run_mng_twopass_s(gctx, use_dispersion_s=True, clip_upper=None, merge_mode="mng")
                r_m2po = v3.run_mng_twopass_s(gctx, use_dispersion_s=False, clip_upper=10.0, merge_mode="mng")
                room_s = r_m2ps["room_arr"]
                room_50 = 1.5 * gctx["n_lab"] + 5.0
                r_50 = v3._merge_generic(gctx, room_arr=room_50, mode="mng")
                p_als, _ = pb.anchored_avg_linkage(xl, yl, xu, k, c, mic5, room_s, gctx["m_min"])
                r_spal = v3._merge_generic(gctx, room_arr=room_s, mode="sparse_avglink")
                r_ganc = v3._merge_generic(gctx, room_arr=room_s, mode="ganc")
                p_km = ev.run_greedy_kmeans_gpu(xu, c, seed=0)
                p_ss = ev.run_sskm_gpu(xu, xl, yl, c, k, seed=0)
                p_cw5 = ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=mic5, mode="cap_ward")["pred"]

                for mname, pred in (
                    ("k-means", p_km), ("SSKM", p_ss), ("CW-5C", p_cw5),
                    ("AvgLink-5C-s", p_als), ("Sparse-AvgLink-5C", r_spal["pred"]), ("GANC-5C", r_ganc["pred"]),
                    ("MNG-", r_m2ps["p1_pred"]), ("MNG (50/50)", r_50["pred"]),
                    ("MNG-2p-orig", r_m2po["pred"]), ("MNG-2p-s", r_m2ps["pred"]),
                ):
                    m = v3.eval_all_metrics(yu, pred, k, c, counts)
                    rows.append({
                        "dataset": ds_k, "host": host, "seed": seed, "ratio": rat,
                        "true_r": round(true_r, 3), "n_valid_anchors": int((gctx["n_lab"] >= 3).sum()),
                        "r_hat_s": round(r_m2ps["r_hat"], 3) if np.isfinite(r_m2ps["r_hat"]) else "",
                        "s_disp": round(r_m2ps["s_disp"], 3) if np.isfinite(r_m2ps["s_disp"]) else "",
                        "fb_mng_minus": int(r_m2ps["fb_mng_minus"]),
                        "method": mname,
                        **{col: round(m[col], 4) for col in v3.METRIC_COLS},
                    })
        print(f"  Stress {ds_k:9s} {host:20s} done", flush=True)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"[DONE SUITE 4] {out_csv} ({len(rows)} rows)", flush=True)


# =============================================================================
# SUITE 5: DETAILED RUNTIME & PEAK RAM/VRAM BREAKDOWN (TABLE 6 — REVIEW 2!)
# =============================================================================
def run_suite5(hit, dev: str):
    out_csv = PACK_V3 / "suite5_runtime_memory.csv"
    rows = []
    print("\n=== SUITE 5: Detailed Runtime & Peak Memory Breakdown ===", flush=True)
    for ds_k in ("cub", "c100ir100", "in100", "herb"):
        fp = hit[(ds_k, "BaCon", 0)][1]
        xl, yl, xu, yu, k, c, counts, *_ = load_npz(fp)
        N_u = len(xu)

        def measure(fn):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            tracemalloc.start()
            t0 = time.perf_counter()
            res = fn()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            _, peak_ram = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
            return res, dt, peak_ram / (1024 ** 2), peak_vram

        # Stage-by-stage breakdown for MNG-2p-s
        mic5, t_5c, ram_5c, vram_5c = measure(lambda: ev.run_greedy_kmeans_gpu(xu, min(N_u, g.MICRO * c), seed=0))
        gctx, t_gr, ram_gr, vram_gr = measure(lambda: v3.build_shared_graph(xl, yl, xu, k, c, mic5, dev))
        r_s, t_mng_merge, ram_mng, vram_mng = measure(lambda: v3.run_mng_twopass_s(gctx, use_dispersion_s=True, clip_upper=None, merge_mode="mng"))
        room_s = r_s["room_arr"]

        rows.append({
            "dataset": ds_k, "N_u": N_u, "C": c, "method": "MNG-2p-s",
            "t_micro5c": round(t_5c, 4), "t_graph": round(t_gr, 4),
            "t_pass1": round(r_s["t_pass1"], 4), "t_pass2": round(r_s["t_pass2"], 4),
            "t_fallback": round(r_s["t_fallback"], 4),
            "t_total": round(t_5c + t_gr + t_mng_merge, 4),
            "peak_ram_mb": round(max(ram_5c, ram_gr, ram_mng), 2),
            "peak_vram_mb": round(max(vram_5c, vram_gr, vram_mng), 2),
        })

        for mname, fn, add_5c, add_gr in (
            ("k-means", lambda: ev.run_greedy_kmeans_gpu(xu, c, seed=0), False, False),
            ("SSKM", lambda: ev.run_sskm_gpu(xu, xl, yl, c, k, seed=0), False, False),
            ("CW-2C", lambda: ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=ev.run_greedy_kmeans_gpu(xu, min(N_u, 2 * c), seed=0), mode="cap_ward"), False, False),
            ("CW-5C", lambda: ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=mic5, mode="cap_ward"), True, False),
            ("AvgLink-5C-s", lambda: pb.anchored_avg_linkage(xl, yl, xu, k, c, mic5, room_s, gctx["m_min"]), True, False),
            ("Sparse-AvgLink-5C", lambda: v3._merge_generic(gctx, room_arr=room_s, mode="sparse_avglink"), True, True),
            ("GANC-5C", lambda: v3._merge_generic(gctx, room_arr=room_s, mode="ganc"), True, True),
            ("FINCH", lambda: pb.run_finch(xu, c, dev), False, False),
            ("GDL-5C", lambda: v3.run_gdl_5c(xl, yl, xu, k, c, mic5, dev, room_arr=room_s, m_min=gctx["m_min"]), True, False),
            ("GCA-Agg-5C", lambda: v3.run_gca_agg_5c(xl, yl, xu, k, c, mic5, dev, room_arr=None, m_min=gctx["m_min"]), True, False),
        ):
            _, dt, ram, vram = measure(fn)
            tot = dt + (t_5c if add_5c else 0.0) + (t_gr if add_gr else 0.0)
            rows.append({
                "dataset": ds_k, "N_u": N_u, "C": c, "method": mname,
                "t_micro5c": round(t_5c if add_5c else 0.0, 4),
                "t_graph": round(t_gr if add_gr else 0.0, 4),
                "t_pass1": round(dt, 4), "t_pass2": 0.0, "t_fallback": 0.0,
                "t_total": round(tot, 4),
                "peak_ram_mb": round(max(ram, ram_5c if add_5c else 0.0, ram_gr if add_gr else 0.0), 2),
                "peak_vram_mb": round(max(vram, vram_5c if add_5c else 0.0, vram_gr if add_gr else 0.0), 2),
            })
        print(f"  Runtime {ds_k:9s} done (MNG-2p-s total={t_5c+t_gr+t_mng_merge:.3f}s)", flush=True)

    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"[DONE SUITE 5] {out_csv} ({len(rows)} rows)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default="1,2,3,4,5")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    PACK_V3.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[IJCAI v3 SUITE] device={dev}", flush=True)
    jobs, hit = discover_all_runs()
    print(f"[IJCAI v3 SUITE] Discovered {len(jobs)} total runs.", flush=True)

    sel = {s.strip() for s in args.suites.split(",") if s.strip()}
    if "1" in sel:
        run_suite1(jobs, dev, resume=args.resume, limit=args.limit)
    if "2" in sel:
        run_suite2(jobs, dev, resume=args.resume)
    if "3" in sel:
        run_suite3(dev)
    if "4" in sel:
        run_suite4(hit, dev)
    if "5" in sel:
        run_suite5(hit, dev)


if __name__ == "__main__":
    main()
