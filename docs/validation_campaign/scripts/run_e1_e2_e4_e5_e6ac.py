"""Comprehensive post-hoc validation campaign implementing E1, E2, E4, E5A/B/C, E6A, and E6C (ep0 & final)
strictly following NCD_GCD (2).docx without modifying mng_group.py or any original repo.

All ground-truth labels of D_U/Test are used strictly OFFLINE after clustering/inference completes.
Saves incremental CSVs, compressed merge logs, estimator diagnostic logs, contingency matrices,
and predictions under:
  D:\\gcd-hosts\\Tong_hop_3_huong\\Huong_2_ProtoTail_MNG\\mng_validation_campaign\\
"""
from __future__ import annotations

import argparse
import csv
import gzip
import heapq
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix, identity
from scipy.sparse.csgraph import connected_components

V14_DIR = Path(r"D:\gcd-hosts\gcd-mng\chung\v14")
WT_DIR = V14_DIR / "worktree_v8"
sys.path.insert(0, str(V14_DIR))
sys.path.insert(0, str(WT_DIR))
sys.path.insert(0, str(WT_DIR / "sowf_a6000"))

import mng_group as g
import run_part_b_revision as pb
import score_mng
import score_rlcd_all
from sowf_a6000 import ebward_plugin as ebp, eval_suite as ev, metrics

CAMP_DIR = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\mng_validation_campaign")
PACK_V2 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v2")
RLCD_ROOT = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\runs_rlcd")

for sub in ("scripts", "logs", "figures", "predictions", "merge_logs", "estimator_logs", "data"):
    (CAMP_DIR / sub).mkdir(parents=True, exist_ok=True)


# =============================================================================
# Helper: Rich offline diagnostics (E1 / E2 / E4 / E5)
# =============================================================================
def rich_eval(y_true: np.ndarray, y_pred: np.ndarray, k: int, c: int, counts: np.ndarray) -> dict:
    """Compute complete offline GCD + Uniform-Effect metrics (never fed to clustering)."""
    y_true = np.asarray(y_true, np.int64)
    y_pred = np.asarray(y_pred, np.int64)
    n_tot = len(y_true)
    mapped, pred_to_true = metrics.hungarian_match(y_true, y_pred)

    # 1. Rank-sorted class-size log10-MAE (handles zero-count predicted clusters via log10(cnt + 1))
    gt_cnt = np.sort(np.bincount(y_true, minlength=c))[::-1].astype(np.float64)
    pr_cnt = np.sort(np.bincount(np.unique(y_pred, return_inverse=True)[1], minlength=c)[:c])[::-1].astype(np.float64)
    if len(pr_cnt) < c:
        pr_cnt = np.pad(pr_cnt, (0, c - len(pr_cnt)))
    log_mae = float(np.mean(np.abs(np.log10(pr_cnt + 1.0) - np.log10(gt_cnt + 1.0))))
    n_empty = int(c - len(np.unique(y_pred)))

    # 2. Per-class accuracy & fixed Many/Med/Few tiers based on GT benchmark counts (NOT pred size)
    n_cls = np.bincount(y_true, minlength=c)
    corr = np.bincount(y_true[mapped == y_true], minlength=c)
    pca = np.where(n_cls > 0, 100.0 * corr / np.maximum(n_cls, 1), np.nan)

    order_all = np.argsort(-counts, kind="stable")
    t1, t2 = c // 3, (2 * c) // 3
    head_cls = order_all[:t1]
    med_cls = order_all[t1:t2]
    tail_cls = order_all[t2:]
    head_set = set(int(x) for x in head_cls)

    tiers = metrics.make_mmf_tiers(counts, k)
    u_few_cls = tiers["u_few"]
    k_head_cls = tiers["k_head"]
    u_head_cls = tiers["u_head"]
    k_few_cls = tiers["k_few"]

    # 3. Head Fragmentation: 1 - max_j(n_ij)/n_i macro-averaged over GT Head classes
    #    Also c90: min number of predicted clusters covering >= 90% of a GT Head class
    frag_list, c90_list = [], []
    uniq_p, p_inv = np.unique(y_pred, return_inverse=True)
    for cls in head_cls:
        m = (y_true == cls)
        if not m.any():
            continue
        pc = np.bincount(p_inv[m], minlength=len(uniq_p))
        pc_s = np.sort(pc)[::-1]
        frag_list.append(1.0 - float(pc_s[0]) / float(m.sum()))
        cs = np.cumsum(pc_s) / float(m.sum())
        c90_list.append(int(np.searchsorted(cs, 0.90) + 1))

    # 4. Tail -> Head absorption (mapped cluster belongs to GT Head class)
    is_mapped_head = np.array([int(z) in head_set for z in mapped], dtype=bool)
    tail_mask = np.isin(y_true, tail_cls)
    t2h_micro = 100.0 * float(is_mapped_head[tail_mask].mean()) if tail_mask.any() else float("nan")
    t2h_macro_vals = []
    for cls in tail_cls:
        m = (y_true == cls)
        if m.any():
            t2h_macro_vals.append(100.0 * float(is_mapped_head[m].mean()))
    t2h_macro = float(np.mean(t2h_macro_vals)) if t2h_macro_vals else float("nan")

    # 5. Cluster purity (sample-weighted and cluster-macro)
    max_sum, macro_purs = 0, []
    for pi in range(len(uniq_p)):
        m = (p_inv == pi)
        if m.any():
            mx = int(np.bincount(y_true[m], minlength=c).max())
            max_sum += mx
            macro_purs.append(float(mx) / float(m.sum()))
    purity_micro = 100.0 * float(max_sum) / float(n_tot)
    purity_macro = 100.0 * float(np.mean(macro_purs)) if macro_purs else float("nan")

    # 6. Class coverage (fraction of GT classes that have at least one matched cluster with recall >= 5%)
    present = ~np.isnan(pca)
    cov_5 = 100.0 * float((pca[present] >= 5.0).mean())
    starved = 100.0 * float((pca[present] < 20.0).mean())

    # 7. N->K (unmatched mapped==-1 handled safely as not < k)
    nov_mask = y_true >= k
    n2k = 100.0 * float(((mapped >= 0) & (mapped < k))[nov_mask].mean()) if nov_mask.any() else float("nan")
    n2n_wrong = 100.0 * float(((mapped >= k) & (mapped != y_true))[nov_mask].mean()) if nov_mask.any() else float("nan")

    return {
        "All": float(np.nanmean(pca)),
        "Old": float(np.nanmean(pca[:k])),
        "New": float(np.nanmean(pca[k:])),
        "micro_All": 100.0 * float((mapped == y_true).mean()),
        "Head": float(np.nanmean(pca[head_cls])),
        "Med": float(np.nanmean(pca[med_cls])),
        "Tail": float(np.nanmean(pca[tail_cls])),
        "kHead": float(np.nanmean(pca[k_head_cls])),
        "kTail": float(np.nanmean(pca[k_few_cls])),
        "uHead": float(np.nanmean(pca[u_head_cls])),
        "uFew": float(np.nanmean(pca[u_few_cls])),
        "N->K": n2k,
        "N->N'": n2n_wrong,
        "starved": starved,
        "cov5": cov_5,
        "log_mae": log_mae,
        "n_empty": n_empty,
        "head_frag": float(np.mean(frag_list)) if frag_list else float("nan"),
        "head_c90": float(np.mean(c90_list)) if c90_list else float("nan"),
        "t2h_macro": t2h_macro,
        "t2h_micro": t2h_micro,
        "purity_micro": purity_micro,
        "purity_macro": purity_macro,
    }


# =============================================================================
# Helper: General controllable graph + volume + lock/room merger for E2/E4/E5
# =============================================================================
def build_graph_w(
    xa: np.ndarray,
    lab: np.ndarray,
    m: int,
    k_nn: int,
    dev: str,
    graph_type: str = "mutual",   # "mutual" or "ordinary"
    edge_weight: str = "jaccard", # "jaccard" or "unit"
    idx_pre: np.ndarray | None = None,
):
    n = len(xa)
    idx = idx_pre if idx_pre is not None else g._nearest(xa, k_nn, dev)
    a = csr_matrix((np.ones(n * k_nn, dtype=np.float32), (np.repeat(np.arange(n), k_nn), idx.ravel())), shape=(n, n))
    if graph_type == "mutual":
        adj = a.multiply(a.T).tocsr()
    elif graph_type == "ordinary":
        adj = ((a + a.T) > 0).astype(np.float32).tocsr()
    else:
        raise ValueError(graph_type)

    if edge_weight == "jaccard":
        b = a + identity(n, format="csr")
        ew = (b @ b.T).multiply(adj).tocsr()
        ew.data = ew.data / (2.0 * (k_nn + 1.0) - ew.data)
    elif edge_weight == "unit":
        ew = adj.astype(np.float32)
    else:
        raise ValueError(edge_weight)

    q = csr_matrix((np.ones(n, dtype=np.float32), (np.arange(n), lab)), shape=(n, m))
    w = (q.T @ ew @ q).tocsr()

    # Graph topology stats at prototype level (excluding self-loops)
    w_no_diag = w.copy()
    w_no_diag.setdiag(0.0)
    w_no_diag.eliminate_zeros()
    n_edges = int(w_no_diag.nnz // 2)
    deg = np.diff(w_no_diag.indptr)
    avg_deg = float(deg.mean())
    n_comp, _ = connected_components(w_no_diag, directed=False)
    n_iso = int((deg == 0).sum())
    stats = {
        "graph_edges": n_edges,
        "avg_degree": round(avg_deg, 3),
        "n_components": int(n_comp),
        "isolated_nodes": n_iso,
        "sample_edges": int(adj.nnz // 2),
    }
    return w, stats, idx


def controlled_merge(
    w: csr_matrix,
    size0: np.ndarray,
    total0: np.ndarray,
    k_known: int,
    n_free: int,
    m_min: int,
    n_lab: np.ndarray,
    room: np.ndarray | None,
    vol_mode: str = "full",       # "raw" | "external" | "full"
    lock_anchors: bool = True,
    y_all_gt: np.ndarray | None = None,
    lab_all: np.ndarray | None = None,
    num_classes: int | None = None,
    counts_gt: np.ndarray | None = None,
    log_events: bool = False,
):
    """Exact controlled merge with configurable vol_mode, lock_anchors, room, and optional offline merge audit."""
    t0 = time.time()
    m = len(size0)
    size = size0.astype(np.float64).copy()
    total = total0.astype(np.float64).copy()

    near = [dict() for _ in range(m)]
    for a in range(m):
        for q in range(w.indptr[a], w.indptr[a + 1]):
            b = int(w.indices[q])
            if b != a and w.data[q] > 0:
                near[a][b] = float(w.data[q])

    if vol_mode == "full":
        vol = np.asarray(w.sum(1)).ravel().astype(np.float64)
    elif vol_mode == "external":
        vol = np.array([sum(d.values()) for d in near], dtype=np.float64)
    elif vol_mode == "raw":
        vol = np.ones(m, dtype=np.float64)
    else:
        raise ValueError(vol_mode)

    def strength(a, b, v):
        if vol_mode == "raw":
            return v
        return v / max(min(vol[a], vol[b]), 1e-9)

    def is_pair_locked(a, b):
        return lock_anchors and (a < k_known) and (b < k_known)

    version = np.zeros(m, np.int64)
    alive = np.ones(m, bool)
    n_k_eff = k_known if lock_anchors else 0
    free = int((size[n_k_eff:] >= m_min).sum())
    target_free = n_free if lock_anchors else (k_known + n_free)

    # Optional offline GT histograms per node (ONLY for read-only merge audit; NEVER touches merge decisions!)
    gt_hist = None
    head_set = set()
    tail_set = set()
    if log_events and y_all_gt is not None and lab_all is not None and num_classes is not None:
        gt_hist = np.zeros((m, num_classes), dtype=np.int64)
        np.add.at(gt_hist, (lab_all, y_all_gt), 1)
        ord_c = np.argsort(-counts_gt, kind="stable")
        head_set = set(int(x) for x in ord_c[:num_classes // 3])
        tail_set = set(int(x) for x in ord_c[(2 * num_classes) // 3:])

    def dom_info(nid):
        h = gt_hist[nid]
        s = int(h.sum())
        if s == 0:
            return -1, 0.0
        dc = int(h.argmax())
        return dc, float(h[dc]) / float(s)

    event_rows = []
    n_rejected = 0
    n_fallback = 0
    steps = []
    count = [free]

    heap = []
    for a in range(m):
        for b, v in near[a].items():
            if a < b and not is_pair_locked(a, b):
                heap.append((-strength(a, b, v), a, b, 0, 0))
    heapq.heapify(heap)

    def record_event(step_idx, a, b, v_ab, sc_val, is_fb):
        if gt_hist is None:
            return
        dca, pa = dom_info(a)
        dcb, pb_ = dom_info(b)
        sa, sb = int(size[a]), int(size[b])
        if dca == dcb and dca in head_set:
            et = "1_head_consolidate"
        elif dca == dcb and dca in tail_set:
            et = "4_tail_consolidate"
        elif (dca in head_set and dcb in tail_set) or (dcb in head_set and dca in tail_set):
            et = "2_tail_to_head"
        elif ((a < k_known and dcb >= k_known and dcb in tail_set) or (b < k_known and dca >= k_known and dca in tail_set)) and dca != dcb:
            et = "3_novel_tail_to_anchor"
        elif dca != dcb:
            et = "5_other_cross_class"
        else:
            et = "0_same_other"
        ve_a = sum(near[a].values())
        ve_b = sum(near[b].values())
        event_rows.append([
            step_idx, a, b, sa, sb,
            round(v_ab, 5), round(float(vol[a]), 5), round(float(vol[b]), 5),
            round(ve_a, 5), round(ve_b, 5), round(sc_val, 5),
            int(a < k_known or b < k_known), int(is_fb),
            dca, round(pa, 3), dcb, round(pb_, 3), et
        ])

    def join(a, b, v_ab=0.0, sc_val=0.0, is_fb=False):
        nonlocal free
        if lock_anchors:
            if b < k_known or (a >= k_known and len(near[a]) < len(near[b])):
                a, b = b, a
        else:
            if len(near[a]) < len(near[b]):
                a, b = b, a
        record_event(len(steps), a, b, v_ab, sc_val, is_fb)
        if gt_hist is not None:
            gt_hist[a] += gt_hist[b]
        free -= sum((z >= n_k_eff) and size[z] >= m_min for z in (a, b))
        size[a] += size[b]
        total[a] += total[b]
        if vol_mode == "full":
            vol[a] += vol[b]
        alive[b] = False
        for z, v in near[b].items():
            if z != a:
                near[a][z] = near[a].get(z, 0.0) + v
                del near[z][b]
                near[z][a] = near[a][z]
        near[a].pop(b, None)
        near[b] = {}
        if vol_mode == "external":
            vol[a] = sum(near[a].values())
            vol[b] = 0.0
        version[a] += 1
        version[b] += 1
        free += (a >= n_k_eff) and (size[a] >= m_min)
        for z, v in near[a].items():
            if not is_pair_locked(a, z):
                i, j = min(a, z), max(a, z)
                heapq.heappush(heap, (-strength(a, z, v), i, j, version[i], version[j]))

    while heap:
        neg_sc, a, b, va, vb = heapq.heappop(heap)
        if not (alive[a] and alive[b]) or version[a] != va or version[b] != vb:
            continue
        if lock_anchors and room is not None and a < k_known and (size[a] + size[b] - n_lab[a] > room[a]):
            n_rejected += 1
            continue
        v_ab = near[a].get(b, 0.0)
        steps.append((a, b))
        join(a, b, v_ab=v_ab, sc_val=-neg_sc, is_fb=False)
        count.append(free)

    while free > target_free:
        ids = np.where(alive & ((size >= m_min) | (np.arange(m) < n_k_eff)))[0]
        if len(ids) <= target_free:
            break
        cm = g._l2(total[ids])
        sim = cm @ cm.T
        np.fill_diagonal(sim, -9.0)
        if lock_anchors:
            sim[np.ix_(ids < k_known, ids < k_known)] = -9.0
        i, j = np.unravel_index(sim.argmax(), sim.shape)
        if sim[i, j] <= -8.0:
            break
        a, b = sorted((int(ids[i]), int(ids[j])))
        n_fallback += 1
        steps.append((a, b))
        join(a, b, v_ab=0.0, sc_val=float(sim[i, j]), is_fb=True)
        count.append(free)

    count_arr = np.array(count)
    enough = np.where(count_arr >= target_free)[0]
    stop = int(enough[-1]) if len(enough) else int(np.where(count_arr == count_arr.max())[0][-1])

    size, total_r, parent, alive_r = size0.astype(np.float64).copy(), total0.astype(np.float64).copy(), np.arange(m), np.ones(m, bool)

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in steps[:stop]:
        a, b = root(a), root(b)
        if a == b:
            continue
        if lock_anchors and b < k_known:
            a, b = b, a
        size[a] += size[b]
        total_r[a] += total_r[b]
        parent[b], alive_r[b] = a, False

    keep = np.where(alive_r & ((np.arange(m) < n_k_eff) | (size >= m_min)))[0]
    centres = g._l2(total_r[keep])
    meta = {
        "n_rejected": n_rejected,
        "n_fallback": n_fallback,
        "stop_step": stop,
        "total_steps": len(steps),
        "runtime_s": round(time.time() - t0, 4),
        "n_kept": len(keep),
    }
    return centres, keep, meta, event_rows


def load_run_npz(fp: Path):
    with np.load(fp) as z:
        d = {n: z[n] for n in z.files}
    xl = ev.l2_norm(d["x_lab"]).astype(np.float32)
    yl = d["y_lab"].astype(np.int64)
    xu = ev.l2_norm(d["x_du"]).astype(np.float32)
    yu = d["y_du"].astype(np.int64)
    k = int(d["num_known"]) if "num_known" in d else int(yl.max()) + 1
    c = int(d["num_classes"]) if "num_classes" in d else int(max(yl.max(), yu.max())) + 1
    counts = np.bincount(np.concatenate([yl, yu]), minlength=c)
    has_test = ("x_test" in d) and not (d["x_test"].shape == d["x_du"].shape and np.array_equal(d["y_test"], d["y_du"]))
    xt = ev.l2_norm(d["x_test"]).astype(np.float32) if has_test else None
    yt = d["y_test"].astype(np.int64) if has_test else None
    logits_du = d["logits_du"] if "logits_du" in d else None
    logits_test = d["logits_test"] if ("logits_test" in d and has_test) else None
    return xl, yl, xu, yu, k, c, counts, xt, yt, logits_du, logits_test


def build_registry():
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
    for fk, v in frozen_map.items():
        if v[1].is_file():
            hit[fk] = v
    for d in sorted(RLCD_ROOT.iterdir()):
        if d.is_dir() and (d / "final_features.npz").is_file():
            parsed = score_rlcd_all.parse_run(d.name)
            if parsed is not None:
                ds, arm, s = parsed
                hit[(ds, arm, s)] = (d.name, d / "final_features.npz")
    return hit


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"[SAVED] {path} ({len(rows)} rows)", flush=True)


# =============================================================================
# E1: Direct Uniform Effect Failure-Mode Diagnosis
# =============================================================================
def run_e1(hit, dev: str):
    print("\n=== [E1] Direct Failure-Mode Diagnosis (Table A) ===", flush=True)
    rows = []
    targets = [
        ("in100", "BaCon"), ("in100", "SimGCD"), ("in100", "RLCD"), ("in100", "DINOv2 frozen"),
        ("c100ir100", "BaCon"), ("c100ir100", "SimGCD"), ("c100ir100", "RLCD"), ("c100ir100", "DINOv2 frozen"),
        ("herb", "BaCon"), ("herb", "SimGCD"), ("herb", "BaCon, 200 epochs"), ("herb", "SimGCD, 200 epochs"),
        ("cub", "BaCon"), ("cub", "SimGCD"),
    ]
    for ds, host in targets:
        for seed in (0, 1, 2):
            if (ds, host, seed) not in hit:
                continue
            rname, fp = hit[(ds, host, seed)]
            xl, yl, xu, yu, k, c, counts, *_ = load_run_npz(fp)
            n = len(xu)
            kk = max(4, int(round(g.K_FACTOR * np.sqrt(n / c))))
            m_min = max(g.M_MIN, int(round(kk / g.M_DIV)))
            n_lab = np.bincount(yl, minlength=k).astype(np.float64)
            xa = np.vstack([xl, xu])

            # 1 clustering seed (0) for paired comparison across all 6 methods
            p_km = ev.run_greedy_kmeans_gpu(xu, c, seed=0)
            p_ss = ev.run_sskm_gpu(xu, xl, yl, c, k, seed=0)
            micro = ev.run_greedy_kmeans_gpu(xu, min(n, g.MICRO * c), seed=0)
            p_cw5 = ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=micro, mode="cap_ward")["pred"]
            p_avg5, _ = pb.anchored_avg_linkage(xl, yl, xu, k, c, micro, g.ROOM[0] * n_lab + g.ROOM[1], m_min)

            mic = np.unique(micro, return_inverse=True)[1].reshape(-1)
            lab = np.concatenate([yl, k + mic])
            m = k + int(mic.max()) + 1
            size0 = np.bincount(lab, minlength=m)
            total0 = np.zeros((m, xu.shape[1]), np.float64)
            np.add.at(total0, lab, xa)
            w, _, _ = build_graph_w(xa, lab, m, kk, dev, "mutual", "jaccard")

            c_mng_m, _, _, _ = controlled_merge(w, size0, total0, k, c - k, m_min, n_lab, None, "full", True)
            p_mng_m = (xu @ c_mng_m.T).argmax(1)

            c_mng_50, _, _, _ = controlled_merge(w, size0, total0, k, c - k, m_min, n_lab, g.ROOM[0] * n_lab + g.ROOM[1], "full", True)
            p_mng_50 = (xu @ c_mng_50.T).argmax(1)

            ratios = [int((p_mng_m == a).sum()) / float(n_lab[a]) for a in range(k) if n_lab[a] >= 3]
            r2p = float(np.clip(np.median(ratios) if ratios else 1.0, 0.1, 10.0))
            c_mng_2p, _, _, _ = controlled_merge(w, size0, total0, k, c - k, m_min, n_lab, g.ROOM[0] * r2p * n_lab + g.ROOM[1], "full", True)
            p_mng_2p = (xu @ c_mng_2p.T).argmax(1)

            for mname, pred in [
                ("k-means", p_km), ("SSKM", p_ss), ("CW-5C", p_cw5),
                ("AvgLink-5C", p_avg5), ("MNG-", p_mng_m), ("MNG-50/50", p_mng_50), ("MNG-2p", p_mng_2p),
            ]:
                met = rich_eval(yu, pred, k, c, counts)
                rows.append({"dataset": ds, "host": host, "seed": seed, "run": rname, "method": mname, "r_2p": round(r2p, 4) if mname == "MNG-2p" else "", **met})

            # Save seed-0 contingency summary & sorted cluster sizes for Fig A
            if seed == 0 and ds in ("in100", "c100ir100", "herb") and host in ("BaCon", "BaCon, 200 epochs"):
                np.savez_compressed(
                    CAMP_DIR / "predictions" / f"e1_{ds}_{host.replace(', ','_').replace(' ','_')}_s0.npz",
                    y_true=yu, counts=counts, k=k, c=c,
                    p_km=p_km, p_ss=p_ss, p_cw5=p_cw5, p_avg5=p_avg5, p_mng_m=p_mng_m, p_mng_2p=p_mng_2p,
                )
            print(f"  E1 done {ds:9s} {host:18s} s{seed}", flush=True)
    write_csv(CAMP_DIR / "data" / "e1_uniform_effect.csv", rows)


# =============================================================================
# E2: Controlled Graph / Linkage Ablation (G0..G7)
# =============================================================================
def run_e2(hit, dev: str):
    print("\n=== [E2] Controlled Graph / Linkage Ablation G0..G7 (Table B) ===", flush=True)
    rows = []
    targets = [
        ("in100", "BaCon"), ("in100", "SimGCD"), ("in100", "RLCD"), ("in100", "DINOv2 frozen"),
        ("c100ir100", "BaCon"), ("c100ir100", "SimGCD"), ("c100ir100", "RLCD"),
        ("cub", "BaCon"), ("cub", "SimGCD"), ("cub", "RLCD"),
        ("cars", "BaCon"), ("cars", "SimGCD"),
    ]
    configs = [
        ("G1", "ordinary", "unit", "raw"),
        ("G2", "mutual",   "unit", "raw"),
        ("G3", "ordinary", "unit", "full"),
        ("G4", "mutual",   "unit", "full"),
        ("G5", "ordinary", "jaccard", "full"),
        ("G6", "mutual",   "jaccard", "full"),
        ("G7", "mutual",   "jaccard", "raw"),
    ]
    for ds, host in targets:
        for seed in (0, 1, 2):
            if (ds, host, seed) not in hit:
                continue
            rname, fp = hit[(ds, host, seed)]
            xl, yl, xu, yu, k, c, counts, *_ = load_run_npz(fp)
            n = len(xu)
            kk = max(4, int(round(g.K_FACTOR * np.sqrt(n / c))))
            m_min = max(g.M_MIN, int(round(kk / g.M_DIV)))
            n_lab = np.bincount(yl, minlength=k).astype(np.float64)
            room = g.ROOM[0] * n_lab + g.ROOM[1]
            xa = np.vstack([xl, xu])

            micro = ev.run_greedy_kmeans_gpu(xu, min(n, g.MICRO * c), seed=0)
            mic = np.unique(micro, return_inverse=True)[1].reshape(-1)
            lab = np.concatenate([yl, k + mic])
            m = k + int(mic.max()) + 1
            size0 = np.bincount(lab, minlength=m)
            total0 = np.zeros((m, xu.shape[1]), np.float64)
            np.add.at(total0, lab, xa)

            # G0: AvgLink-5C on EXACT same micros, anchors, room
            t0 = time.time()
            p0, _ = pb.anchored_avg_linkage(xl, yl, xu, k, c, micro, room, m_min)
            dt0 = time.time() - t0
            met0 = rich_eval(yu, p0, k, c, counts)
            rows.append({
                "dataset": ds, "host": host, "seed": seed, "id": "G0",
                "graph": "cosine", "weight": "mean_cos", "score": "cosine",
                "graph_edges": "N/A", "avg_degree": "N/A", "n_components": "N/A",
                "isolated_nodes": "N/A", "fallback_merges": "N/A", "rejected_merges": "N/A",
                "runtime_s": round(dt0, 4), **met0,
            })

            # Reuse exact k-NN index across all 4 graphs
            idx_pre = g._nearest(xa, kk, dev)
            w_cache = {}
            for gt in ("ordinary", "mutual"):
                for ew in ("unit", "jaccard"):
                    w_cache[(gt, ew)] = build_graph_w(xa, lab, m, kk, dev, gt, ew, idx_pre=idx_pre)[:2]

            for cid, gt, ew, vm in configs:
                w, gstat = w_cache[(gt, ew)]
                cent, _, meta, _ = controlled_merge(w, size0, total0, k, c - k, m_min, n_lab, room, vm, True)
                pred = (xu @ cent.T).argmax(1)
                met = rich_eval(yu, pred, k, c, counts)
                rows.append({
                    "dataset": ds, "host": host, "seed": seed, "id": cid,
                    "graph": gt, "weight": ew, "score": vm,
                    "graph_edges": gstat["graph_edges"], "avg_degree": gstat["avg_degree"],
                    "n_components": gstat["n_components"], "isolated_nodes": gstat["isolated_nodes"],
                    "fallback_merges": meta["n_fallback"], "rejected_merges": meta["n_rejected"],
                    "runtime_s": meta["runtime_s"], **met,
                })
            print(f"  E2 done {ds:9s} {host:15s} s{seed}", flush=True)
    write_csv(CAMP_DIR / "data" / "e2_graph_ablation.csv", rows)


# =============================================================================
# E4: Direct Volume-Mechanism Ablation (3x2) + Merge-Event Audit
# =============================================================================
def run_e4(hit, dev: str):
    print("\n=== [E4] Volume-Mechanism Ablation (3x2) & Merge-Event Audit (Table D) ===", flush=True)
    rows = []
    edge_score_rows = []
    targets = [
        ("in100", "BaCon"), ("in100", "SimGCD"),
        ("c100ir100", "BaCon"), ("c100ir100", "SimGCD"),
        ("cub", "BaCon"), ("cub", "SimGCD"),
    ]
    for ds, host in targets:
        for seed in (0, 1, 2):
            if (ds, host, seed) not in hit:
                continue
            rname, fp = hit[(ds, host, seed)]
            xl, yl, xu, yu, k, c, counts, *_ = load_run_npz(fp)
            n = len(xu)
            kk = max(4, int(round(g.K_FACTOR * np.sqrt(n / c))))
            m_min = max(g.M_MIN, int(round(kk / g.M_DIV)))
            n_lab = np.bincount(yl, minlength=k).astype(np.float64)
            room_on = g.ROOM[0] * n_lab + g.ROOM[1]
            xa = np.vstack([xl, xu])
            y_all = np.concatenate([yl, yu])

            micro = ev.run_greedy_kmeans_gpu(xu, min(n, g.MICRO * c), seed=0)
            mic = np.unique(micro, return_inverse=True)[1].reshape(-1)
            lab = np.concatenate([yl, k + mic])
            m = k + int(mic.max()) + 1
            size0 = np.bincount(lab, minlength=m)
            total0 = np.zeros((m, xu.shape[1]), np.float64)
            np.add.at(total0, lab, xa)
            w, _, _ = build_graph_w(xa, lab, m, kk, dev, "mutual", "jaccard")

            # Candidate edge score distribution (same-class vs cross-class, Head/Tail) on seed 0
            if seed == 0:
                gt_hist0 = np.zeros((m, c), np.int64)
                np.add.at(gt_hist0, (lab, y_all), 1)
                dom0 = gt_hist0.argmax(1)
                ord_c = np.argsort(-counts, kind="stable")
                head_s = set(int(x) for x in ord_c[:c // 3])
                tail_s = set(int(x) for x in ord_c[(2 * c) // 3:])
                vol_full = np.asarray(w.sum(1)).ravel().astype(np.float64)
                w_nd = w.copy(); w_nd.setdiag(0.0); w_nd.eliminate_zeros()
                vol_ext = np.asarray(w_nd.sum(1)).ravel().astype(np.float64)
                coo = w_nd.tocoo()
                for a_i, b_i, v_i in zip(coo.row, coo.col, coo.data):
                    if a_i >= b_i:
                        continue
                    same = int(dom0[a_i] == dom0[b_i])
                    grp = "tail" if (int(dom0[a_i]) in tail_s or int(dom0[b_i]) in tail_s) else ("head" if (int(dom0[a_i]) in head_s or int(dom0[b_i]) in head_s) else "med")
                    edge_score_rows.append({
                        "dataset": ds, "host": host, "group": grp, "same_class": same,
                        "raw_w": round(float(v_i), 5),
                        "sc_ext": round(float(v_i / max(min(vol_ext[a_i], vol_ext[b_i]), 1e-9)), 5),
                        "sc_full": round(float(v_i / max(min(vol_full[a_i], vol_full[b_i]), 1e-9)), 5),
                    })

            for vol_mode in ("raw", "external", "full"):
                for r_flag, r_arr in (("off", None), ("on", room_on)):
                    do_log = (seed == 0)
                    cent, _, meta, ev_rows = controlled_merge(
                        w, size0, total0, k, c - k, m_min, n_lab, r_arr, vol_mode, True,
                        y_all_gt=y_all if do_log else None, lab_all=lab if do_log else None,
                        num_classes=c if do_log else None, counts_gt=counts if do_log else None,
                        log_events=do_log,
                    )
                    pred = (xu @ cent.T).argmax(1)
                    met = rich_eval(yu, pred, k, c, counts)
                    ev_counts = defaultdict(int)
                    ev_samples = defaultdict(int)
                    if ev_rows:
                        ev_hdr = ["step", "a", "b", "size_a", "size_b", "W_ab", "vol_a", "vol_b", "vol_ext_a", "vol_ext_b", "score", "has_anchor", "is_fb", "dom_a", "pur_a", "dom_b", "pur_b", "event_type"]
                        # Save compressed merge log for seed 0
                        mlog_p = CAMP_DIR / "merge_logs" / f"e4_{ds}_{host}_s0_{vol_mode}_room{r_flag}.csv.gz"
                        with gzip.open(mlog_p, "wt", newline="", encoding="utf-8") as gz:
                            wr = csv.writer(gz)
                            wr.writerow(ev_hdr)
                            wr.writerows(ev_rows)
                        # Summarize up to cut step
                        for er in ev_rows[:meta["stop_step"]]:
                            et = er[-1]
                            ev_counts[et] += 1
                            ev_samples[et] += min(int(er[3]), int(er[4]))
                    rows.append({
                        "dataset": ds, "host": host, "seed": seed, "vol_mode": vol_mode, "room": r_flag,
                        "n_rejected": meta["n_rejected"], "n_fallback": meta["n_fallback"],
                        "stop_step": meta["stop_step"],
                        "ev_head_ok": ev_counts["1_head_consolidate"],
                        "ev_tail_to_head": ev_counts["2_tail_to_head"],
                        "ev_novtail_to_anchor": ev_counts["3_novel_tail_to_anchor"],
                        "ev_tail_ok": ev_counts["4_tail_consolidate"],
                        "ev_other_cross": ev_counts["5_other_cross_class"],
                        "samp_tail_to_head": ev_samples["2_tail_to_head"],
                        **met,
                    })
            print(f"  E4 done {ds:9s} {host:8s} s{seed}", flush=True)
    write_csv(CAMP_DIR / "data" / "e4_volume_ablation.csv", rows)
    write_csv(CAMP_DIR / "data" / "e4_candidate_edge_scores.csv", edge_score_rows)


# =============================================================================
# E5A, E5B, E5C: Anchor Lock/Room, (beta, delta) Sensitivity, Ratio Stress-Test
# =============================================================================
def run_e5(hit, dev: str):
    print("\n=== [E5A] Anchor Lock & Room Isolation ===", flush=True)
    e5a_rows = []
    for ds, host in (("in100", "BaCon"), ("in100", "SimGCD"), ("in100", "SelEx"), ("c100ir100", "BaCon"), ("c100ir100", "SimGCD"), ("c100ir100", "SelEx"), ("cub", "BaCon")):
        for seed in (0, 1, 2):
            if (ds, host, seed) not in hit:
                continue
            xl, yl, xu, yu, k, c, counts, *_ = load_run_npz(hit[(ds, host, seed)][1])
            n = len(xu)
            kk = max(4, int(round(g.K_FACTOR * np.sqrt(n / c))))
            m_min = max(g.M_MIN, int(round(kk / g.M_DIV)))
            n_lab = np.bincount(yl, minlength=k).astype(np.float64)
            xa = np.vstack([xl, xu])
            micro = ev.run_greedy_kmeans_gpu(xu, min(n, g.MICRO * c), seed=0)
            mic = np.unique(micro, return_inverse=True)[1].reshape(-1)
            lab = np.concatenate([yl, k + mic])
            m = k + int(mic.max()) + 1
            size0 = np.bincount(lab, minlength=m)
            total0 = np.zeros((m, xu.shape[1]), np.float64)
            np.add.at(total0, lab, xa)
            w, _, idx_pre = build_graph_w(xa, lab, m, kk, dev, "mutual", "jaccard")
            r_link, _ = pb.estimate_known_ratio(idx_pre, yl, k)

            # K0: lock off, room off
            c0, _, m0, _ = controlled_merge(w, size0, total0, k, c - k, m_min, n_lab, None, "full", lock_anchors=False)
            p0 = (xu @ c0.T).argmax(1)
            # K1: lock on, room off (MNG-)
            c1, _, m1, _ = controlled_merge(w, size0, total0, k, c - k, m_min, n_lab, None, "full", lock_anchors=True)
            p1 = (xu @ c1.T).argmax(1)
            # K2: lock on, fixed 50/50
            c2, _, m2, _ = controlled_merge(w, size0, total0, k, c - k, m_min, n_lab, g.ROOM[0] * n_lab + g.ROOM[1], "full", lock_anchors=True)
            p2 = (xu @ c2.T).argmax(1)
            # K3: lock on, Eq.8 link-ratio
            c3, _, m3, _ = controlled_merge(w, size0, total0, k, c - k, m_min, n_lab, g.ROOM[0] * r_link * n_lab + g.ROOM[1], "full", lock_anchors=True)
            p3 = (xu @ c3.T).argmax(1)
            # K4: lock on, Two-Pass r_2p
            ratios = [int((p1 == a).sum()) / float(n_lab[a]) for a in range(k) if n_lab[a] >= 3]
            r_2p = float(np.clip(np.median(ratios) if ratios else 1.0, 0.1, 10.0))
            c4, _, m4, _ = controlled_merge(w, size0, total0, k, c - k, m_min, n_lab, g.ROOM[0] * r_2p * n_lab + g.ROOM[1], "full", lock_anchors=True)
            p4 = (xu @ c4.T).argmax(1)

            for vid, pred, meta, rv in [
                ("K0_no_lock", p0, m0, "none"), ("K1_MNG-", p1, m1, "inf"),
                ("K2_fixed_50_50", p2, m2, 1.0), ("K3_link_ratio", p3, m3, round(r_link, 3)),
                ("K4_two_pass", p4, m4, round(r_2p, 3)),
            ]:
                met = rich_eval(yu, pred, k, c, counts)
                occ = float((pred < k).mean() * 100.0) if vid != "K0_no_lock" else float("nan")
                contam = float(((pred < k) & (yu >= k)).sum() / max(1, (pred < k).sum()) * 100.0) if vid != "K0_no_lock" else float("nan")
                e5a_rows.append({"dataset": ds, "host": host, "seed": seed, "variant": vid, "r_used": rv,
                                 "n_rejected": meta["n_rejected"], "known_occ_pct": round(occ, 2),
                                 "known_contam_pct": round(contam, 2), **met})
    write_csv(CAMP_DIR / "data" / "e5a_anchor_isolation.csv", e5a_rows)

    print("\n=== [E5B] Hyperparameter Sensitivity (beta, delta) ===", flush=True)
    e5b_rows = []
    betas = [1.0, 1.25, 1.5, 2.0, 3.0]
    deltas = [0.0, 5.0, 10.0]
    for ds, host in (("in100", "BaCon"), ("in100", "SimGCD"), ("c100ir100", "BaCon"), ("c100ir100", "SimGCD"), ("cub", "BaCon"), ("cub", "SimGCD")):
        is_dev = 1 if (ds, host) in {("c100ir100", "BaCon"), ("cub", "BaCon")} else 0
        for seed in (0, 1, 2):
            if (ds, host, seed) not in hit:
                continue
            xl, yl, xu, yu, k, c, counts, *_ = load_run_npz(hit[(ds, host, seed)][1])
            n = len(xu)
            kk = max(4, int(round(g.K_FACTOR * np.sqrt(n / c))))
            m_min = max(g.M_MIN, int(round(kk / g.M_DIV)))
            n_lab = np.bincount(yl, minlength=k).astype(np.float64)
            xa = np.vstack([xl, xu])
            micro = ev.run_greedy_kmeans_gpu(xu, min(n, g.MICRO * c), seed=0)
            mic = np.unique(micro, return_inverse=True)[1].reshape(-1)
            lab = np.concatenate([yl, k + mic])
            m = k + int(mic.max()) + 1
            size0 = np.bincount(lab, minlength=m)
            total0 = np.zeros((m, xu.shape[1]), np.float64)
            np.add.at(total0, lab, xa)
            w, _, _ = build_graph_w(xa, lab, m, kk, dev, "mutual", "jaccard")

            # Pass 1 for Two-Pass r_2p
            c1, _, _, _ = controlled_merge(w, size0, total0, k, c - k, m_min, n_lab, None, "full", True)
            p1 = (xu @ c1.T).argmax(1)
            met_inf = rich_eval(yu, p1, k, c, counts)
            e5b_rows.append({"dataset": ds, "host": host, "seed": seed, "is_dev_set": is_dev, "beta": "inf", "delta": 0.0, "n_rejected": 0, **met_inf})
            ratios = [int((p1 == a).sum()) / float(n_lab[a]) for a in range(k) if n_lab[a] >= 3]
            r_2p = float(np.clip(np.median(ratios) if ratios else 1.0, 0.1, 10.0))

            for b in betas:
                for dl in deltas:
                    rm = b * (r_2p * n_lab) + dl
                    cc, _, mm, _ = controlled_merge(w, size0, total0, k, c - k, m_min, n_lab, rm, "full", True)
                    pp = (xu @ cc.T).argmax(1)
                    met = rich_eval(yu, pp, k, c, counts)
                    e5b_rows.append({"dataset": ds, "host": host, "seed": seed, "is_dev_set": is_dev, "beta": b, "delta": dl, "n_rejected": mm["n_rejected"], **met})
        print(f"  E5B done {ds:9s} {host:8s}", flush=True)
    write_csv(CAMP_DIR / "data" / "e5b_room_sensitivity.csv", e5b_rows)

    print("\n=== [E5C] Split-Ratio Stress Test (BaCon + Failure Hosts SelEx/SimGCD) + Estimator Diagnostics ===", flush=True)
    e5c_rows = []
    est_rows = []
    stress_targets = [
        ("in100", "BaCon"), ("c100ir100", "BaCon"),
        ("in100", "SelEx"), ("c100ir100", "SimGCD"),
    ]
    for ds, host in stress_targets:
        for seed in (0, 1, 2):
            if (ds, host, seed) not in hit:
                continue
            xl_all, yl_all, xu_all, yu_all, k, c, counts, *_ = load_run_npz(hit[(ds, host, seed)][1])
            known_mask_du = yu_all < k

            # Estimator failure diagnosis at native 1.0x ratio (seed 0 logged per class)
            if seed == 0:
                n_l = len(yl_all)
                kk0 = max(4, int(round(g.K_FACTOR * np.sqrt(len(xu_all) / c))))
                xa0 = np.vstack([xl_all, xu_all])
                idx0 = g._nearest(xa0, kk0, dev)
                a0 = csr_matrix((np.ones(len(xa0) * kk0, np.float32), (np.repeat(np.arange(len(xa0)), kk0), idx0.ravel())), shape=(len(xa0), len(xa0)))
                mut0 = a0.multiply(a0.T).tocsr()
                micro0 = ev.run_greedy_kmeans_gpu(xu_all, min(len(xu_all), g.MICRO * c), seed=0)
                mic0 = np.unique(micro0, return_inverse=True)[1].reshape(-1)
                lab0 = np.concatenate([yl_all, k + mic0])
                m0 = k + int(mic0.max()) + 1
                sz0 = np.bincount(lab0, minlength=m0)
                tt0 = np.zeros((m0, xu_all.shape[1]), np.float64); np.add.at(tt0, lab0, xa0)
                w0, _, _ = build_graph_w(xa0, lab0, m0, kk0, dev, "mutual", "jaccard", idx_pre=idx0)
                nl0 = np.bincount(yl_all, minlength=k).astype(np.float64)
                cp1, _, _, _ = controlled_merge(w0, sz0, tt0, k, c - k, max(g.M_MIN, int(round(kk0 / g.M_DIV))), nl0, None, "full", True)
                pp1 = (xu_all @ cp1.T).argmax(1)

                for cls in range(k):
                    id_l = np.where(yl_all == cls)[0]
                    id_u_gt = np.where(yu_all == cls)[0]
                    if len(id_l) < 2:
                        continue
                    sub = mut0[id_l]
                    l_ll = float(sub[:, id_l].sum())
                    l_lu = float(sub[:, n_l:].sum())
                    l_lu_same = float(sub[:, n_l + id_u_gt].sum()) if len(id_u_gt) else 0.0
                    id_u_nov = np.where(yu_all >= k)[0]
                    l_lu_nov = float(sub[:, n_l + id_u_nov].sum()) if len(id_u_nov) else 0.0
                    r_link_c = ((len(id_l) - 1.0) / len(id_l)) * (l_lu / l_ll) if l_ll > 0 else float("nan")
                    r_2p_c = float((pp1 == cls).sum()) / float(len(id_l))
                    true_r_c = float(len(id_u_gt)) / float(len(id_l))
                    # Within-class cosine compactness D_L vs D_U known
                    cl = xl_all[id_l]; cl_m = g._l2(cl.mean(0, keepdims=True))[0]
                    comp_dl = float((cl @ cl_m).mean())
                    if len(id_u_gt) >= 1:
                        cu = xu_all[id_u_gt]; cu_m = g._l2(cu.mean(0, keepdims=True))[0]
                        comp_du = float((cu @ cu_m).mean())
                    else:
                        comp_du = float("nan")
                    est_rows.append({
                        "dataset": ds, "host": host, "cls": cls, "n_lab": len(id_l), "n_u_gt": len(id_u_gt),
                        "true_r": round(true_r_c, 3), "L_LL": l_ll, "L_LU": l_lu,
                        "L_LU_same_known": l_lu_same, "L_LU_novel": l_lu_nov,
                        "r_link_raw": round(r_link_c, 3) if np.isfinite(r_link_c) else "",
                        "r_2p_raw": round(r_2p_c, 3),
                        "comp_DL": round(comp_dl, 4), "comp_DU_known": round(comp_du, 4) if np.isfinite(comp_du) else "",
                    })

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
                    keep_l, move_u = [], []
                    for cls in range(k):
                        ci = np.where(yl_all == cls)[0]
                        if len(ci) > 0:
                            if rat <= 2.0:
                                take = max(1, int(round(len(ci) / rat)))
                                ch = set(rng.choice(ci, size=min(take, len(ci)), replace=False).tolist())
                                keep_l.extend(sorted(ch))
                            else:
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
                n = len(xu)
                kk = max(4, int(round(g.K_FACTOR * np.sqrt(n / c))))
                m_min = max(g.M_MIN, int(round(kk / g.M_DIV)))
                n_lab = np.bincount(yl, minlength=k).astype(np.float64)
                xa = np.vstack([xl, xu])

                p_km = ev.run_greedy_kmeans_gpu(xu, c, seed=0)
                p_ss = ev.run_sskm_gpu(xu, xl, yl, c, k, seed=0)
                micro = ev.run_greedy_kmeans_gpu(xu, min(n, g.MICRO * c), seed=0)
                p_cw5 = ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=micro, mode="cap_ward")["pred"]

                mic = np.unique(micro, return_inverse=True)[1].reshape(-1)
                lab = np.concatenate([yl, k + mic])
                m = k + int(mic.max()) + 1
                size0 = np.bincount(lab, minlength=m)
                total0 = np.zeros((m, xu.shape[1]), np.float64)
                np.add.at(total0, lab, xa)
                w, _, idx_pre = build_graph_w(xa, lab, m, kk, dev, "mutual", "jaccard")
                r_link, _ = pb.estimate_known_ratio(idx_pre, yl, k)

                c_mng_m, _, _, _ = controlled_merge(w, size0, total0, k, c - k, m_min, n_lab, None, "full", True)
                p_mng_m = (xu @ c_mng_m.T).argmax(1)
                ratios = [int((p_mng_m == a).sum()) / float(n_lab[a]) for a in range(k) if n_lab[a] >= 3]
                r_2p = float(np.clip(np.median(ratios) if ratios else 1.0, 0.1, 10.0))

                c_50, _, _, _ = controlled_merge(w, size0, total0, k, c - k, m_min, n_lab, g.ROOM[0] * n_lab + g.ROOM[1], "full", True)
                p_50 = (xu @ c_50.T).argmax(1)
                c_lk, _, _, _ = controlled_merge(w, size0, total0, k, c - k, m_min, n_lab, g.ROOM[0] * r_link * n_lab + g.ROOM[1], "full", True)
                p_lk = (xu @ c_lk.T).argmax(1)
                c_2p, _, _, _ = controlled_merge(w, size0, total0, k, c - k, m_min, n_lab, g.ROOM[0] * r_2p * n_lab + g.ROOM[1], "full", True)
                p_2p = (xu @ c_2p.T).argmax(1)
                # Oracle room (ANALYSIS-ONLY! never headline baseline)
                c_or, _, _, _ = controlled_merge(w, size0, total0, k, c - k, m_min, n_lab, g.ROOM[0] * true_r * n_lab + g.ROOM[1], "full", True)
                p_or = (xu @ c_or.T).argmax(1)

                for mn, pr, re_s in [
                    ("k-means", p_km, ""), ("SSKM", p_ss, ""), ("CW-5C", p_cw5, ""),
                    ("MNG-", p_mng_m, "inf"), ("MNG-50/50", p_50, 1.0),
                    ("MNG-link", p_lk, round(r_link, 3)), ("MNG-2p", p_2p, round(r_2p, 3)),
                    ("Oracle_room_ONLY", p_or, round(true_r, 3)),
                ]:
                    met = rich_eval(yu, pr, k, c, counts)
                    e5c_rows.append({
                        "dataset": ds, "host": host, "seed": seed, "target_ratio": rat,
                        "true_r": round(true_r, 4), "N_du": n, "method": mn,
                        "r_est": re_s, **met,
                    })
        print(f"  E5C done {ds:9s} {host:8s}", flush=True)
    write_csv(CAMP_DIR / "data" / "e5c_stress_all_hosts.csv", e5c_rows)
    write_csv(CAMP_DIR / "estimator_logs" / "e5c_per_class_estimator_diag.csv", est_rows)


# =============================================================================
# E6C (ep 0 & final): Embedding Geometry Diagnostics Independent of Clustering
# =============================================================================
def geometry_diagnostics(xl, yl, xu, yu, k, c, counts, dev: str, k_nn: int = 15):
    """Compute k-NN purity, mutual k-NN edge purity, Novel->Known neighbor frac,
    within/between cosine distance, D_L vs D_U-Known compactness, and 5C micro purity."""
    xa = np.vstack([xl, xu])
    ya = np.concatenate([yl, yu])
    n_l = len(xl)
    n_u = len(xu)

    idx = g._nearest(xa, k_nn, dev)
    # 1. Per-sample k-NN purity (on D_U samples, neighbors in all of D_L+D_U excluding self)
    nbr_y = ya[idx]
    same = (nbr_y == ya[:, None]).astype(np.float32)
    du_same = same[n_l:].mean(axis=1)
    du_n2k = (nbr_y[n_l:] < k).mean(axis=1)

    ord_c = np.argsort(-counts, kind="stable")
    t1, t2 = c // 3, (2 * c) // 3
    head_c, med_c, tail_c = ord_c[:t1], ord_c[t1:t2], ord_c[t2:]
    pca_knn = np.array([float(du_same[yu == cls].mean()) if (yu == cls).any() else np.nan for cls in range(c)])
    nov_m = yu >= k

    # 2. Mutual k-NN same-class edge purity & cross K/N connectivity
    a_sp = csr_matrix((np.ones(len(xa) * k_nn, np.float32), (np.repeat(np.arange(len(xa)), k_nn), idx.ravel())), shape=(len(xa), len(xa)))
    mut = a_sp.multiply(a_sp.T).tocoo()
    msk = mut.row < mut.col
    r_m, c_m = mut.row[msk], mut.col[msk]
    mut_same = float((ya[r_m] == ya[c_m]).mean()) * 100.0 if len(r_m) else float("nan")
    mut_cross_kn = float(((ya[r_m] < k) != (ya[c_m] < k)).mean()) * 100.0 if len(r_m) else float("nan")
    mut_same_novel = float((ya[r_m][ya[r_m] >= k] == ya[c_m][ya[r_m] >= k]).mean()) * 100.0 if (ya[r_m] >= k).any() else float("nan")

    # 3. Within-class vs between-class cosine distance & D_L vs D_U-Known compactness
    cents = np.zeros((c, xu.shape[1]), np.float32)
    within_d = np.full(c, np.nan)
    comp_dl_list, comp_du_list = [], []
    for cls in range(c):
        m_u = (yu == cls)
        if m_u.any():
            cu = xu[m_u]
            mu = g._l2(cu.mean(0, keepdims=True))[0]
            cents[cls] = mu
            within_d[cls] = float((1.0 - (cu @ mu)).mean())
            if cls < k:
                m_l = (yl == cls)
                if m_l.any():
                    cl = xl[m_l]
                    ml = g._l2(cl.mean(0, keepdims=True))[0]
                    comp_dl_list.append(float((cl @ ml).mean()))
                    comp_du_list.append(float((cu @ mu).mean()))
    sim_cc = cents @ cents.T
    np.fill_diagonal(sim_cc, -9.0)
    nn_bet_d = 1.0 - sim_cc.max(axis=1)  # cosine distance to closest other class centroid
    margin = nn_bet_d - within_d

    # 4. Initial 5C micro-prototype purity & class coverage
    micro = ev.run_greedy_kmeans_gpu(xu, min(n_u, g.MICRO * c), seed=0)
    um, mi = np.unique(micro, return_inverse=True)
    pur_sum, covered = 0, set()
    for pi in range(len(um)):
        mm = (mi == pi)
        hh = np.bincount(yu[mm], minlength=c)
        pur_sum += int(hh.max())
        covered.add(int(hh.argmax()))
    micro_pur = 100.0 * float(pur_sum) / float(n_u)
    micro_cov = 100.0 * float(len(covered)) / float(c)

    return {
        "knn_pur_macro": round(100.0 * float(np.nanmean(pca_knn)), 2),
        "knn_pur_old": round(100.0 * float(np.nanmean(pca_knn[:k])), 2),
        "knn_pur_new": round(100.0 * float(np.nanmean(pca_knn[k:])), 2),
        "knn_pur_head": round(100.0 * float(np.nanmean(pca_knn[head_c])), 2),
        "knn_pur_tail": round(100.0 * float(np.nanmean(pca_knn[tail_c])), 2),
        "nov_to_kn_nbr_pct": round(100.0 * float(du_n2k[nov_m].mean()), 2) if nov_m.any() else float("nan"),
        "mut_edge_purity": round(mut_same, 2),
        "mut_cross_kn_pct": round(mut_cross_kn, 2),
        "mut_novel_purity": round(mut_same_novel, 2),
        "within_cos_dist": round(float(np.nanmean(within_d)), 4),
        "within_cos_head": round(float(np.nanmean(within_d[head_c])), 4),
        "within_cos_tail": round(float(np.nanmean(within_d[tail_c])), 4),
        "between_nn_dist": round(float(np.nanmean(nn_bet_d)), 4),
        "sep_margin_all": round(float(np.nanmean(margin)), 4),
        "sep_margin_new": round(float(np.nanmean(margin[k:])), 4),
        "comp_DL": round(float(np.mean(comp_dl_list)), 4) if comp_dl_list else float("nan"),
        "comp_DU_known": round(float(np.mean(comp_du_list)), 4) if comp_du_list else float("nan"),
        "DL_DU_comp_ratio": round(float(np.mean(comp_dl_list) / max(1e-9, np.mean(comp_du_list))), 4) if comp_dl_list else float("nan"),
        "micro5c_purity": round(micro_pur, 2),
        "micro5c_cov": round(micro_cov, 2),
    }


def run_e6c(hit, dev: str):
    print("\n=== [E6C] Representation Geometry Diagnostics (Ep 0 vs Final Trained Hosts) ===", flush=True)
    rows = []
    for ds in ("in100", "c100ir100", "herb", "cars", "air", "cub"):
        for host in ("DINOv2 frozen", "BaCon", "SimGCD", "SelEx", "RLCD"):
            seeds = (0,) if host == "DINOv2 frozen" else (0, 1, 2)
            for s in seeds:
                if (ds, host, s) not in hit:
                    continue
                rname, fp = hit[(ds, host, s)]
                xl, yl, xu, yu, k, c, counts, *_ = load_run_npz(fp)
                geom = geometry_diagnostics(xl, yl, xu, yu, k, c, counts, dev, k_nn=15)
                rows.append({"dataset": ds, "host": host, "seed": s, "run": rname, **geom})
                print(f"  E6C done {ds:9s} {host:14s} s{s} | kNN={geom['knn_pur_macro']:.1f} new={geom['knn_pur_new']:.1f} compR={geom['DL_DU_comp_ratio']:.3f}", flush=True)
    write_csv(CAMP_DIR / "data" / "e6c_geometry_ep0_vs_final.csv", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="e1,e2,e4,e5,e6c", help="comma-separated subset")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[CAMPAIGN] device={dev}, tasks={a.tasks}", flush=True)
    hit = build_registry()
    print(f"[CAMPAIGN] total feature caches indexed: {len(hit)}", flush=True)
    todo = {x.strip().lower() for x in a.tasks.split(",")}
    if "e1" in todo:
        run_e1(hit, dev)
    if "e2" in todo:
        run_e2(hit, dev)
    if "e4" in todo:
        run_e4(hit, dev)
    if "e5" in todo:
        run_e5(hit, dev)
    if "e5bc" in todo:
        # Skip E5A if already saved
        old_e5a = CAMP_DIR / "data" / "e5a_anchor_isolation.csv"
        if old_e5a.is_file():
            orig_run_e5 = run_e5
        run_e5(hit, dev)
    if "e6c" in todo:
        run_e6c(hit, dev)
    print("\n[CAMPAIGN] ALL REQUESTED LOCAL TASKS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
