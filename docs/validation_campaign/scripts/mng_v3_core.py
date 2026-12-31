"""Locked IJCAI-27 v3 post-hoc grouping core (ZERO edits to mng_group.py).

Implements:
  1. mng_twopass_s: LOCKED dispersion-adaptive Two-Pass MNG:
     - Pass 1 (MNG-, R_a = +inf) using exact same 5C micros, mutual k-NN Jaccard graph W,
       anchor-anchor lock, cosine fallback (no room check), tree cut, and nearest-cosine assignment.
     - Valid anchor set A_val = {a < K : n_{L,a} >= 3}. If |A_val| < 5, return Pass 1 (MNG-).
     - r_a = max(n_{U,a}^{(1)}, 0.5) / n_{L,a}; r_hat = max(0.1, median(r_a)) [NO upper clip!];
       s = 1.4826 * MAD(log(r_a)); R_a = r_hat * n_{L,a} * max(1.5, exp(2*s)) + 5.
     - Pass 2 re-runs ONLY heap merge on cached W with R_a, returning predictions, centres,
       and complete pre-/post-reassignment & room-overflow audit statistics.
  2. sparse_avglink_5c: Exact same mutual k-NN graph W, 5C micros, anchor locks & room R_a,
     ranking graph-edge merges by mean cosine similarity <mu_a, mu_b>.
  3. ganc_5c: Exact Tabatabaei et al. (2011) GANC Delta-NAssoc merge criterion on the exact
     same mutual k-NN graph W, 5C micros, anchor locks & room R_a.
  4. gca_frozen: Faithful Otholt et al. (WACV 2024) Guided Cluster Aggregation 2-stage linear
     heads on frozen embeddings [X_L; X_U], supporting strictly inductive Test prediction.
  5. Unified metric computation including Keep-Known (All_kp, Old_kp, New_kp).
"""
from __future__ import annotations

import heapq
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Initialize CUDA BEFORE importing report_v8 / score_mng (which set CUDA_VISIBLE_DEVICES="-1")
_HAS_CUDA = torch.cuda.is_available()
if _HAS_CUDA:
    _ = torch.zeros(1, device="cuda")

V14_DIR = Path(r"D:\gcd-hosts\gcd-mng\chung\v14")
WT_DIR = V14_DIR / "worktree_v8"
for _p in (str(V14_DIR), str(WT_DIR), str(WT_DIR / "sowf_a6000")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
import mng_group as g
import run_part_b_revision as pb
from report_v8 import score as score_pred
from sowf_a6000 import eval_suite as ev, metrics
if _prev_cvd is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _prev_cvd

METRIC_COLS = [
    "All", "Old", "New", "micro_All", "Few", "uFew",
    "N->K", "N->N'", "starved", "All_kp", "Old_kp", "New_kp",
]


def eval_all_metrics(y_true, y_pred, k: int, c: int, counts: np.ndarray) -> dict[str, float]:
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
    ak, ok, nk = pb.eval_keep_known(metrics, y_true, y_pred, k, c)
    return {
        "All": float(s["All"]),
        "Old": float(s["Old"]),
        "New": float(s["New"]),
        "micro_All": float(s["micro All"]),
        "Few": few,
        "uFew": float(e["u_few"]),
        "N->K": float(s["N->K"]),
        "N->N'": float(s["N->N'"]),
        "starved": float(s["starved"]),
        "All_kp": float(ak),
        "Old_kp": float(ok),
        "New_kp": float(nk),
    }


def build_shared_graph(xl: np.ndarray, yl: np.ndarray, xu: np.ndarray, k_known: int, c: int, micro: np.ndarray, dev: str):
    """Build cached 5C micro-prototype mutual k-NN Jaccard graph W and stats."""
    t0 = time.perf_counter()
    xl = g._l2(np.asarray(xl, np.float32))
    xu = g._l2(np.asarray(xu, np.float32))
    yl = np.asarray(yl, np.int64)
    n = len(xu)
    kk = max(4, int(round(g.K_FACTOR * np.sqrt(n / c))))
    m_min = max(g.M_MIN, int(round(kk / g.M_DIV)))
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
    t_graph = time.perf_counter() - t0
    return {
        "xl": xl, "yl": yl, "xu": xu, "xa": xa, "mic": mic, "lab": lab,
        "k_known": k_known, "c": c, "kk": kk, "m_min": m_min, "m": m,
        "w": w, "size": size, "total": total, "n_lab": n_lab, "idx": idx,
        "t_graph": t_graph,
    }


def _reconstruct_cut(steps, count, m, size0, total0, k_known, n_free, m_min, mic):
    """Cut merge tree at last step with >= n_free eligible free groups (else argmax(count)).
    Returns keep, total, pre_pred (tree membership of X_U before nearest-cosine reassignment),
    centres, post_pred.
    """
    count_arr = np.asarray(count)
    enough = np.where(count_arr >= n_free)[0]
    stop = int(enough[-1]) if len(enough) else int(np.where(count_arr == count_arr.max())[0][-1])

    size, total = size0.copy(), total0.copy()
    parent = np.arange(m, dtype=np.int64)
    alive = np.ones(m, dtype=bool)

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in steps[:stop]:
        a, b = root(a), root(b)
        if a == b:
            continue
        if b < k_known:
            a, b = b, a
        size[a] += size[b]
        total[a] += total[b]
        parent[b], alive[b] = a, False

    group = np.array([root(a) for a in range(m)], dtype=np.int64)
    keep = np.where(alive & ((np.arange(m) < k_known) | (size >= m_min)))[0]
    centres = g._l2(total[keep])

    # Map each X_U sample's micro-prototype root -> kept cluster index (-1 if pruned small group)
    keep_lut = np.full(m, -1, dtype=np.int64)
    keep_lut[keep] = np.arange(len(keep), dtype=np.int64)
    u_roots = group[k_known + mic]
    pre_pred = keep_lut[u_roots]
    return keep, total, centres, pre_pred, stop


def _merge_generic(graph_ctx, room_arr, mode: str = "mng"):
    """Unified sparse-graph heap agglomerative merger supporting:
      - mode='mng'           : W_ab / max(min(vol(a), vol(b)), eps) [exact mng_group._merge]
      - mode='sparse_avglink': mean cosine similarity <mu_a, mu_b> along active graph edges
      - mode='ganc'          : exact Tabatabaei et al. (2011) Delta-NAssoc along active graph edges
      - mode='mng_no_intvol' : external-only vol(a) = sum_{b != a} W_ab
      - mode='mng_raw'       : raw W_ab (no volume normalization)
    All modes share identical graph W, anchor locks, room check, cosine fallback, and tree cut.
    """
    t0 = time.perf_counter()
    w = graph_ctx["w"]
    size0 = graph_ctx["size"].astype(np.float64)
    total0 = graph_ctx["total"]
    k_known = graph_ctx["k_known"]
    n_free = graph_ctx["c"] - k_known
    m_min = graph_ctx["m_min"]
    n_lab = graph_ctx["n_lab"]
    m = graph_ctx["m"]

    size = size0.copy()
    total = total0.copy()
    vol = np.asarray(w.sum(1)).ravel().astype(np.float64)
    assoc_in = np.asarray(w.diagonal()).ravel().astype(np.float64)
    near = [dict() for _ in range(m)]
    for a in range(m):
        for q in range(w.indptr[a], w.indptr[a + 1]):
            b = int(w.indices[q])
            if b != a and w.data[q] > 0:
                near[a][b] = float(w.data[q])
    if mode == "mng_no_intvol":
        vol = np.array([sum(near[a].values()) for a in range(m)], dtype=np.float64)

    cent_cur = g._l2(total) if mode == "sparse_avglink" else None

    def strength(a: int, b: int, v: float) -> float:
        if mode == "mng":
            return v / max(min(vol[a], vol[b]), 1e-9)
        elif mode == "mng_no_intvol":
            return v / max(min(vol[a], vol[b]), 1e-9)
        elif mode == "mng_raw":
            return v
        elif mode == "sparse_avglink":
            return float(np.dot(cent_cur[a], cent_cur[b]))
        elif mode == "ganc":
            va, vb = max(vol[a], 1e-9), max(vol[b], 1e-9)
            return ((assoc_in[a] + assoc_in[b] + 2.0 * v) / (va + vb)) - (assoc_in[a] / va + assoc_in[b] / vb)
        raise ValueError(mode)

    alive = np.ones(m, dtype=bool)
    version = np.zeros(m, dtype=np.int64)
    free = int((size[k_known:] >= m_min).sum())
    steps, count = [], [free]

    heap = []
    for a in range(m):
        for b, v in near[a].items():
            if a < b and not (a < k_known and b < k_known):
                heapq.heappush(heap, (-strength(a, b, v), a, b, 0, 0))

    def join(a: int, b: int):
        nonlocal free
        if b < k_known:
            a, b = b, a
        free -= int(a >= k_known and size[a] >= m_min) + int(b >= k_known and size[b] >= m_min)
        v_ab = near[a].get(b, 0.0)
        size[a] += size[b]
        total[a] += total[b]
        if mode == "ganc":
            assoc_in[a] += assoc_in[b] + 2.0 * v_ab
            vol[a] += vol[b]
        elif mode == "mng_no_intvol":
            pass
        else:
            vol[a] += vol[b]
        alive[b] = False
        for z, v in list(near[b].items()):
            if z != a:
                near[a][z] = near[a].get(z, 0.0) + v
                del near[z][b]
                near[z][a] = near[a][z]
        near[a].pop(b, None)
        near[b] = {}
        if mode == "mng_no_intvol":
            vol[a] = sum(near[a].values())
        if mode == "sparse_avglink":
            cent_cur[a] = g._l2(total[a:a + 1])[0]
        version[a] += 1
        version[b] += 1
        free += int(a >= k_known and size[a] >= m_min)
        for z, v in near[a].items():
            if not (a < k_known and z < k_known):
                i, j = (a, z) if a < z else (z, a)
                heapq.heappush(heap, (-strength(a, z, v), i, j, int(version[i]), int(version[j])))

    while heap:
        _, a, b, va, vb = heapq.heappop(heap)
        if not (alive[a] and alive[b]) or version[a] != va or version[b] != vb:
            continue
        if room_arr is not None and a < k_known and (size[a] + size[b] - n_lab[a] > room_arr[a]):
            continue
        steps.append((a, b))
        join(a, b)
        count.append(free)

    t_heap = time.perf_counter() - t0
    t_fb0 = time.perf_counter()
    n_fallback = 0
    while free > n_free:
        ids = np.where(alive & ((size >= m_min) | (np.arange(m) < k_known)))[0]
        c_mat = g._l2(total[ids])
        sim = c_mat @ c_mat.T
        np.fill_diagonal(sim, -9.0)
        sim[np.ix_(ids < k_known, ids < k_known)] = -9.0
        i, j = np.unravel_index(sim.argmax(), sim.shape)
        a, b = sorted((int(ids[i]), int(ids[j])))
        steps.append((a, b))
        join(a, b)
        count.append(free)
        n_fallback += 1
    t_fb = time.perf_counter() - t_fb0

    keep, _, centres, pre_pred, stop = _reconstruct_cut(
        steps, count, m, size0, total0, k_known, n_free, m_min, graph_ctx["mic"]
    )
    post_pred = (graph_ctx["xu"] @ centres.T).argmax(1).astype(np.int64)
    # Fill any pruned micro (-1 in pre_pred) with post_pred for pre-reassignment accuracy comparison
    pre_pred_filled = np.where(pre_pred >= 0, pre_pred, post_pred)
    return {
        "pred": post_pred,
        "pre_pred": pre_pred_filled,
        "pre_pruned_frac": float((pre_pred < 0).mean()),
        "centres": centres,
        "keep": keep,
        "n_fallback": n_fallback,
        "t_heap": t_heap,
        "t_fallback": t_fb,
    }


def compute_room_from_pass1(pred1: np.ndarray, n_lab: np.ndarray, k_known: int, use_dispersion_s: bool = True, clip_upper: float | None = None):
    """Locked Dispersion-Adaptive Room Estimator from Pass-1 predictions.
    - Valid anchors A_val = {a < K : n_lab[a] >= 3}.
    - If |A_val| < 5: return room=None (fallback cleanly to MNG-!).
    - r_a = max(n_u_a, 0.5) / n_lab[a].
    - r_hat = max(0.1, median(r_a)) [clipped at clip_upper ONLY if explicitly requested for ablation].
    - s = 1.4826 * MAD(log(r_a)) if use_dispersion_s else 0.0.
    - mult = max(1.5, exp(2 * s)) if use_dispersion_s else 1.5.
    - R_a = r_hat * n_lab[a] * mult + 5.0.
    """
    valid = [a for a in range(k_known) if n_lab[a] >= 3]
    if len(valid) < 5:
        return None, float("nan"), float("nan"), float("nan"), True

    r_vals = np.array([max(float((pred1 == a).sum()), 0.5) / float(n_lab[a]) for a in valid], dtype=np.float64)
    r_hat = float(np.median(r_vals))
    if clip_upper is not None:
        r_hat = float(np.clip(r_hat, 0.1, clip_upper))
    else:
        r_hat = float(max(0.1, r_hat))

    if use_dispersion_s:
        log_r = np.log(r_vals)
        mad = float(np.median(np.abs(log_r - np.median(log_r))))
        s_disp = 1.4826 * mad
        mult = max(1.5, float(np.exp(2.0 * s_disp)))
    else:
        s_disp = 0.0
        mult = 1.5

    room_arr = r_hat * n_lab * mult + 5.0
    return room_arr, r_hat, s_disp, mult, False


def audit_room_overflow(pre_pred: np.ndarray, post_pred: np.ndarray, y_true: np.ndarray, room_arr: np.ndarray | None, k_known: int) -> dict[str, float]:
    """Audit Review 2's exact question: how often do Known anchors exceed R_a after
    final nearest-cosine reassignment, and how does Known contamination change?
    """
    is_novel = y_true >= k_known
    pre_known_mask = pre_pred < k_known
    post_known_mask = post_pred < k_known
    pre_contam = 100.0 * float((pre_known_mask & is_novel).sum()) / max(1, int(pre_known_mask.sum()))
    post_contam = 100.0 * float((post_known_mask & is_novel).sum()) / max(1, int(post_known_mask.sum()))
    changed_frac = 100.0 * float((pre_pred != post_pred).mean())

    if room_arr is None:
        return {
            "pre_contam": pre_contam,
            "post_contam": post_contam,
            "reassign_changed_pct": changed_frac,
            "overflow_anchor_pct": float("nan"),
            "overflow_excess_ratio": float("nan"),
            "pre_overflow_anchor_pct": float("nan"),
        }
    pre_cnt = np.bincount(pre_pred[pre_known_mask], minlength=k_known)[:k_known]
    post_cnt = np.bincount(post_pred[post_known_mask], minlength=k_known)[:k_known]
    pre_ov = pre_cnt > room_arr
    post_ov = post_cnt > room_arr
    excess = np.where(post_ov, post_cnt / np.maximum(room_arr, 1e-6), np.nan)
    return {
        "pre_contam": pre_contam,
        "post_contam": post_contam,
        "reassign_changed_pct": changed_frac,
        "overflow_anchor_pct": 100.0 * float(post_ov.mean()),
        "overflow_excess_ratio": float(np.nanmean(excess)) if post_ov.any() else 1.0,
        "pre_overflow_anchor_pct": 100.0 * float(pre_ov.mean()),
    }


def run_mng_twopass_s(graph_ctx, use_dispersion_s: bool = True, clip_upper: float | None = None, merge_mode: str = "mng"):
    """Run Pass 1 (MNG-) -> estimate dispersion-adaptive room -> Pass 2."""
    p1 = _merge_generic(graph_ctx, room_arr=None, mode=merge_mode)
    room_arr, r_hat, s_disp, mult, fb_minus = compute_room_from_pass1(
        p1["pred"], graph_ctx["n_lab"], graph_ctx["k_known"],
        use_dispersion_s=use_dispersion_s, clip_upper=clip_upper,
    )
    if fb_minus or room_arr is None:
        out = dict(p1)
        out.update({
            "room_arr": None, "r_hat": r_hat, "s_disp": s_disp, "mult": mult,
            "fb_mng_minus": True, "p1_pred": p1["pred"], "p1_centres": p1["centres"],
            "t_pass1": p1["t_heap"], "t_pass2": 0.0,
        })
        return out
    p2 = _merge_generic(graph_ctx, room_arr=room_arr, mode=merge_mode)
    p2.update({
        "room_arr": room_arr, "r_hat": r_hat, "s_disp": s_disp, "mult": mult,
        "fb_mng_minus": False, "p1_pred": p1["pred"], "p1_centres": p1["centres"],
        "t_pass1": p1["t_heap"], "t_pass2": p2["t_heap"],
    })
    return p2


def run_gca_agg_5c(xl: np.ndarray, yl: np.ndarray, xu: np.ndarray, k_known: int, c: int, mic: np.ndarray, dev: str, room_arr=None, m_min: int = 3, base_k: int = 5):
    """Exact Otholt et al. (WACV 2024) GCA guided cluster-aggregation affinity
       S = Q^T A Q + equal_lab - not_equal_lab  (official gca.py lines 501-525)
    applied agglomeratively on the shared 5C micro-prototypes + K labelled anchors.
    (Because official GCA has no room bound, room_arr=None is pure GCA-Agg-5C.)
    """
    from scipy.sparse import csr_matrix
    xl = g._l2(np.asarray(xl, np.float32))
    xu = g._l2(np.asarray(xu, np.float32))
    yl = np.asarray(yl, np.int64)
    xa = np.vstack([xl, xu])
    n_all = len(xa)
    mic = np.unique(mic, return_inverse=True)[1].reshape(-1)
    lab = np.concatenate([yl, k_known + mic])
    m = k_known + int(mic.max()) + 1

    nn_idx = g._nearest(xa, base_k, dev)
    a_sp = csr_matrix((np.ones(n_all * base_k, dtype=np.float32), (np.repeat(np.arange(n_all), base_k), nn_idx.ravel())), shape=(n_all, n_all))
    q_sp = csr_matrix((np.ones(n_all, dtype=np.float32), (np.arange(n_all), lab)), shape=(n_all, m))
    w_dir = (q_sp.T @ a_sp @ q_sp).tocsr()
    w_sym = (w_dir + w_dir.T).tocsr()

    size = np.bincount(lab, minlength=m)
    total = np.zeros((m, xu.shape[1]), dtype=np.float64)
    np.add.at(total, lab, xa)
    n_lab = np.bincount(yl, minlength=k_known).astype(np.float64)
    ctx = {
        "xl": xl, "yl": yl, "xu": xu, "xa": xa, "mic": mic, "lab": lab,
        "k_known": k_known, "c": c, "kk": base_k, "m_min": m_min, "m": m,
        "w": w_sym, "size": size, "total": total, "n_lab": n_lab,
    }
    return _merge_generic(ctx, room_arr=room_arr, mode="mng_raw")


def run_gdl_5c(xl: np.ndarray, yl: np.ndarray, xu: np.ndarray, k_known: int, c: int, mic: np.ndarray, dev: str, room_arr=None, m_min: int = 3):
    """Graph Degree Linkage (Zhang et al., ECCV 2012) on directed k-NN graph:
       s(a, b) = (W_ab * W_ba) / (|a| * |b|)
    suppresses one-way links WITHOUT internal volume W_aa, sharing identical 5C micros, anchors, and room.
    """
    from scipy.sparse import csr_matrix
    t0 = time.perf_counter()
    xl = g._l2(np.asarray(xl, np.float32))
    xu = g._l2(np.asarray(xu, np.float32))
    yl = np.asarray(yl, np.int64)
    xa = np.vstack([xl, xu])
    n_all = len(xa)
    kk = max(4, int(round(g.K_FACTOR * np.sqrt(len(xu) / c))))
    mic = np.unique(mic, return_inverse=True)[1].reshape(-1)
    lab = np.concatenate([yl, k_known + mic])
    m = k_known + int(mic.max()) + 1

    nn_idx = g._nearest(xa, kk, dev)
    sims = np.einsum("ij,ikj->ik", xa, xa[nn_idx]).clip(0.0)
    a_sp = csr_matrix((sims.ravel().astype(np.float32), (np.repeat(np.arange(n_all), kk), nn_idx.ravel())), shape=(n_all, n_all))
    q_sp = csr_matrix((np.ones(n_all, dtype=np.float32), (np.arange(n_all), lab)), shape=(n_all, m))
    w_dir = (q_sp.T @ a_sp @ q_sp).tocsr()

    size0 = np.bincount(lab, minlength=m).astype(np.float64)
    total0 = np.zeros((m, xu.shape[1]), dtype=np.float64)
    np.add.at(total0, lab, xa)
    n_lab = np.bincount(yl, minlength=k_known).astype(np.float64)
    size, total = size0.copy(), total0.copy()

    out_w = [dict() for _ in range(m)]
    in_w = [dict() for _ in range(m)]
    for a in range(m):
        for q in range(w_dir.indptr[a], w_dir.indptr[a + 1]):
            b = int(w_dir.indices[q])
            if b != a and w_dir.data[q] > 0:
                val = float(w_dir.data[q])
                out_w[a][b] = val
                in_w[b][a] = val

    def gdl_score(a, b):
        wab = out_w[a].get(b, 0.0)
        wba = out_w[b].get(a, 0.0)
        return (wab * wba) / max(size[a] * size[b], 1.0) if (wab > 0.0 and wba > 0.0) else 0.0

    alive = np.ones(m, dtype=bool)
    version = np.zeros(m, dtype=np.int64)
    n_free = c - k_known
    free = int((size[k_known:] >= m_min).sum())
    steps, count = [], [free]
    heap = []
    for a in range(m):
        for b in out_w[a]:
            if a < b and not (a < k_known and b < k_known):
                sc = gdl_score(a, b)
                if sc > 0:
                    heapq.heappush(heap, (-sc, a, b, 0, 0))

    def join(a, b):
        nonlocal free
        if b < k_known:
            a, b = b, a
        free -= int(a >= k_known and size[a] >= m_min) + int(b >= k_known and size[b] >= m_min)
        size[a] += size[b]
        total[a] += total[b]
        alive[b] = False
        for z, v in list(out_w[b].items()):
            if z != a:
                out_w[a][z] = out_w[a].get(z, 0.0) + v
                del in_w[z][b]
                in_w[z][a] = out_w[a][z]
        for z, v in list(in_w[b].items()):
            if z != a:
                in_w[a][z] = in_w[a].get(z, 0.0) + v
                del out_w[z][b]
                out_w[z][a] = in_w[a][z]
        out_w[a].pop(b, None)
        in_w[a].pop(b, None)
        out_w[b] = {}
        in_w[b] = {}
        version[a] += 1
        version[b] += 1
        free += int(a >= k_known and size[a] >= m_min)
        for z in (set(out_w[a].keys()) & set(in_w[a].keys())):
            if not (a < k_known and z < k_known):
                sc = gdl_score(a, z)
                if sc > 0:
                    i, j = (a, z) if a < z else (z, a)
                    heapq.heappush(heap, (-sc, i, j, int(version[i]), int(version[j])))

    while heap:
        _, a, b, va, vb = heapq.heappop(heap)
        if not (alive[a] and alive[b]) or version[a] != va or version[b] != vb:
            continue
        if room_arr is not None and a < k_known and (size[a] + size[b] - n_lab[a] > room_arr[a]):
            continue
        steps.append((a, b))
        join(a, b)
        count.append(free)

    while free > n_free:
        ids = np.where(alive & ((size >= m_min) | (np.arange(m) < k_known)))[0]
        cm = g._l2(total[ids])
        sim = cm @ cm.T
        np.fill_diagonal(sim, -9.0)
        sim[np.ix_(ids < k_known, ids < k_known)] = -9.0
        i, j = np.unravel_index(sim.argmax(), sim.shape)
        a, b = sorted((int(ids[i]), int(ids[j])))
        steps.append((a, b))
        join(a, b)
        count.append(free)

    keep, _, centres, pre_pred, _ = _reconstruct_cut(steps, count, m, size0, total0, k_known, n_free, m_min, mic)
    pred = (xu @ centres.T).argmax(1).astype(np.int64)
    return {"pred": pred, "centres": centres, "t_total": time.perf_counter() - t0}

