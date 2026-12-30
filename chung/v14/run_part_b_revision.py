"""Part B zero-training revision experiments addressing all peer-review items:
  1. MNG-est: data-estimated Known unlabelled-to-labelled ratio r_hat from mutual-kNN links of D_L
     (eliminates the 50/50 assumption on D_U!), plus inductive MNG-est-ind on Test.
  2. New post-hoc baselines on identical features & seeds (0,1,2):
     - Cap-Ward 5C (same 5C micro-prototypes & Known anchors as MNG)
     - AvgLink 5C  (anchored average-linkage on 5C micro-prototypes, cosine mean merging, same anchors + room)
     - FINCH       (Sarfraz et al. CVPR 2019 1-NN first-neighbour hierarchy -> C groups)
  3. -InternalVol ablation: vol(a) = sum_{b != a} W_{ab} recomputed without internal links at every merge.
  4. Known-identity-preserving evaluation (All_kp, Old_kp, New_kp) alongside standard Hungarian (All, Old, New).
  5. Updated Room Stress Test (0.33x..2.0x, 3 seeds) WITH MNG-est curve + 3-seed Rank-Size log10-MAE.
"""
from __future__ import annotations

import argparse
import csv
import heapq
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "worktree_v8"))

import mng_group as g  # noqa: E402

COLS = ["All", "Old", "New", "Few", "uFew", "N->K", "N->N'", "starved", "micro All", "All_kp", "Old_kp", "New_kp"]
MAIN_DATASETS = ("in100", "c100ir100", "herb", "cars", "air", "cub")
MAIN_HOSTS = ("BaCon", "SimGCD", "SelEx", "BaCon, 200 epochs", "SimGCD, 200 epochs", "DINOv2 frozen")


def estimate_known_ratio(idx: np.ndarray, yl: np.ndarray, k_known: int) -> tuple[float, float]:
    """Estimate r = n_unlab_known / n_lab purely from mutual-kNN links of labelled D_L images."""
    n_l = len(yl)
    n, k = idx.shape
    a = csr_matrix((np.ones(n * k, dtype=np.float32), (np.repeat(np.arange(n), k), idx.ravel())), shape=(n, n))
    mut = a.multiply(a.T).tocsr()
    ratios = []
    tot_lu, tot_ll = 0.0, 0.0
    for cls in range(k_known):
        ids = np.where(yl == cls)[0]
        if len(ids) < 3:
            continue
        sub = mut[ids]
        ll = float(sub[:, ids].sum())
        lu = float(sub[:, n_l:].sum())
        if ll > 0:
            ratios.append(((len(ids) - 1.0) / len(ids)) * (lu / ll))
            tot_ll += ll * (len(ids) / (len(ids) - 1.0))
            tot_lu += lu
    r_med = float(np.clip(np.median(ratios), 0.1, 10.0)) if ratios else 1.0
    r_pool = float(np.clip(tot_lu / tot_ll, 0.1, 10.0)) if tot_ll > 0 else 1.0
    return r_med, r_pool


def eval_keep_known(metrics, y: np.ndarray, p: np.ndarray, k: int, c: int):
    """Evaluate keeping Known anchor identities 0..K-1 fixed, Hungarian-matching only Novel K..C-1."""
    y = np.asarray(y, np.int64)
    p = np.asarray(p, np.int64)
    mapped = np.full_like(p, -1)
    # Keep predicted IDs < k as themselves
    mk_p = p < k
    mapped[mk_p] = p[mk_p]
    # Hungarian match remaining predicted IDs >= k against ground-truth Novel classes k..c-1
    novel_mask = (y >= k) & (p >= k)
    if novel_mask.any():
        yn = y[novel_mask] - k
        pn = p[novel_mask] - k
        u_p = np.unique(pn)
        if len(u_p) > 0:
            q_n, _ = metrics.hungarian_match(yn, pn)
            # Build lookup from pn -> matched yn
            lut = {}
            for pv, qv in zip(pn, q_n):
                lut[int(pv)] = int(qv) + k
            for i in np.where(~mk_p)[0]:
                mapped[i] = lut.get(int(p[i] - k), -1)
    n = np.bincount(y, minlength=c)
    correct = np.bincount(y[mapped == y], minlength=c)
    acc = np.where(n > 0, 100.0 * correct / np.maximum(n, 1), np.nan)
    return float(np.nanmean(acc)), float(np.nanmean(acc[:k])), float(np.nanmean(acc[k:]))


def merge_no_internal_vol(w, size, total, k_known, n_free, m_min, n_lab, room):
    """g._merge except vol(a) = sum_{b != a} W_{ab} recomputed without internal links at every merge."""
    m = len(size)
    size0, total0 = size.astype(np.float64), total
    size, total = size0.copy(), total0.copy()
    near = [dict() for _ in range(m)]
    for a in range(m):
        for q in range(w.indptr[a], w.indptr[a + 1]):
            b = int(w.indices[q])
            if b != a and w.data[q] > 0:
                near[a][b] = float(w.data[q])
    vol = np.array([sum(d.values()) for d in near], dtype=np.float64)
    version, alive = np.zeros(m, np.int64), np.ones(m, bool)
    free = int((size[k_known:] >= m_min).sum())
    strength = lambda a, b, v: v / max(min(vol[a], vol[b]), 1e-9)
    heap = [(-strength(a, b, v), a, b, 0, 0) for a in range(m) for b, v in near[a].items() if a < b and not b < k_known]
    heapq.heapify(heap)
    steps, count = [], [free]

    def join(a, b):
        nonlocal free
        if b < k_known or (a >= k_known and len(near[a]) < len(near[b])):
            a, b = b, a
        free -= sum(z >= k_known and size[z] >= m_min for z in (a, b))
        size[a] += size[b]
        total[a] += total[b]
        alive[b] = False
        for z, v in near[b].items():
            if z != a:
                near[a][z] = near[a].get(z, 0.0) + v
                del near[z][b]
                near[z][a] = near[a][z]
        near[a].pop(b, None)
        near[b] = {}
        vol[a] = sum(near[a].values())  # strictly external links only!
        vol[b] = 0.0
        version[a] += 1
        version[b] += 1
        free += a >= k_known and size[a] >= m_min
        for z, v in near[a].items():
            if not (a < k_known and z < k_known):
                i, j = min(a, z), max(a, z)
                heapq.heappush(heap, (-strength(a, z, v), i, j, version[i], version[j]))

    while heap:
        _, a, b, va, vb = heapq.heappop(heap)
        if not (alive[a] and alive[b]) or version[a] != va or version[b] != vb:
            continue
        if room is not None and a < k_known and size[a] + size[b] - n_lab[a] > room[a]:
            continue
        steps.append((a, b))
        join(a, b)
        count.append(free)
    while free > n_free:
        ids = np.where(alive & ((size >= m_min) | (np.arange(m) < k_known)))[0]
        c_mat = g._l2(total[ids])
        sim = c_mat @ c_mat.T
        np.fill_diagonal(sim, -9)
        sim[np.ix_(ids < k_known, ids < k_known)] = -9
        i, j = np.unravel_index(sim.argmax(), sim.shape)
        a, b = sorted((int(ids[i]), int(ids[j])))
        steps.append((a, b))
        join(a, b)
        count.append(free)
    count = np.array(count)
    enough = np.where(count >= n_free)[0]
    stop = int(enough[-1]) if len(enough) else int(np.where(count == count.max())[0][-1])
    size, total, parent, alive = size0.copy(), total0.copy(), np.arange(m), np.ones(m, bool)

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
    keep = np.where(alive & ((np.arange(m) < k_known) | (size >= m_min)))[0]
    return keep, total


def anchored_avg_linkage(xl, yl, x, k_known, c, micro, room_arr, m_min):
    """Anchored average-linkage (cosine mean similarity) on 5C micro-prototypes, same anchors & room, NO mutual-kNN graph."""
    micro = np.unique(micro, return_inverse=True)[1].reshape(-1)
    lab = np.concatenate([yl, k_known + micro])
    m = k_known + int(micro.max()) + 1
    xa = np.vstack([xl, x])
    size = np.bincount(lab, minlength=m).astype(np.float64)
    total = np.zeros((m, x.shape[1]), dtype=np.float32)
    np.add.at(total, lab, xa)
    n_lab = np.bincount(yl, minlength=k_known).astype(np.float64)
    alive = np.ones(m, dtype=bool)
    n_free = c - k_known
    free = int((size[k_known:] >= m_min).sum())

    # Precompute dense cosine similarity matrix between prototype means (m <= ~3700 even on Herb)
    cent = g._l2(total)
    sim = (cent @ cent.T).astype(np.float32)
    np.fill_diagonal(sim, -9.0)
    sim[:k_known, :k_known] = -9.0
    if room_arr is not None:
        # Mask anchor-micro pairs already violating room
        for a in range(k_known):
            bad = (size[a] + size[k_known:] - n_lab[a]) > room_arr[a]
            if bad.any():
                idx_b = k_known + np.where(bad)[0]
                sim[a, idx_b] = -9.0
                sim[idx_b, a] = -9.0

    row_arg = np.argmax(sim, axis=1)
    row_max = sim[np.arange(m), row_arg]

    while free > n_free:
        a = int(np.argmax(row_max))
        if row_max[a] <= -8.0:
            # Fallback ignoring room if stuck above n_free
            ids = np.where(alive & ((size >= m_min) | (np.arange(m) < k_known)))[0]
            if len(ids) <= c:
                break
            cm = g._l2(total[ids])
            s2 = cm @ cm.T
            np.fill_diagonal(s2, -9.0)
            s2[np.ix_(ids < k_known, ids < k_known)] = -9.0
            i, j = np.unravel_index(s2.argmax(), s2.shape)
            a, b = int(ids[i]), int(ids[j])
        else:
            b = int(row_arg[a])
            if b < k_known or (a >= k_known and size[b] > size[a]):
                a, b = b, a
            if room_arr is not None and a < k_known and (size[a] + size[b] - n_lab[a] > room_arr[a]):
                sim[a, b] = -9.0
                sim[b, a] = -9.0
                row_arg[a] = int(np.argmax(sim[a])); row_max[a] = sim[a, row_arg[a]]
                row_arg[b] = int(np.argmax(sim[b])); row_max[b] = sim[b, row_arg[b]]
                continue
        if b < k_known:
            a, b = b, a
        free -= sum(z >= k_known and size[z] >= m_min for z in (a, b))
        size[a] += size[b]
        total[a] += total[b]
        alive[b] = False
        free += a >= k_known and size[a] >= m_min

        sim[b, :] = -9.0
        sim[:, b] = -9.0
        row_max[b] = -9.0
        ca = g._l2(total[a:a + 1])[0]
        cent[a] = ca
        rs = (cent @ ca).astype(np.float32)
        rs[~alive] = -9.0
        rs[a] = -9.0
        if a < k_known:
            rs[:k_known] = -9.0
            if room_arr is not None:
                bad = alive & (np.arange(m) >= k_known) & ((size[a] + size - n_lab[a]) > room_arr[a])
                rs[bad] = -9.0
        else:
            if room_arr is not None:
                bad_k = (size[:k_known] + size[a] - n_lab) > room_arr
                rs[:k_known][bad_k] = -9.0
        sim[a, :] = rs
        sim[:, a] = rs
        row_arg[a] = int(np.argmax(rs))
        row_max[a] = rs[row_arg[a]]
        imp = alive & (rs > row_max)
        row_max[imp] = rs[imp]
        row_arg[imp] = a
        stale = alive & ((row_arg == b) | ((row_arg == a) & (~imp)))
        if stale.any():
            idx_s = np.where(stale)[0]
            ra = np.argmax(sim[idx_s], axis=1)
            row_arg[idx_s] = ra
            row_max[idx_s] = sim[idx_s, ra]

    keep = np.where(alive & ((np.arange(m) < k_known) | (size >= m_min)))[0]
    centres = g._l2(total[keep])
    pred = (x @ centres.T).argmax(1).astype(np.int64)
    return pred, centres


def run_finch(x: np.ndarray, c: int, dev: str) -> tuple[np.ndarray, np.ndarray]:
    """Exact FINCH (Sarfraz et al., CVPR 2019): 1-NN first-neighbour hierarchy, selecting/merging to C groups."""
    x = g._l2(x.astype(np.float32))
    n = len(x)
    cur_x = x
    cur_lab = np.arange(n, dtype=np.int64)
    prev_lab, prev_cent = cur_lab, cur_x
    while True:
        m = len(cur_x)
        if m <= c:
            break
        nn1 = g._nearest(cur_x, 1, dev)[:, 0]
        # Adjacency: A(i,j)=1 if j==nn1[i] or i==nn1[j] or nn1[i]==nn1[j]
        rows = np.arange(m)
        a = csr_matrix((np.ones(m, dtype=np.float32), (rows, nn1)), shape=(m, m))
        adj = a + a.T + (a @ a.T)
        n_comp, comp = connected_components(adj, directed=False)
        if n_comp >= m:
            break
        next_lab = comp[cur_lab]
        tot = np.zeros((n_comp, x.shape[1]), dtype=np.float32)
        np.add.at(tot, next_lab, x)
        next_cent = g._l2(tot)
        if n_comp < c:
            # Merge from previous partition (m > c) down to exactly c via greedy cosine centroid merging
            break
        prev_lab, prev_cent = next_lab, next_cent
        cur_lab, cur_x = next_lab, next_cent
        if n_comp == c:
            return cur_lab, cur_x

    # Greedy cosine merge from prev_cent (m > c) to exactly c clusters (FINCH required-clusters step)
    m = len(prev_cent)
    if m > c:
        sizes = np.bincount(prev_lab, minlength=m).astype(np.float64)
        tot = np.zeros((m, x.shape[1]), dtype=np.float32)
        np.add.at(tot, prev_lab, x)
        cent = g._l2(tot)
        alive = np.ones(m, dtype=bool)
        parent = np.arange(m, dtype=np.int64)
        sim = (cent @ cent.T).astype(np.float32)
        np.fill_diagonal(sim, -9.0)
        row_arg = np.argmax(sim, axis=1)
        row_max = sim[np.arange(m), row_arg]
        groups = m
        while groups > c:
            a = int(np.argmax(row_max))
            b = int(row_arg[a])
            if sizes[b] > sizes[a]:
                a, b = b, a
            sizes[a] += sizes[b]
            tot[a] += tot[b]
            parent[b] = a
            alive[b] = False
            sim[b, :] = -9.0; sim[:, b] = -9.0; row_max[b] = -9.0
            ca = g._l2(tot[a:a + 1])[0]
            cent[a] = ca
            rs = (cent @ ca).astype(np.float32)
            rs[~alive] = -9.0; rs[a] = -9.0
            sim[a, :] = rs; sim[:, a] = rs
            row_arg[a] = int(np.argmax(rs)); row_max[a] = rs[row_arg[a]]
            imp = alive & (rs > row_max)
            row_max[imp] = rs[imp]; row_arg[imp] = a
            stale = alive & ((row_arg == b) | ((row_arg == a) & (~imp)))
            if stale.any():
                idx_s = np.where(stale)[0]
                ra = np.argmax(sim[idx_s], axis=1)
                row_arg[idx_s] = ra; row_max[idx_s] = sim[idx_s, ra]
            groups -= 1
        def root(z):
            while parent[z] != z:
                parent[z] = parent[parent[z]]; z = parent[z]
            return z
        keep = np.where(alive)[0]
        centres = g._l2(tot[keep])
        pred = (x @ centres.T).argmax(1).astype(np.int64)
        return pred, centres
    return prev_lab, prev_cent


def group_means(x, p):
    u, i = np.unique(p, return_inverse=True)
    t = np.zeros((len(u), x.shape[1]), dtype=np.float32)
    np.add.at(t, i.reshape(-1), x)
    return g._l2(t)


def score_one_run(ds, host, seed, name, path, ev, ebp, metrics, dev):
    from report_v8 import score
    from score_mng import tiers

    t0 = time.time()
    with np.load(path) as z:
        d = {n: z[n] for n in z.files if not n.startswith("logits")}
    yl, yu = d["y_lab"].astype(np.int64), d["y_du"].astype(np.int64)
    k, c = int(d["num_known"]), int(d["num_classes"])
    xl = g._l2(d["x_lab"].astype(np.float32))
    xu = g._l2(d["x_du"].astype(np.float32))
    counts = np.bincount(np.concatenate([yl, yu]), minlength=c)
    has_test = "x_test" in d and not (d["x_test"].shape == d["x_du"].shape and np.array_equal(d["y_test"], d["y_du"]))
    xt = g._l2(d["x_test"].astype(np.float32)) if has_test else None
    yt = d["y_test"].astype(np.int64) if has_test else None

    def eval_pred(y, p):
        p = np.asarray(p, np.int64)
        s = {**score(metrics, y, p, k, c, counts), **tiers(metrics, y, p, k, c, counts)}
        ak, ok, nk = eval_keep_known(metrics, y, p, k, c)
        s["All_kp"], s["Old_kp"], s["New_kp"] = ak, ok, nk
        return s

    kk = max(4, int(round(g.K_FACTOR * np.sqrt(len(xu) / c))))
    m_min = max(g.M_MIN, int(round(kk / g.M_DIV)))
    xa_du = np.vstack([xl, xu])
    idx_du = g._nearest(xa_du, kk, dev)
    r_med, r_pool = estimate_known_ratio(idx_du, yl, k)
    n_lab = np.bincount(yl, minlength=k).astype(np.float64)
    room_est = g.ROOM[0] * (r_med * n_lab) + g.ROOM[1]
    room_50 = g.ROOM[0] * n_lab + g.ROOM[1]

    # Deterministic FINCH (no seed dependence)
    p_fi_du, c_fi_du = run_finch(xu, c, dev)
    got = defaultdict(list)
    got[("D_U", "FINCH")].append(eval_pred(yu, p_fi_du))
    if has_test:
        got[("Test", "FINCH-ind")].append(eval_pred(yt, (xt @ c_fi_du.T).argmax(1)))
        p_fi_te, _ = run_finch(xt, c, dev)
        got[("Test", "FINCH")].append(eval_pred(yt, p_fi_te))

    # 3 clustering seeds (0, 1, 2)
    for s in (0, 1, 2):
        five_du = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c), seed=s)

        # 1) Cap-Ward 5C
        p_cw5 = ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=five_du, mode="cap_ward")["pred"]
        got[("D_U", "CW-5C")].append(eval_pred(yu, p_cw5))
        c_cw5 = group_means(xu, p_cw5)

        # 2) Anchored Average-Linkage 5C (same anchors + room_50)
        p_avg, c_avg = anchored_avg_linkage(xl, yl, xu, k, c, five_du, room_50, m_min)
        got[("D_U", "AvgLink-5C")].append(eval_pred(yu, p_avg))

        # 3) MNG-est (estimated r_med, ZERO 50/50 assumption) & MNG-no-intvol (ablation)
        mic = np.unique(five_du, return_inverse=True)[1].reshape(-1)
        lab = np.concatenate([yl, k + mic])
        m = k + int(mic.max()) + 1
        w = g._micro_links(idx_du, lab, m)
        size, total = np.bincount(lab, minlength=m), np.zeros((m, xu.shape[1]))
        np.add.at(total, lab, xa_du)

        _, keep_est, tot_est = g._merge(w, size, total, k, c - k, m_min, n_lab, room_est)
        c_est = g._l2(tot_est[keep_est])
        p_est = (xu @ c_est.T).argmax(1)
        got[("D_U", "MNG-est")].append(eval_pred(yu, p_est))

        # Also record standard MNG on same micro for keep_known comparison
        _, keep_50, tot_50 = g._merge(w, size, total, k, c - k, m_min, n_lab, room_50)
        c_50 = g._l2(tot_50[keep_50])
        p_50 = (xu @ c_50.T).argmax(1)
        got[("D_U", "MNG")].append(eval_pred(yu, p_50))

        # -InternalVol ablation (with room_50 and without room)
        keep_ni, tot_ni = merge_no_internal_vol(w, size, total, k, c - k, m_min, n_lab, room_50)
        p_ni = (xu @ g._l2(tot_ni[keep_ni]).T).argmax(1)
        got[("D_U", "MNG-no-intvol")].append(eval_pred(yu, p_ni))

        keep_nim, tot_nim = merge_no_internal_vol(w, size, total, k, c - k, m_min, n_lab, None)
        p_nim = (xu @ g._l2(tot_nim[keep_nim]).T).argmax(1)
        got[("D_U", "MNG--no-intvol")].append(eval_pred(yu, p_nim))

        if has_test:
            # Inductive Test from D_U centres
            got[("Test", "CW-5C-ind")].append(eval_pred(yt, (xt @ c_cw5.T).argmax(1)))
            got[("Test", "AvgLink-5C-ind")].append(eval_pred(yt, (xt @ c_avg.T).argmax(1)))
            got[("Test", "MNG-est-ind")].append(eval_pred(yt, (xt @ c_est.T).argmax(1)))
            got[("Test", "MNG-ind")].append(eval_pred(yt, (xt @ c_50.T).argmax(1)))

            # Transductive Test for CW-5C, AvgLink-5C, -InternalVol
            five_te = ev.run_greedy_kmeans_gpu(xt, min(len(xt), g.MICRO * c), seed=s)
            p_cw5_t = ebp.eb_ward_merge(xt, c, xl=xl, yl=yl, fine_labels=five_te, mode="cap_ward")["pred"]
            got[("Test", "CW-5C")].append(eval_pred(yt, p_cw5_t))

            kk_t = max(4, int(round(g.K_FACTOR * np.sqrt(len(xt) / c))))
            m_min_t = max(g.M_MIN, int(round(kk_t / g.M_DIV)))
            room_t = g.ROOM[0] * np.full(k, len(xt) / c) + g.ROOM[1]
            p_avg_t, _ = anchored_avg_linkage(xl, yl, xt, k, c, five_te, room_t, m_min_t)
            got[("Test", "AvgLink-5C")].append(eval_pred(yt, p_avg_t))

            mic_t = np.unique(five_te, return_inverse=True)[1].reshape(-1)
            lab_t = np.concatenate([yl, k + mic_t])
            m_t = k + int(mic_t.max()) + 1
            xa_te = np.vstack([xl, xt])
            idx_te = g._nearest(xa_te, kk_t, dev)
            w_t = g._micro_links(idx_te, lab_t, m_t)
            size_t, tot_t = np.bincount(lab_t, minlength=m_t), np.zeros((m_t, xt.shape[1]))
            np.add.at(tot_t, lab_t, xa_te)
            keep_nit, tot_nit = merge_no_internal_vol(w_t, size_t, tot_t, k, c - k, m_min_t, n_lab, room_t)
            got[("Test", "MNG-no-intvol")].append(eval_pred(yt, (xt @ g._l2(tot_nit[keep_nit]).T).argmax(1)))

    rows = []
    for (sp, meth), vs in sorted(got.items()):
        rows.append([ds, host, seed, name, sp, meth, round(r_med, 4)] + [round(float(np.mean([v[q] for v in vs])), 3) for q in COLS])
    dt = time.time() - t0
    du_all = {r[5]: r[7] for r in rows if r[4] == "D_U"}
    print(f"[{dt:5.1f}s] {ds:9s} {host:18s} s{seed} r_hat={r_med:.2f} | CW5={du_all['CW-5C']:.1f} Avg5={du_all['AvgLink-5C']:.1f} FI={du_all['FINCH']:.1f} est={du_all['MNG-est']:.1f} MNG={du_all['MNG']:.1f} noIV={du_all['MNG-no-intvol']:.1f}", flush=True)
    return rows


def run_stress_test_with_est(hit, ev, ebp, metrics, dev, out_dir: Path):
    """3-seed stress test on IN100-LT & C100-LT IR100 including MNG-est (estimated r_hat)."""
    from report_v8 import score
    print("\n=== STRESS TEST WITH MNG-est (0.33x..2.0x, 3 seeds) ===", flush=True)
    ratios = [0.33, 0.5, 0.75, 1.0, 1.5, 2.0]
    rows = []
    for ds_k, ds_name in (("in100", "IN100-LT (IR 213)"), ("c100ir100", "C100-LT (IR 100)")):
        for seed in (0, 1, 2):
            z = np.load(hit[(ds_k, "BaCon", seed)][1])
            xl0, yl0 = g._l2(z["x_lab"].astype(np.float32)), z["y_lab"].astype(np.int64)
            xu0, yu0 = g._l2(z["x_du"].astype(np.float32)), z["y_du"].astype(np.int64)
            k, c = int(z["num_known"]), int(z["num_classes"])
            rng = np.random.default_rng(100 + seed)
            for rat in ratios:
                if rat < 1.0:
                    xl, yl = xl0, yl0
                    ki = [rng.choice(np.where(yu0 == cl)[0], max(1, int(round((yu0 == cl).sum() * rat))), replace=False) if cl < k and (yu0 == cl).sum() > 1 else np.where(yu0 == cl)[0] for cl in range(c)]
                    ki = np.sort(np.concatenate(ki)); xu, yu = xu0[ki], yu0[ki]
                elif rat > 1.0:
                    xu, yu = xu0, yu0
                    kl = [rng.choice(np.where(yl0 == cl)[0], max(1, int(round((yl0 == cl).sum() / rat))), replace=False) for cl in range(k)]
                    kl = np.sort(np.concatenate(kl)); xl, yl = xl0[kl], yl0[kl]
                else:
                    xl, yl, xu, yu = xl0, yl0, xu0, yu0

                counts = np.bincount(np.concatenate([yl, yu]), minlength=c)
                p_km = ev.run_greedy_kmeans_gpu(xu, c, seed=0)
                p_ss = ev.run_sskm_gpu(xu, xl, yl, c, k, seed=0)
                p_cw = ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=ev.run_greedy_kmeans_gpu(xu, min(len(xu), 2 * c), seed=0), mode="cap_ward")["pred"]
                micro = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c), seed=0)

                kk = max(4, int(round(g.K_FACTOR * np.sqrt(len(xu) / c))))
                m_min = max(g.M_MIN, int(round(kk / g.M_DIV)))
                xa = np.vstack([xl, xu])
                idx = g._nearest(xa, kk, dev)
                r_med, _ = estimate_known_ratio(idx, yl, k)
                n_lab = np.bincount(yl, minlength=k).astype(np.float64)
                mic = np.unique(micro, return_inverse=True)[1].reshape(-1)
                lab = np.concatenate([yl, k + mic])
                m = k + int(mic.max()) + 1
                w = g._micro_links(idx, lab, m)
                size, total = np.bincount(lab, minlength=m), np.zeros((m, xu.shape[1]))
                np.add.at(total, lab, xa)

                _, keep_m, tot_m = g._merge(w, size, total, k, c - k, m_min, n_lab, None)
                p_mng_m = (xu @ g._l2(tot_m[keep_m]).T).argmax(1)
                _, keep_f, tot_f = g._merge(w, size, total, k, c - k, m_min, n_lab, g.ROOM[0] * n_lab + g.ROOM[1])
                p_mng = (xu @ g._l2(tot_f[keep_f]).T).argmax(1)
                _, keep_e, tot_e = g._merge(w, size, total, k, c - k, m_min, n_lab, g.ROOM[0] * (r_med * n_lab) + g.ROOM[1])
                p_est = (xu @ g._l2(tot_e[keep_e]).T).argmax(1)

                for mname, pred in (("k-means", p_km), ("SSKM", p_ss), ("Cap-Ward", p_cw), ("MNG-", p_mng_m), ("MNG (50/50)", p_mng), ("MNG-est", p_est)):
                    acc = float(score(metrics, yu, np.asarray(pred, np.int64), k, c, counts)["All"])
                    rows.append({"dataset": ds_k, "ds_name": ds_name, "seed": seed, "ratio": rat, "r_hat": round(r_med, 4), "method": mname, "All": round(acc, 3)})
        print(f"  done stress test {ds_name}", flush=True)
    with open(out_dir / "exp4_stress_with_est.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v2")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only-stress", action="store_true")
    ap.add_argument("--skip-stress", action="store_true")
    a = ap.parse_args()

    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    import torch, score_mng
    from sowf_a6000 import eval_suite as ev, ebward_plugin as ebp, metrics
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {dev}", flush=True)

    roots = [Path(r"D:\gcd-hosts\Ke_hoach_y_tuong_1_2"), Path(r"D:\gcd-hosts\research_redesign\evidence")]
    hit = score_mng.find(roots, score_mng.registry())

    # Add ALL 6 frozen DINOv2 ep0 npz files directly
    frozen_map = {
        ("in100", "DINOv2 frozen", 0): ("frozen_in100_ep0", Path(r"D:\gcd-hosts\research_redesign\scratch\ijcai_audit\ep0_cache\in100_ep0_dinov2.npz")),
        ("c100ir100", "DINOv2 frozen", 0): ("frozen_c100ir100_ep0", Path(r"D:\gcd-hosts\research_parallel_neurips\experiments\rtx4050_suite\cifar100_cache\cifar100_ep0_ir100.npz")),
        ("herb", "DINOv2 frozen", 0): ("frozen_herb_ep0", Path(r"D:\gcd-hosts\research_redesign\scratch\ijcai_audit\ep0_cache\herb19_ep0_dinov2.npz")),
        ("cars", "DINOv2 frozen", 0): ("frozen_cars_ep0", Path(r"D:\gcd-hosts\research_redesign\scratch\ijcai_audit\ep0_cache\cars_ir10_ep0_dinov2.npz")),
        ("air", "DINOv2 frozen", 0): ("frozen_air_ep0", Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v2\ep0_cache\air_ir10_ep0_dinov2.npz")),
        ("cub", "DINOv2 frozen", 0): ("frozen_cub_ep0", Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v2\ep0_cache\cub_ir10_ep0_dinov2.npz")),
    }
    for fk, (fn, fp) in frozen_map.items():
        if fp.is_file():
            hit[fk] = (fn, fp)

    if not a.only_stress:
        csv_path = out_dir / "part_b_scores.csv"
        header = ["set", "features of", "seed", "run", "split", "method", "r_hat"] + COLS
        all_rows = []
        if a.resume and csv_path.is_file():
            with open(csv_path, newline="", encoding="utf-8-sig") as f:
                all_rows = list(csv.reader(f))[1:]
        done = {r[3] for r in all_rows}

        jobs = []
        for (ds, host, s), v in hit.items():
            if v and ds in MAIN_DATASETS and host in MAIN_HOSTS:
                jobs.append((ds, host, s, v[0], v[1]))
        jobs.sort(key=lambda j: (j[0] == "herb", MAIN_DATASETS.index(j[0]), MAIN_HOSTS.index(j[1]), j[2]))
        todo = [j for j in jobs if j[3] not in done]
        print(f"Part B jobs: total={len(jobs)}, todo={len(todo)}", flush=True)
        for j in todo:
            new_rows = score_one_run(*j, ev, ebp, metrics, dev)
            all_rows.extend([[str(v) for v in r] for r in new_rows])
            with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerows([header] + all_rows)

    if not a.skip_stress:
        run_stress_test_with_est(hit, ev, ebp, metrics, dev, out_dir)
    print(f"\n[PART B DONE] -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
