"""Self-contained post-hoc grouping methods and evaluation metrics for Long-Tail GCD.

Implements:
  - MNG-2p-s (dispersion-adaptive Two-Pass Mutual-Neighbour Grouping) and MNG^- (Pass 1)
  - Same-graph and dense post-hoc baselines:
      k-means, SSKM, Cap-Ward (CW-2C, CW-5C), FINCH,
      AvgLink / AvgLink+R, Sparse-AvgLink / Sparse-AvgLink+R,
      GDL / GDL+R, GCA-Agg / GCA-Agg+R, GANC / GANC+R
  - Hungarian and Keep-Known (Known-identity-preserving) evaluation metrics
  - Pre- vs. post-reassignment anchor room-overflow audit

Depends only on: numpy, scipy, torch, and the accompanying mng_group.py.
"""
from __future__ import annotations

import heapq
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

import mng_group as g

METRIC_COLS = [
    "All", "Old", "New", "micro_All", "Few", "uFew",
    "N->K", "N->N'", "starved", "All_kp", "Old_kp", "New_kp",
]


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), eps)


def group_centres(x: np.ndarray, pred: np.ndarray, k_or_c: Optional[int] = None) -> np.ndarray:
    """Compute unit centroids preserving exact label IDs for Keep-Known evaluation."""
    p = np.asarray(pred, np.int64)
    m = max(int(p.max()) + 1, k_or_c or 0)
    tot = np.zeros((m, x.shape[1]), dtype=np.float32)
    np.add.at(tot, p, x)
    norms = np.linalg.norm(tot, axis=1, keepdims=True)
    out = np.where(norms > 1e-12, tot / np.maximum(norms, 1e-12), 0.0)
    return out.astype(np.float32)


def assign_inductive(xt: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Strictly inductive nearest-cosine assignment onto centroids fit on D_U."""
    xt = l2_normalize(xt)
    norms = np.linalg.norm(centres, axis=1)
    sim = xt @ centres.T
    sim[:, norms < 1e-8] = -9.0
    return sim.argmax(1).astype(np.int64)


# =============================================================================
# EVALUATION METRICS (HUNGARIAN + KEEP-KNOWN)
# =============================================================================
def hungarian_match(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[np.ndarray, Dict[int, int]]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    uniq_pred, pred_inv = np.unique(y_pred, return_inverse=True)
    uniq_true, true_inv = np.unique(y_true, return_inverse=True)
    dim = max(len(uniq_pred), len(uniq_true))
    w = np.zeros((dim, dim), dtype=np.int64)
    np.add.at(w, (pred_inv, true_inv), 1)
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    pred_to_true: Dict[int, int] = {}
    for r, c in zip(row_ind, col_ind):
        if r < len(uniq_pred) and c < len(uniq_true):
            pred_to_true[int(uniq_pred[r])] = int(uniq_true[c])
    mapped = np.array([pred_to_true.get(int(p), -1) for p in y_pred], dtype=np.int64)
    return mapped, pred_to_true


def eval_keep_known(y_true: np.ndarray, y_pred: np.ndarray, k: int, c: int) -> Tuple[float, float, float]:
    """Keep Known IDs 0..K-1 fixed; Hungarian-match only Novel IDs >= K."""
    y = np.asarray(y_true, np.int64)
    p = np.asarray(y_pred, np.int64)
    mapped = np.full_like(p, -1)
    mk_p = p < k
    mapped[mk_p] = p[mk_p]
    novel_mask = (y >= k) & (p >= k)
    if novel_mask.any():
        yn = y[novel_mask] - k
        pn = p[novel_mask] - k
        if len(np.unique(pn)) > 0:
            q_n, _ = hungarian_match(yn, pn)
            lut = {int(pv): int(qv) + k for pv, qv in zip(pn, q_n)}
            for idx in np.where(~mk_p)[0]:
                mapped[idx] = lut.get(int(p[idx] - k), -1)
    n = np.bincount(y, minlength=c)
    correct = np.bincount(y[mapped == y], minlength=c)
    acc = np.where(n > 0, 100.0 * correct / np.maximum(n, 1), np.nan)
    return float(np.nanmean(acc)), float(np.nanmean(acc[:k])), float(np.nanmean(acc[k:]))


def eval_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    k: int,
    c: int,
    counts: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if counts is None:
        counts = np.bincount(y_true, minlength=c)
    counts = np.asarray(counts, dtype=np.int64)

    q, _ = hungarian_match(y_true, y_pred)
    correct = (q == y_true)
    micro_all = 100.0 * float(correct.mean())

    n = np.bincount(y_true, minlength=c)
    acc = np.where(n > 0, 100.0 * np.bincount(y_true[correct], minlength=c) / np.maximum(n, 1), np.nan)
    macro_all = float(np.nanmean(acc))
    macro_old = float(np.nanmean(acc[:k]))
    macro_new = float(np.nanmean(acc[k:]))

    order_all = np.argsort(-counts, kind="stable")
    few = float(np.nanmean(acc[order_all[-(c // 3):]])) if c >= 3 else macro_all
    nov_sl = np.arange(k, c)
    nov_ord = nov_sl[np.argsort(-counts[nov_sl], kind="stable")]
    u_few = float(np.nanmean(acc[nov_ord[(2 * len(nov_ord)) // 3:]])) if len(nov_ord) >= 3 else macro_new

    nv = y_true >= k
    bad = q != y_true
    nk = nv & (q >= 0) & (q < k)
    nn = nv & bad & ~nk
    n_nv = max(int(nv.sum()), 1)

    tab = np.zeros((int(y_pred.max()) + 1, c), dtype=np.float64)
    np.add.at(tab, (y_pred, y_true), 1.0)
    owner = set(tab[tab.sum(1) > 0].argmax(1).tolist())
    novel_present = [j for j in np.unique(y_true) if j >= k]
    starved = 100.0 * float(np.mean([j not in owner for j in novel_present])) if novel_present else 0.0

    ak, ok, nk_kp = eval_keep_known(y_true, y_pred, k, c)
    return {
        "All": macro_all,
        "Old": macro_old,
        "New": macro_new,
        "micro_All": micro_all,
        "Few": few,
        "uFew": u_few,
        "N->K": 100.0 * float(nk.sum()) / n_nv,
        "N->N'": 100.0 * float(nn.sum()) / n_nv,
        "starved": starved,
        "All_kp": ak,
        "Old_kp": ok,
        "New_kp": nk_kp,
    }


# =============================================================================
# STANDALONE BASELINE PRIMITIVES (K-MEANS, SSKM, CAP-WARD, FINCH, AVGLINK)
# =============================================================================
@torch.no_grad()
def run_greedy_kmeans(
    x: np.ndarray, k: int, seed: int = 0, max_iter: int = 100, device: str = "cpu"
) -> np.ndarray:
    """Spherical greedy k-means++ on L2-normalized embeddings."""
    dev = torch.device(device)
    xt = torch.as_tensor(l2_normalize(x), dtype=torch.float32, device=dev)
    n, d = xt.shape
    k = min(int(k), n)
    rng = np.random.default_rng(seed)

    n_trials = max(2, int(2 + np.log(max(k, 2))))
    centers = torch.empty((k, d), dtype=torch.float32, device=dev)
    centers[0] = xt[int(rng.integers(0, n))]
    min_d2 = (2.0 - 2.0 * (xt @ centers[0])).clamp_min(0.0)
    for c_idx in range(1, k):
        probs = min_d2.cpu().numpy().astype(np.float64)
        s = probs.sum()
        if s <= 1e-12:
            pick = int(rng.integers(0, n))
        else:
            probs /= s
            cands = rng.choice(n, size=n_trials, replace=True, p=probs)
            cand_x = xt[torch.as_tensor(cands, dtype=torch.long, device=dev)]
            d2_c = (2.0 - 2.0 * (xt @ cand_x.T)).clamp_min(0.0)
            new_min = torch.minimum(min_d2.unsqueeze(1), d2_c)
            pick = int(cands[int(torch.argmin(new_min.sum(dim=0)).item())])
        centers[c_idx] = xt[pick]
        min_d2 = torch.minimum(min_d2, (2.0 - 2.0 * (xt @ centers[c_idx])).clamp_min(0.0))

    labels = torch.zeros(n, dtype=torch.long, device=dev)
    for _ in range(max_iter):
        new_labels = torch.empty(n, dtype=torch.long, device=dev)
        for s0 in range(0, n, 8192):
            e0 = min(n, s0 + 8192)
            new_labels[s0:e0] = torch.argmax(xt[s0:e0] @ centers.T, dim=1)
        if torch.equal(new_labels, labels):
            break
        labels = new_labels
        new_c = torch.zeros((k, d), dtype=torch.float32, device=dev)
        new_c.index_add_(0, labels, xt)
        cnt = torch.bincount(labels, minlength=k).float()
        empty = cnt < 0.5
        if empty.any():
            ridx = torch.as_tensor(rng.integers(0, n, size=int(empty.sum().item())), dtype=torch.long, device=dev)
            new_c[empty] = xt[ridx]
        centers = torch.nn.functional.normalize(new_c, dim=-1)
    return labels.cpu().numpy().astype(np.int64)


@torch.no_grad()
def run_sskm(
    x_eval: np.ndarray,
    x_lab: np.ndarray,
    y_lab: np.ndarray,
    num_classes: int,
    num_known: int,
    seed: int = 0,
    max_iter: int = 100,
    device: str = "cpu",
) -> np.ndarray:
    """Semi-Supervised K-Means (anchors Known 0..K-1 to D_L, discovers Novel K..C-1)."""
    dev = torch.device(device)
    xe = torch.as_tensor(l2_normalize(x_eval), dtype=torch.float32, device=dev)
    xl = torch.as_tensor(l2_normalize(x_lab), dtype=torch.float32, device=dev)
    yl = torch.as_tensor(y_lab, dtype=torch.long, device=dev)
    ne, d = xe.shape
    c, k = int(num_classes), int(num_known)
    rng = np.random.default_rng(seed)

    centers = torch.zeros((c, d), dtype=torch.float32, device=dev)
    for cls in range(k):
        m = (yl == cls)
        if m.any():
            centers[cls] = torch.nn.functional.normalize(xl[m].mean(dim=0, keepdim=True), dim=-1)[0]
        else:
            centers[cls] = xe[int(rng.integers(0, ne))]

    min_d2 = (2.0 - 2.0 * (xe @ centers[:k].T).max(dim=1).values).clamp_min(0.0)
    for cls in range(k, c):
        probs = min_d2.cpu().numpy().astype(np.float64)
        s = probs.sum()
        pick = int(rng.choice(ne, p=probs / s)) if s > 1e-12 else int(rng.integers(0, ne))
        centers[cls] = xe[pick]
        min_d2 = torch.minimum(min_d2, (2.0 - 2.0 * (xe @ centers[cls])).clamp_min(0.0))

    labels_e = torch.zeros(ne, dtype=torch.long, device=dev)
    for _ in range(max_iter):
        new_e = torch.empty(ne, dtype=torch.long, device=dev)
        for s0 in range(0, ne, 8192):
            e0 = min(ne, s0 + 8192)
            new_e[s0:e0] = torch.argmax(xe[s0:e0] @ centers.T, dim=1)
        if torch.equal(new_e, labels_e):
            break
        labels_e = new_e
        new_c = torch.zeros((c, d), dtype=torch.float32, device=dev)
        new_c.index_add_(0, yl, xl)
        new_c.index_add_(0, labels_e, xe)
        cnt = torch.bincount(yl, minlength=c) + torch.bincount(labels_e, minlength=c)
        empty = cnt < 1
        if empty.any():
            ridx = torch.as_tensor(rng.integers(0, ne, size=int(empty.sum().item())), dtype=torch.long, device=dev)
            new_c[empty] = xe[ridx]
        centers = torch.nn.functional.normalize(new_c, dim=-1)
    return labels_e.cpu().numpy().astype(np.int64)


def run_cap_ward(
    xs: np.ndarray,
    num_classes: int,
    xl: np.ndarray,
    yl: np.ndarray,
    fine_labels: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Anchored Cap-Ward merging with effective size n_eff(a) = min(|a|, N/C)."""
    xs_n = l2_normalize(xs)
    n, d = xs_n.shape
    c = int(num_classes)
    fine = np.unique(np.asarray(fine_labels, dtype=np.int64), return_inverse=True)[1].reshape(-1)
    m = int(fine.max()) + 1

    a_classes = np.unique(yl)
    k_anch = len(a_classes)
    n_nodes = m + k_anch
    n_bar = np.float32(n / float(c))

    cnt = np.zeros(n_nodes, dtype=np.float32)
    tot = np.zeros((n_nodes, d), dtype=np.float32)
    np.add.at(cnt, fine, 1.0)
    np.add.at(tot, fine, xs_n)

    xl_n = l2_normalize(xl)
    a_idx = {int(cls): m + j for j, cls in enumerate(a_classes)}
    lab_node = np.asarray([a_idx[int(cls)] for cls in yl], dtype=np.int64)
    np.add.at(cnt, lab_node, 1.0)
    np.add.at(tot, lab_node, xl_n)

    is_anchor = np.zeros(n_nodes, dtype=bool)
    is_anchor[m:] = True
    alive = cnt > 0
    allowed = alive[:, None] & alive[None, :] & ~(is_anchor[:, None] & is_anchor[None, :])
    np.fill_diagonal(allowed, False)

    safe = np.maximum(cnt, np.float32(1.0))
    mean = tot / safe[:, None]
    sq = np.sum(mean * mean, axis=1)
    d2 = np.maximum(np.float32(0.0), sq[:, None] + sq[None, :] - np.float32(2.0) * (mean @ mean.T))
    neff = np.minimum(cnt, n_bar)
    w = (neff[:, None] * neff[None, :]) / np.maximum(neff[:, None] + neff[None, :], np.float32(1e-12))
    s_raw = np.where(allowed, -w * d2, np.float32(-np.inf))

    row_argmax = np.argmax(s_raw, axis=1)
    row_max = s_raw[np.arange(n_nodes), row_argmax]
    parent = np.arange(n_nodes, dtype=np.int64)
    groups = int(alive.sum())

    while groups > c:
        a = int(np.argmax(row_max))
        if not np.isfinite(row_max[a]):
            break
        b = int(row_argmax[a])
        if is_anchor[b] or (not is_anchor[a] and cnt[b] > cnt[a]):
            a, b = b, a
        cnt[a] += cnt[b]
        tot[a] += tot[b]
        parent[b] = a
        alive[b] = False
        allowed[b, :] = False
        allowed[:, b] = False
        s_raw[b, :] = -np.inf
        s_raw[:, b] = -np.inf
        row_max[b] = -np.inf
        safe[a] = max(cnt[a], np.float32(1.0))
        mean[a] = tot[a] / safe[a]
        sq[a] = float(mean[a] @ mean[a])
        d2_a = np.maximum(np.float32(0.0), sq[a] + sq - np.float32(2.0) * (mean @ mean[a]))
        neff[a] = min(cnt[a], n_bar)
        w_a = (neff[a] * neff) / np.maximum(neff[a] + neff, np.float32(1e-12))
        rs = np.where(allowed[a, :], -w_a * d2_a, np.float32(-np.inf))
        s_raw[a, :] = rs
        s_raw[:, a] = rs
        row_argmax[a] = int(np.argmax(rs))
        row_max[a] = rs[row_argmax[a]]
        improved = rs > row_max
        row_max[improved] = rs[improved]
        row_argmax[improved] = a
        stale = alive & ((row_argmax == b) | ((row_argmax == a) & (~improved)))
        if stale.any():
            idx_s = np.where(stale)[0]
            ra = np.argmax(s_raw[idx_s], axis=1)
            row_argmax[idx_s] = ra
            row_max[idx_s] = s_raw[idx_s, ra]
        groups -= 1

    def _root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    roots = np.asarray([_root(i) for i in range(n_nodes)], dtype=np.int64)
    _, pred = np.unique(roots[fine], return_inverse=True)
    pred = pred.astype(np.int64)
    centres = group_centres(xs_n, pred, c)
    return pred, centres


def run_finch(x: np.ndarray, c: int, dev: str = "cpu") -> Tuple[np.ndarray, np.ndarray]:
    """FINCH (Sarfraz et al., CVPR 2019) 1-NN hierarchy with greedy cosine merge to C."""
    x = l2_normalize(x)
    n = len(x)
    cur_x = x
    cur_lab = np.arange(n, dtype=np.int64)
    prev_lab, prev_cent = cur_lab, cur_x
    while True:
        m = len(cur_x)
        if m <= c:
            break
        nn1 = g._nearest(cur_x, 1, dev)[:, 0]
        rows = np.arange(m)
        a = csr_matrix((np.ones(m, dtype=np.float32), (rows, nn1)), shape=(m, m))
        adj = a + a.T + (a @ a.T)
        n_comp, comp = connected_components(adj, directed=False)
        if n_comp >= m:
            break
        next_lab = comp[cur_lab]
        tot = np.zeros((n_comp, x.shape[1]), dtype=np.float32)
        np.add.at(tot, next_lab, x)
        next_cent = l2_normalize(tot)
        if n_comp < c:
            break
        prev_lab, prev_cent = next_lab, next_cent
        cur_lab, cur_x = next_lab, next_cent
        if n_comp == c:
            return cur_lab, cur_x

    m = len(prev_cent)
    if m > c:
        sizes = np.bincount(prev_lab, minlength=m).astype(np.float64)
        tot = np.zeros((m, x.shape[1]), dtype=np.float32)
        np.add.at(tot, prev_lab, x)
        cent = l2_normalize(tot)
        alive = np.ones(m, dtype=bool)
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
            alive[b] = False
            sim[b, :] = -9.0
            sim[:, b] = -9.0
            row_max[b] = -9.0
            ca = l2_normalize(tot[a:a + 1])[0]
            cent[a] = ca
            rs = (cent @ ca).astype(np.float32)
            rs[~alive] = -9.0
            rs[a] = -9.0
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
            groups -= 1
        keep = np.where(alive)[0]
        centres = l2_normalize(tot[keep])
        pred = (x @ centres.T).argmax(1).astype(np.int64)
        return pred, centres
    return prev_lab, prev_cent


def run_anchored_avg_linkage(
    xl: np.ndarray,
    yl: np.ndarray,
    xu: np.ndarray,
    k_known: int,
    c: int,
    micro: np.ndarray,
    room_arr: Optional[np.ndarray],
    m_min: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Dense anchored average-linkage on 5C micro-prototypes with optional anchor room."""
    xl = l2_normalize(xl)
    xu = l2_normalize(xu)
    yl = np.asarray(yl, np.int64)
    micro = np.unique(micro, return_inverse=True)[1].reshape(-1)
    lab = np.concatenate([yl, k_known + micro])
    m = k_known + int(micro.max()) + 1
    xa = np.vstack([xl, xu])
    size = np.bincount(lab, minlength=m).astype(np.float64)
    total = np.zeros((m, xu.shape[1]), dtype=np.float32)
    np.add.at(total, lab, xa)
    n_lab = np.bincount(yl, minlength=k_known).astype(np.float64)
    alive = np.ones(m, dtype=bool)
    n_free = c - k_known
    free = int((size[k_known:] >= m_min).sum())

    cent = l2_normalize(total)
    sim = (cent @ cent.T).astype(np.float32)
    np.fill_diagonal(sim, -9.0)
    sim[:k_known, :k_known] = -9.0
    if room_arr is not None:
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
            ids = np.where(alive & ((size >= m_min) | (np.arange(m) < k_known)))[0]
            if len(ids) <= c:
                break
            cm = l2_normalize(total[ids])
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
                row_arg[a] = int(np.argmax(sim[a]))
                row_max[a] = sim[a, row_arg[a]]
                row_arg[b] = int(np.argmax(sim[b]))
                row_max[b] = sim[b, row_arg[b]]
                continue
        if b < k_known:
            a, b = b, a
        free -= int(a >= k_known and size[a] >= m_min) + int(b >= k_known and size[b] >= m_min)
        size[a] += size[b]
        total[a] += total[b]
        alive[b] = False
        free += int(a >= k_known and size[a] >= m_min)

        sim[b, :] = -9.0
        sim[:, b] = -9.0
        row_max[b] = -9.0
        ca = l2_normalize(total[a:a + 1])[0]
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
    centres = l2_normalize(total[keep])
    pred = (xu @ centres.T).argmax(1).astype(np.int64)
    return pred, centres


# =============================================================================
# SHARED MUTUAL K-NN GRAPH, MNG-2P-S, AND SAME-GRAPH BASELINES
# =============================================================================
def build_shared_graph(
    xl: np.ndarray, yl: np.ndarray, xu: np.ndarray, k_known: int, c: int, micro: np.ndarray, dev: str = "cpu"
) -> dict:
    """Build 5C micro-prototype mutual k-NN Jaccard graph W using mng_group primitives."""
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
    return {
        "xl": xl, "yl": yl, "xu": xu, "xa": xa, "mic": mic, "lab": lab,
        "k_known": k_known, "c": c, "kk": kk, "m_min": m_min, "m": m,
        "w": w, "size": size, "total": total, "n_lab": n_lab, "idx": idx,
        "t_graph": time.perf_counter() - t0,
    }


def _reconstruct_cut(steps, count, m, size0, total0, k_known, n_free, m_min, mic):
    count_arr = np.asarray(count)
    enough = np.where(count_arr >= n_free)[0]
    stop = int(enough[-1]) if len(enough) else int(np.where(count_arr == count_arr.max())[0][-1])

    size, total = size0.copy(), total0.copy()
    parent = np.arange(m, dtype=np.int64)
    alive = np.ones(m, dtype=bool)

    def root(a: int) -> int:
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
    keep_lut = np.full(m, -1, dtype=np.int64)
    keep_lut[keep] = np.arange(len(keep), dtype=np.int64)
    pre_pred = keep_lut[group[k_known + mic]]
    return keep, total, centres, pre_pred, stop


def merge_graph(graph_ctx: dict, room_arr: Optional[np.ndarray], mode: str = "mng") -> dict:
    """Sparse-graph agglomerative merging supporting mng, ganc, sparse_avglink, mng_no_intvol, mng_raw."""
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
        if mode in ("mng", "mng_no_intvol"):
            return v / max(min(vol[a], vol[b]), 1e-9)
        if mode == "mng_raw":
            return v
        if mode == "sparse_avglink":
            return float(np.dot(cent_cur[a], cent_cur[b]))
        if mode == "ganc":
            va, vb = max(vol[a], 1e-9), max(vol[b], 1e-9)
            return ((assoc_in[a] + assoc_in[b] + 2.0 * v) / (va + vb)) - (assoc_in[a] / va + assoc_in[b] / vb)
        raise ValueError(f"Unsupported mode: {mode}")

    alive = np.ones(m, dtype=bool)
    version = np.zeros(m, dtype=np.int64)
    free = int((size[k_known:] >= m_min).sum())
    steps, count = [], [free]

    heap = []
    for a in range(m):
        for b, v in near[a].items():
            if a < b and not (a < k_known and b < k_known):
                heapq.heappush(heap, (-strength(a, b, v), a, b, 0, 0))

    def join(a: int, b: int) -> None:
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
        elif mode != "mng_no_intvol":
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

    keep, _, centres, pre_pred, _ = _reconstruct_cut(
        steps, count, m, size0, total0, k_known, n_free, m_min, graph_ctx["mic"]
    )
    post_pred = (graph_ctx["xu"] @ centres.T).argmax(1).astype(np.int64)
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


def compute_room_from_pass1(
    pred1: np.ndarray,
    n_lab: np.ndarray,
    k_known: int,
    use_dispersion_s: bool = True,
    clip_upper: Optional[float] = None,
):
    """Dispersion-adaptive two-pass anchor room estimator R_a."""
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


def run_mng_twopass_s(
    graph_ctx: dict,
    use_dispersion_s: bool = True,
    clip_upper: Optional[float] = None,
    merge_mode: str = "mng",
) -> dict:
    """Run Pass 1 (MNG^-) -> estimate anchor room R_a -> Pass 2 (MNG-2p-s)."""
    p1 = merge_graph(graph_ctx, room_arr=None, mode=merge_mode)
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
    p2 = merge_graph(graph_ctx, room_arr=room_arr, mode=merge_mode)
    p2.update({
        "room_arr": room_arr, "r_hat": r_hat, "s_disp": s_disp, "mult": mult,
        "fb_mng_minus": False, "p1_pred": p1["pred"], "p1_centres": p1["centres"],
        "t_pass1": p1["t_heap"], "t_pass2": p2["t_heap"],
    })
    return p2


def run_gca_agg_5c(
    xl: np.ndarray,
    yl: np.ndarray,
    xu: np.ndarray,
    k_known: int,
    c: int,
    mic: np.ndarray,
    dev: str = "cpu",
    room_arr: Optional[np.ndarray] = None,
    m_min: int = 3,
    base_k: int = 5,
) -> dict:
    """Guided Cluster Aggregation (GCA-Agg) affinity on 5C micro-prototypes + K locked anchors."""
    xl = g._l2(np.asarray(xl, np.float32))
    xu = g._l2(np.asarray(xu, np.float32))
    yl = np.asarray(yl, np.int64)
    xa = np.vstack([xl, xu])
    n_all = len(xa)
    mic = np.unique(mic, return_inverse=True)[1].reshape(-1)
    lab = np.concatenate([yl, k_known + mic])
    m = k_known + int(mic.max()) + 1

    nn_idx = g._nearest(xa, base_k, dev)
    a_sp = csr_matrix(
        (np.ones(n_all * base_k, dtype=np.float32), (np.repeat(np.arange(n_all), base_k), nn_idx.ravel())),
        shape=(n_all, n_all),
    )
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
    return merge_graph(ctx, room_arr=room_arr, mode="mng_raw")


def run_gdl_5c(
    xl: np.ndarray,
    yl: np.ndarray,
    xu: np.ndarray,
    k_known: int,
    c: int,
    mic: np.ndarray,
    dev: str = "cpu",
    room_arr: Optional[np.ndarray] = None,
    m_min: int = 3,
) -> dict:
    """Graph Degree Linkage (Zhang et al., ECCV 2012) on directed k-NN graph with 5C micros."""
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
    a_sp = csr_matrix(
        (sims.ravel().astype(np.float32), (np.repeat(np.arange(n_all), kk), nn_idx.ravel())),
        shape=(n_all, n_all),
    )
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

    def gdl_score(a: int, b: int) -> float:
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

    def join(a: int, b: int) -> None:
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

    keep, _, centres, _, _ = _reconstruct_cut(steps, count, m, size0, total0, k_known, n_free, m_min, mic)
    pred = (xu @ centres.T).argmax(1).astype(np.int64)
    return {"pred": pred, "centres": centres, "t_total": time.perf_counter() - t0}


def audit_room_overflow(
    pre_pred: np.ndarray,
    post_pred: np.ndarray,
    y_true: np.ndarray,
    room_arr: Optional[np.ndarray],
    k_known: int,
) -> Dict[str, float]:
    """Measure pre- vs. post-reassignment anchor room overflow and Known contamination."""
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
