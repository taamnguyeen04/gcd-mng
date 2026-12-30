"""E3 — Same-Dataset, Same-Checkpoint Controlled IR Sweep (NCD_GCD (2).docx Section 3).

Step 1 (`--phase extract`):
  Extracts full pre-imbalance embedding pools ONCE on RTX 4050 (inference only, zero training):
    - CIFAR-100: 50,000 train + 10,000 test (using Frozen DINOv2 ViT-B/14 and local BaCon c100_A.pt)
    - ImageNet-100: 126,689 train + 5,000 val (using Frozen DINOv2 ViT-B/14 and local BaCon in100_A.pt)
  Saves compact float16 .npz pools to `mng_validation_campaign/e3_pools/`.

Step 2 (`--phase sweep`):
  Holds C, Known/Novel identities, fixed balanced D_L, balanced Test, AND fixed total N_DU
  constant across target IR in {1, 10, 50, 100, 200} (plus 213 on IN100). ZERO oversampling/duplication.
  Uses 3 pre-registered resampling seeds (0, 1, 2) with exact paired sample indices across ALL methods:
    k-means, SSKM, CW-5C, AvgLink-5C, MNG- (room off), MNG-2p, MNG (50/50),
    plus Volume ablations WITH ROOM OFF: V0_raw_noroom, V1_ext_noroom, V2_full_noroom.
  Evaluates BOTH D_U and strictly inductive balanced Test!
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

V14_DIR = Path(r"D:\gcd-hosts\gcd-mng\chung\v14")
WT_DIR = V14_DIR / "worktree_v8"
CAMP_DIR = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\mng_validation_campaign")
POOL_DIR = CAMP_DIR / "e3_pools"
POOL_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(V14_DIR))
sys.path.insert(0, str(WT_DIR))
sys.path.insert(0, str(WT_DIR / "sowf_a6000"))
sys.path.insert(0, str(CAMP_DIR / "scripts"))


def _extract_loader(bb, loader, dev):
    from backbone_adapter import forward_backbone_tokens
    xs, ys = [], []
    with torch.inference_mode():
        for i, batch in enumerate(loader):
            img = batch[0].to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                cls_tok, _, _ = forward_backbone_tokens(bb, img)
            xs.append(F.normalize(cls_tok.float(), dim=-1).cpu().numpy().astype(np.float16))
            ys.append(np.asarray(batch[1], dtype=np.int64).reshape(-1))
            if (i + 1) % 200 == 0:
                print(f"    batch {i+1}/{len(loader)}", flush=True)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def extract_pools(targets: list[str], batch_size: int = 128):
    os.environ.setdefault("SIMGCD_DINO_REPO", r"D:\gcd-hosts\BaCon\dinov2_offline\dinov2_repo")
    os.environ.setdefault("SIMGCD_DINO_WEIGHTS", r"D:\gcd-hosts\BaCon\dinov2_offline\checkpoints\dinov2_vitb14_pretrain.pth")
    os.environ.setdefault("SIMGCD_CIFAR100_ROOT", r"D:\data\cifar100")
    os.environ.setdefault("SIMGCD_IMAGENET_ROOT", r"D:\data\imagenet100_local")

    from backbone_adapter import load_backbone
    from data.augmentations import get_transform
    from data.cifar import CustomCIFAR100

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, tf = get_transform("imagenet", image_size=224, args=Namespace(image_size=224, interpolation=3, crop_pct=0.875))

    def get_c100():
        tr = CustomCIFAR100(root=r"D:\data\cifar100", train=True, transform=tf, download=False)
        te = CustomCIFAR100(root=r"D:\data\cifar100", train=False, transform=tf, download=False)
        # Canonical BaCon CIFAR-100 Known/Novel split (K=80, C=100)
        d = WT_DIR / "data_uq_idxs_bacon" / "cifar100_k80_imb100"
        lk = [int(i) for i in torch.load(d / "l_k_uq_idxs.pt", map_location="cpu", weights_only=False)]
        kn = sorted({int(tr.targets[i]) for i in lk})
        rm = {c: i for i, c in enumerate(kn + [c for c in range(100) if c not in set(kn)])}
        tr.target_transform = lambda y: rm[int(y)]
        te.target_transform = lambda y: rm[int(y)]
        return tr, te, 80, 100

    def get_in100():
        from data.get_datasets import get_class_splits
        sa = get_class_splits(Namespace(dataset_name="imagenet_100", prop_train_labels=0.5, seed=0, imb_ratio=None, use_ssb_splits=True))
        tr = ImageFolder(r"D:\data\imagenet100_local\train", transform=tf)
        te = ImageFolder(r"D:\data\imagenet100_local\val", transform=tf)
        # Map ImageFolder classes onto canonical SSB Known (50) + Novel (50) ordering
        # Note: SSB train_classes are sorted indices into ImageFolder classes
        kn = sorted(int(c) for c in sa.train_classes)
        un = sorted(int(c) for c in sa.unlabeled_classes)
        rm = {c: i for i, c in enumerate(kn + un)}
        tr.target_transform = lambda y: rm[int(y)]
        te.target_transform = lambda y: rm[int(y)]
        return tr, te, len(kn), len(kn) + len(un)

    specs = [
        ("c100_frozen", "c100", None),
        ("c100_bacon_ckpt", "c100", Path(r"D:\gcd-hosts\Ke_hoach_y_tuong_1_2\ood_truoc_28_12\ckpt\c100_A.pt")),
        ("in100_frozen", "in100", None),
        ("in100_bacon_ckpt", "in100", Path(r"D:\gcd-hosts\Ke_hoach_y_tuong_1_2\ood_truoc_28_12\ckpt\in100_A.pt")),
    ]
    ds_cache = {}
    for name, ds_k, ckpt_p in specs:
        if targets and name not in targets:
            continue
        out_p = POOL_DIR / f"{name}.npz"
        if out_p.is_file():
            print(f"[SKIP] {out_p} already exists", flush=True)
            continue
        t0 = time.time()
        print(f"\n[E3 EXTRACT] {name} on {dev} ...", flush=True)
        if ds_k not in ds_cache:
            ds_cache[ds_k] = get_c100() if ds_k == "c100" else get_in100()
        tr_ds, te_ds, K, C = ds_cache[ds_k]

        if ckpt_p is None:
            bb = load_backbone("dinov2_vitb14", pretrained=True).to(dev).eval()
        else:
            bb = load_backbone("dinov2_vitb14", pretrained=False).to(dev).eval()
            ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False, mmap=True)
            sd = {k.removeprefix("module."): v for k, v in ck["cl_backbone"].items()}
            bb.load_state_dict(sd, strict=True)

        tr_ld = DataLoader(tr_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=(dev.type == "cuda"))
        te_ld = DataLoader(te_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=(dev.type == "cuda"))
        x_tr, y_tr = _extract_loader(bb, tr_ld, dev)
        x_te, y_te = _extract_loader(bb, te_ld, dev)
        np.savez_compressed(out_p, x_train=x_tr, y_train=y_tr, x_test=x_te, y_test=y_te, num_known=np.int64(K), num_classes=np.int64(C))
        print(f"[SAVED] {out_p} train={x_tr.shape} test={x_te.shape} ({time.time()-t0:.1f}s)", flush=True)
        del bb
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def _make_ir_counts(c: int, n_max: int, ir: float, target_total: int) -> np.ndarray:
    """Exponential long-tail count vector across C classes matching target_total strictly without duplication."""
    if ir <= 1.0:
        base = target_total // c
        rem = target_total - base * c
        cnts = np.full(c, base, dtype=np.int64)
        cnts[:rem] += 1
        return cnts
    raw = n_max * (ir ** (-np.arange(c, dtype=np.float64) / max(1, c - 1)))
    cnts = np.maximum(1, np.round(raw).astype(np.int64))
    # Adjust proportionally so sum(cnts) == target_total while staying >= 1 and <= n_max
    if cnts.sum() != target_total:
        scale = float(target_total) / float(cnts.sum())
        cnts = np.clip(np.round(raw * scale).astype(np.int64), 1, n_max)
        # Fine-tune top classes to hit exact target_total
        diff = target_total - int(cnts.sum())
        idx = 0
        while diff != 0:
            j = idx % c
            if diff > 0 and cnts[j] < n_max:
                cnts[j] += 1; diff -= 1
            elif diff < 0 and cnts[j] > 1:
                cnts[j] -= 1; diff += 1
            idx += 1
            if idx > c * 20:
                break
    return cnts


def run_sweep(pool_names: list[str] | None = None):
    import mng_group as g
    import run_part_b_revision as pb
    import run_e1_e2_e4_e5_e6ac as camp
    from sowf_a6000 import ebward_plugin as ebp, eval_suite as ev

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []

    cfgs = [
        ("c100_frozen", "c100", "Frozen DINOv2", 10, 480, [1, 10, 50, 100, 200]),
        ("c100_bacon_ckpt", "c100", "BaCon_ck_ep99", 10, 480, [1, 10, 50, 100, 200]),
        ("in100_frozen", "in100", "Frozen DINOv2", 20, 1200, [1, 10, 50, 100, 200, 213]),
        ("in100_bacon_ckpt", "in100", "BaCon_ck_ep99", 20, 1200, [1, 10, 50, 100, 200, 213]),
    ]
    for pname, ds_k, host_lbl, n_dl_per_cls, n_max_du, ir_list in cfgs:
        if pool_names and pname not in pool_names:
            continue
        fp = POOL_DIR / f"{pname}.npz"
        if not fp.is_file():
            print(f"[MISSING POOL] {fp} — run --phase extract first", flush=True)
            continue
        print(f"\n=== [E3 SWEEP] {pname} ({ds_k}, {host_lbl}) ===", flush=True)
        with np.load(fp) as z:
            x_tr = ev.l2_norm(z["x_train"].astype(np.float32))
            y_tr = z["y_train"].astype(np.int64)
            x_te = ev.l2_norm(z["x_test"].astype(np.float32))
            y_te = z["y_test"].astype(np.int64)
            k = int(z["num_known"])
            c = int(z["num_classes"])

        # Common total N_DU fixed to the sum of the highest IR (200) so EVERY IR in {1..200} has exact same N_DU!
        raw_200 = np.maximum(1, np.round(n_max_du * (200.0 ** (-np.arange(c) / (c - 1))))).astype(np.int64)
        n_common = int(raw_200.sum())
        print(f"  K={k}, C={c}, fixed balanced D_L={n_dl_per_cls}/class, common N_DU={n_common}", flush=True)

        for rseed in (0, 1, 2):
            rng = np.random.default_rng(1000 + rseed)
            # Fixed class rank permutation (interleaved across Known/Novel so Known & Novel share identical imbalance!)
            cls_perm = rng.permutation(c)
            # Carve out fixed balanced D_L FIRST (never changes across IR!)
            dl_idx, rem_by_cls = [], {}
            for cls in range(c):
                ci = np.where(y_tr == cls)[0]
                perm = rng.permutation(ci)
                if cls < k:
                    dl_idx.extend(perm[:n_dl_per_cls].tolist())
                    rem_by_cls[cls] = perm[n_dl_per_cls:]
                else:
                    rem_by_cls[cls] = perm
            xl, yl = x_tr[dl_idx], y_tr[dl_idx]
            n_lab = np.bincount(yl, minlength=k).astype(np.float64)

            for ir in ir_list:
                # Cap per-class count at available pool size
                max_avail = min(len(rem_by_cls[cls]) for cls in range(c))
                n_max_eff = min(n_max_du, max_avail)
                tgt_cnts = _make_ir_counts(c, n_max_eff, float(ir), min(n_common, max_avail * c))
                # Assign tgt_cnts[rank] to cls_perm[rank]
                du_idx = []
                cls_cnts = np.zeros(c, dtype=np.int64)
                for rank, cls in enumerate(cls_perm):
                    take = min(int(tgt_cnts[rank]), len(rem_by_cls[cls]))
                    du_idx.extend(rem_by_cls[cls][:take].tolist())
                    cls_cnts[cls] = take
                xu, yu = x_tr[du_idx], y_tr[du_idx]
                realized_ir = float(cls_cnts.max()) / max(1.0, float(cls_cnts.min()))
                counts_tot = cls_cnts + np.bincount(yl, minlength=c)
                n_u = len(xu)
                kk = max(4, int(round(g.K_FACTOR * np.sqrt(n_u / c))))
                m_min = max(g.M_MIN, int(round(kk / g.M_DIV)))
                xa = np.vstack([xl, xu])

                p_km = ev.run_greedy_kmeans_gpu(xu, c, seed=0)
                p_ss = ev.run_sskm_gpu(xu, xl, yl, c, k, seed=0)
                micro = ev.run_greedy_kmeans_gpu(xu, min(n_u, g.MICRO * c), seed=0)
                p_cw5 = ebp.eb_ward_merge(xu, c, xl=xl, yl=yl, fine_labels=micro, mode="cap_ward")["pred"]
                p_avg5, c_avg5 = pb.anchored_avg_linkage(xl, yl, xu, k, c, micro, g.ROOM[0] * n_lab + g.ROOM[1], m_min)

                mic = np.unique(micro, return_inverse=True)[1].reshape(-1)
                lab = np.concatenate([yl, k + mic])
                m = k + int(mic.max()) + 1
                sz0 = np.bincount(lab, minlength=m)
                tt0 = np.zeros((m, xu.shape[1]), np.float64); np.add.at(tt0, lab, xa)
                w, _, _ = camp.build_graph_w(xa, lab, m, kk, dev, "mutual", "jaccard")

                # Room-OFF mechanism ablations (isolated from room prior!)
                c_raw_off, _, _, _ = camp.controlled_merge(w, sz0, tt0, k, c - k, m_min, n_lab, None, "raw", True)
                c_ext_off, _, _, _ = camp.controlled_merge(w, sz0, tt0, k, c - k, m_min, n_lab, None, "external", True)
                c_mng_off, _, _, _ = camp.controlled_merge(w, sz0, tt0, k, c - k, m_min, n_lab, None, "full", True)
                p_mng_off = (xu @ c_mng_off.T).argmax(1)

                # Two-Pass MNG (assumption-free)
                ratios = [int((p_mng_off == a).sum()) / float(n_lab[a]) for a in range(k) if n_lab[a] >= 3]
                r_2p = float(np.clip(np.median(ratios) if ratios else 1.0, 0.1, 10.0))
                c_mng_2p, _, _, _ = camp.controlled_merge(w, sz0, tt0, k, c - k, m_min, n_lab, g.ROOM[0] * r_2p * n_lab + g.ROOM[1], "full", True)
                c_mng_50, _, _, _ = camp.controlled_merge(w, sz0, tt0, k, c - k, m_min, n_lab, g.ROOM[0] * n_lab + g.ROOM[1], "full", True)

                true_du_dl = float((yu < k).sum()) / max(1, len(yl))
                for mn, pr_du, cents in [
                    ("k-means", p_km, None), ("SSKM", p_ss, None), ("CW-5C", p_cw5, None),
                    ("AvgLink-5C", p_avg5, c_avg5),
                    ("V0_raw_noroom", (xu @ c_raw_off.T).argmax(1), c_raw_off),
                    ("V1_ext_noroom", (xu @ c_ext_off.T).argmax(1), c_ext_off),
                    ("MNG-_full_noroom", p_mng_off, c_mng_off),
                    ("MNG-2p", (xu @ c_mng_2p.T).argmax(1), c_mng_2p),
                    ("MNG-50/50", (xu @ c_mng_50.T).argmax(1), c_mng_50),
                ]:
                    m_du = camp.rich_eval(yu, pr_du, k, c, counts_tot)
                    ind_all = float("nan")
                    if cents is not None:
                        ind_all = camp.rich_eval(y_te, (x_te @ cents.T).argmax(1), k, c, np.ones(c, np.int64))["All"]
                    rows.append({
                        "pool": pname, "dataset": ds_k, "host": host_lbl, "resample_seed": rseed,
                        "target_ir": ir, "realized_ir": round(realized_ir, 1), "N_du": n_u,
                        "k_nn": kk, "m_min": m_min, "true_du_dl_ratio": round(true_du_dl, 3),
                        "r_2p": round(r_2p, 3) if mn == "MNG-2p" else "",
                        "method": mn, "Test_ind_All": round(ind_all, 3) if np.isfinite(ind_all) else "",
                        **m_du,
                    })
                print(f"  done {pname} s{rseed} IR={ir:3d} (real={realized_ir:.1f}, N={n_u}, r_2p={r_2p:.2f})", flush=True)

    camp.write_csv(CAMP_DIR / "data" / "e3_controlled_ir_sweep.csv", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["extract", "sweep", "both"], default="both")
    ap.add_argument("--only", default="", help="comma-separated pool names")
    ap.add_argument("--batch", type=int, default=128)
    a = ap.parse_args()
    only = [x.strip() for x in a.only.split(",") if x.strip()] if a.only else None
    if a.phase in ("extract", "both"):
        extract_pools(only or [], batch_size=a.batch)
    if a.phase in ("sweep", "both"):
        run_sweep(only)


if __name__ == "__main__":
    main()
