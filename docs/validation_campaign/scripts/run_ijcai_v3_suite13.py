"""Suite 13 (Phase 7 Item 2): Independent confirmation test for s_coef=2 in e^{2s}.

Extracts full pre-imbalance training embedding pools on RTX 4050 (inference only, zero training)
from 3 checkpoints whose hosts were NOT used when adjusting the e^{2s} room formula:
  1. SimGCD IN100 (e6b_in100_s0_simgcd/last.pt, epoch 95)
  2. SimGCD C100  (e6b_c100_s0_simgcd/last.pt, epoch 95)
  3. RLCD IN100 DINO ViT-B/16 (runs_rlcd/rlcd_in100_s0_200ep_dino1_dlr/last.pt, epoch 200)

Excludes runs_rlcd/_transfer/rlcd_in100_s0_100ep_dinov2/last.pt (stopped at epoch 55/100).

Pre-registered criteria (SUITE13_TIEU_CHI_TRUOC_KHI_CHAY.md):
  s_coef=2 is CONFIRMED if simultaneously, over IR in {10, 50, 100, 200}:
    (a) mean D_U All of s_coef=2 > s_coef=1 on ALL 3 pools;
    (b) mean D_U All of s_coef=2 >= MNG^- - 0.50 pp on EACH pool.
"""
from __future__ import annotations

import argparse
import csv
import gc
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
PACK_V3 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v3")
OUT_CSV = PACK_V3 / "suite13_indep_s_coef.csv"

for _p in (str(CAMP_DIR / "scripts"), str(V14_DIR), str(WT_DIR), str(WT_DIR / "sowf_a6000")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class _Remap:
    def __init__(self, m: dict[int, int]):
        self.m = m

    def __call__(self, y):
        return self.m[int(y)]


def _extract_loader(bb, loader, dev, is_rlcd: bool = False):
    from backbone_adapter import forward_backbone_tokens
    xs, ys = [], []
    with torch.inference_mode():
        for i, batch in enumerate(loader):
            img = batch[0].to(dev, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
                if is_rlcd:
                    ori_feat, _ = bb(img)
                    feat = ori_feat
                else:
                    feat, _, _ = forward_backbone_tokens(bb, img)
            xs.append(F.normalize(feat.float(), dim=-1).cpu().numpy().astype(np.float16))
            ys.append(np.asarray(batch[1], dtype=np.int64).reshape(-1))
            if (i + 1) % 250 == 0:
                print(f"    batch {i+1}/{len(loader)}", flush=True)
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def extract_pools(batch_size: int = 128):
    os.environ.setdefault("SIMGCD_DINO_REPO", r"D:\gcd-hosts\BaCon\dinov2_offline\dinov2_repo")
    os.environ.setdefault("SIMGCD_DINO_WEIGHTS", r"D:\gcd-hosts\BaCon\dinov2_offline\checkpoints\dinov2_vitb14_pretrain.pth")
    os.environ.setdefault("SIMGCD_CIFAR100_ROOT", r"D:\data\cifar100")
    os.environ.setdefault("SIMGCD_IMAGENET_ROOT", r"D:\data\imagenet100_local")

    from backbone_adapter import load_backbone
    from data.augmentations import get_transform
    from data.cifar import CustomCIFAR100
    from data.get_datasets import get_class_splits
    from train_rlcd_v14 import TokViT

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.enabled = False
    torch.backends.cudnn.benchmark = False
    _, tf = get_transform("imagenet", image_size=224, args=Namespace(image_size=224, interpolation=3, crop_pct=0.875))

    def get_c100():
        tr = CustomCIFAR100(root=r"D:\data\cifar100", train=True, transform=tf, download=False)
        d = WT_DIR / "data_uq_idxs_bacon" / "cifar100_k80_imb100"
        lk = [int(i) for i in torch.load(d / "l_k_uq_idxs.pt", map_location="cpu", weights_only=False)]
        kn = sorted({int(tr.targets[i]) for i in lk})
        rm = {c: i for i, c in enumerate(kn + [c for c in range(100) if c not in set(kn)])}
        tr.target_transform = _Remap(rm)
        return tr, 80, 100

    def get_in100():
        sa = get_class_splits(Namespace(dataset_name="imagenet_100", prop_train_labels=0.5, seed=0, imb_ratio=None, use_ssb_splits=True))
        tr = ImageFolder(r"D:\data\imagenet100_local\train", transform=tf)
        kn = sorted(int(c) for c in sa.train_classes)
        un = sorted(int(c) for c in sa.unlabeled_classes)
        rm = {c: i for i, c in enumerate(kn + un)}
        tr.target_transform = _Remap(rm)
        return tr, len(kn), len(kn) + len(un)

    specs = [
        ("c100_simgcd_ckpt", "c100", CAMP_DIR / "e6b_runs" / "e6b_c100_s0_simgcd" / "last.pt", False),
        ("in100_simgcd_ckpt", "in100", CAMP_DIR / "e6b_runs" / "e6b_in100_s0_simgcd" / "last.pt", False),
        ("in100_rlcd_dino1_ckpt", "in100", Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\runs_rlcd\rlcd_in100_s0_200ep_dino1_dlr\last.pt"), True),
    ]
    ds_cache = {}
    for name, ds_k, ckpt_p, is_rlcd in specs:
        out_p = POOL_DIR / f"{name}.npz"
        if out_p.is_file():
            print(f"[SKIP] {out_p} already exists", flush=True)
            continue
        if not ckpt_p.is_file():
            print(f"[MISSING CKPT] {ckpt_p}", flush=True)
            continue
        t0 = time.time()
        print(f"\n[SUITE 13 EXTRACT] {name} from {ckpt_p} on {dev} ...", flush=True)
        if ds_k not in ds_cache:
            ds_cache[ds_k] = get_c100() if ds_k == "c100" else get_in100()
        tr_ds, K, C = ds_cache[ds_k]

        ck = torch.load(str(ckpt_p), map_location="cpu", weights_only=False, mmap=True)
        print(f"  ckpt epoch={ck.get('epoch')}", flush=True)
        if is_rlcd:
            bb = TokViT(patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, qkv_bias=True, num_classes=0)
            sd_m = ck["model"]
            bb_sd = {k.removeprefix("backbone."): v for k, v in sd_m.items() if k.startswith("backbone.") and not k.startswith("backbone.head.")}
            msg = bb.load_state_dict(bb_sd, strict=False)
            print(f"  TokViT load: missing={msg.missing_keys}, unexpected={msg.unexpected_keys}", flush=True)
            if msg.missing_keys or msg.unexpected_keys:
                print(f"  [ABORT POOL] unexpected mismatch in {name}", flush=True)
                continue
        else:
            bb = load_backbone("dinov2_vitb14", pretrained=True)
            bb_sd = {k.removeprefix("module."): v for k, v in ck["modules"]["backbone"].items()}
            msg = bb.load_state_dict(bb_sd, strict=False)
            assert not msg.unexpected_keys, f"Unexpected keys: {msg.unexpected_keys}"
            print(f"  DINOv2+block11 load: applied {len(bb_sd)} keys (missing frozen={len(msg.missing_keys)}, unexpected=0)", flush=True)

        bb = bb.to(dev).eval()
        tr_ld = DataLoader(tr_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=False)
        x_tr, y_tr = _extract_loader(bb, tr_ld, dev, is_rlcd=is_rlcd)
        np.savez_compressed(out_p, x_train=x_tr, y_train=y_tr, num_known=np.int64(K), num_classes=np.int64(C))
        print(f"[SAVED] {out_p} train={x_tr.shape} ({time.time()-t0:.1f}s)", flush=True)
        del bb, ck
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def run_sweep():
    import mng_group as g
    import mng_v3_core as v3
    import run_ijcai_v3_suite11 as s11mod
    import run_part_b_revision as pb
    from sowf_a6000 import eval_suite as ev

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pools = [
        ("in100_simgcd_ckpt", POOL_DIR / "in100_simgcd_ckpt.npz", 50, 100, 20),
        ("c100_simgcd_ckpt", POOL_DIR / "c100_simgcd_ckpt.npz", 80, 100, 10),
        ("in100_rlcd_dino1_ckpt", POOL_DIR / "in100_rlcd_dino1_ckpt.npz", 50, 100, 20),
    ]
    irs = [1, 10, 50, 100, 200]
    rows = []
    t0 = time.time()
    print(f"\n=== SUITE 13 SWEEP (dev={dev}) ===", flush=True)
    for pname, ppath, k, c, n_lab_cls in pools:
        if not ppath.is_file():
            print(f"[MISSING POOL] {ppath}", flush=True)
            continue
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
                        if diff <= 0:
                            break
                        if alloc[r] > 1:
                            alloc[r] -= 1
                            diff -= 1
                elif diff < 0:
                    for r in np.argsort(-(cap - alloc)):
                        if diff >= 0:
                            break
                        if alloc[r] < cap[r]:
                            alloc[r] += 1
                            diff += 1

                du_idx = []
                true_du_known = np.zeros(k, dtype=np.float64)
                for rank, cls in enumerate(freq_order):
                    take = int(alloc[rank])
                    du_idx.extend(rem_by_cls[cls][:take].tolist())
                    if cls < k:
                        true_du_known[cls] = float(take)
                xu, yu = x_tr[du_idx], y_tr[du_idx]
                real_ir = float(alloc.max()) / max(1.0, float(alloc.min()))
                counts = np.bincount(np.concatenate([yl, yu]), minlength=c)

                mic5 = ev.run_greedy_kmeans_gpu(xu, min(len(xu), g.MICRO * c), seed=0)
                gctx = v3.build_shared_graph(xl, yl, xu, k, c, mic5, dev)
                p1 = v3._merge_generic(gctx, room_arr=None, mode="mng")
                n_lab = gctx["n_lab"]
                valid = [a for a in range(k) if n_lab[a] >= 3]
                r_vals = np.array([max(float((p1["pred"] == a).sum()), 0.5) / float(n_lab[a]) for a in valid], dtype=np.float64)
                r_hat = max(0.1, float(np.median(r_vals)))
                log_r = np.log(r_vals)
                s_disp = 1.4826 * float(np.median(np.abs(log_r - np.median(log_r))))

                def add_row(method: str, pred, mult_v="", gt_ov_pct=""):
                    m = v3.eval_all_metrics(yu, pred, k, c, counts)
                    rows.append({
                        "pool": pname, "target_ir": ir, "real_ir": round(real_ir, 2),
                        "N_du": len(yu), "seed": rseed, "method": method,
                        "r_hat": round(r_hat, 3), "s_disp": round(s_disp, 3),
                        "mult": mult_v, "gt_anchor_exceed_ra_pct": gt_ov_pct,
                        **{col: round(m[col], 4) for col in v3.METRIC_COLS},
                    })

                add_row("MNG-", p1["pred"])
                room_s2 = None
                for sc in (0.0, 1.0, 2.0, 3.0):
                    rm = s11mod.compute_room_param(p1["pred"], n_lab, k, floor=1.5, s_coef=sc, offset=5.0)
                    mult_v = round(max(1.5, float(np.exp(sc * s_disp))), 3)
                    gt_ov_pct = round(100.0 * float((true_du_known > rm).mean()), 2)
                    p2 = v3._merge_generic(gctx, room_arr=rm, mode="mng")
                    add_row(f"s_coef={int(sc)}", p2["pred"], mult_v=mult_v, gt_ov_pct=gt_ov_pct)
                    if sc == 2.0:
                        room_s2 = rm

                r_ganc_nr = v3._merge_generic(gctx, room_arr=None, mode="ganc")
                r_ganc_r = v3._merge_generic(gctx, room_arr=room_s2, mode="ganc")
                p_al_r, _ = pb.anchored_avg_linkage(xl, yl, xu, k, c, mic5, room_s2, gctx["m_min"])
                add_row("GANC", r_ganc_nr["pred"])
                add_row("GANC+R", r_ganc_r["pred"])
                add_row("AvgLink+R", p_al_r)
            print(f"  S13 {pname:22s} IR={ir:3d} ({time.time()-t0:5.1f}s)", flush=True)

    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"[DONE SUITE 13] {OUT_CSV} ({len(rows)} rows, {time.time()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["extract", "sweep", "both"], default="both")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    if args.phase in ("extract", "both"):
        extract_pools(batch_size=args.batch)
    if args.phase in ("sweep", "both"):
        run_sweep()


if __name__ == "__main__":
    main()
