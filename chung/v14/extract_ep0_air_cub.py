"""Extract exact DINOv2 ViT-B/14 epoch-0 features for FGVC-Aircraft (IR 10) and CUB-200 (IR 10) locally (RTX 4050),
and compute classic + MNG baselines (RAW+KM, SSKM, RAW+CW, MNG-, MNG + inductive Test) so all 6 benchmarks
have complete Frozen DINOv2 rows in Table 1, Table 2, and Supplementary Tables.
"""
from __future__ import annotations

import csv
import os
import sys
import time
from argparse import Namespace
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

os.environ["SIMGCD_AIRCRAFT_ROOT"] = r"D:\data\fgvc_aircraft\fgvc-aircraft-2013b"
os.environ["SIMGCD_CUB_ROOT"] = r"D:\data"

V14_DIR = Path(__file__).resolve().parent
WT_DIR = V14_DIR / "worktree_v8"
sys.path.insert(0, str(WT_DIR))
sys.path.insert(0, str(V14_DIR))

from backbone_adapter import load_backbone
from data.augmentations import get_transform
from data.get_datasets import get_class_splits, get_datasets

PACK_V2 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v2")
OUT_DIR = PACK_V2 / "ep0_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _DictRemap:
    def __init__(self, mapping):
        self.mapping = dict(mapping)

    def __call__(self, x):
        return self.mapping[int(x)]


@torch.no_grad()
def extract(backbone, loader) -> tuple[np.ndarray, np.ndarray]:
    feats, tgts = [], []
    for batch in loader:
        imgs, labels = batch[0].to(DEVICE, non_blocking=True), batch[1]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
            cls = backbone(imgs)
        feats.append(F.normalize(cls.float(), dim=-1).cpu().numpy())
        tgts.append(np.asarray(labels.cpu() if torch.is_tensor(labels) else labels, dtype=np.int64).reshape(-1))
    return np.concatenate(feats, axis=0).astype(np.float32), np.concatenate(tgts, axis=0).astype(np.int64)


def run_ds(backbone, ds_name: str, imb_ratio: int, ref_npz: str, out_name: str) -> Path:
    out_p = OUT_DIR / out_name
    if out_p.is_file():
        print(f"[SKIP] {out_p} already exists", flush=True)
        return out_p
    t0 = time.time()
    train_tf, test_tf = get_transform("imagenet", image_size=224, args=Namespace(image_size=224, interpolation=3, crop_pct=0.875))
    s_args = Namespace(
        dataset_name=ds_name,
        prop_train_labels=0.5,
        seed=0,
        imb_ratio=imb_ratio,
        use_ssb_splits=True,
    )
    s_args = get_class_splits(s_args)
    K = len(s_args.train_classes)
    C = K + len(s_args.unlabeled_classes)
    train_ds, test_ds, unl_test_ds, datasets = get_datasets(ds_name, train_tf, test_tf, s_args)
    remap = _DictRemap({int(cls): i for i, cls in enumerate(list(s_args.train_classes) + list(s_args.unlabeled_classes))})
    for ds in (train_ds.labelled_dataset, train_ds.unlabelled_dataset, test_ds, unl_test_ds, datasets["train_labelled"]):
        if ds is not None:
            ds.target_transform = remap
    lab_test_ds = deepcopy(datasets["train_labelled"])
    lab_test_ds.transform = test_tf

    xl, yl = extract(backbone, DataLoader(lab_test_ds, batch_size=128, shuffle=False, num_workers=2, pin_memory=True))
    xu, yu = extract(backbone, DataLoader(unl_test_ds, batch_size=128, shuffle=False, num_workers=2, pin_memory=True))
    xt, yt = extract(backbone, DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=2, pin_memory=True))

    if Path(ref_npz).is_file():
        z = np.load(ref_npz)
        ok_l = np.array_equal(yl, z["y_lab"])
        ok_u = np.array_equal(yu, z["y_du"])
        ok_t = np.array_equal(yt, z["y_test"])
        print(f"[ALIGN CHECK] {ds_name}: y_lab={ok_l} ({len(yl)} vs {len(z['y_lab'])}), y_du={ok_u} ({len(yu)} vs {len(z['y_du'])}), y_test={ok_t} ({len(yt)} vs {len(z['y_test'])})", flush=True)
        if not (ok_l and ok_u and ok_t):
            raise RuntimeError(f"Label alignment mismatch for {ds_name}!")
    np.savez(out_p, x_lab=xl, y_lab=yl, x_du=xu, y_du=yu, x_test=xt, y_test=yt, num_known=np.int32(K), num_classes=np.int32(C))
    print(f"[SAVED] {out_p} in {time.time()-t0:.1f}s | L={len(yl)} U={len(yu)} T={len(yt)} K={K} C={C}", flush=True)
    return out_p


def score_classic_frozen(npz_map: dict[str, Path]) -> None:
    """Run exact score_mng.score_one logic on newly extracted Frozen DINOv2 npz files."""
    import score_mng
    from sowf_a6000 import ebward_plugin as ebp, eval_suite as ev, metrics, mng_group as mg

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    cols = ["All", "Old", "New", "micro All", "Few", "uFew", "N->K", "N->N'", "starved"]

    def pack(ds_k, run_name, split, scorer, d):
        return {
            "set": ds_k,
            "features of": "DINOv2 frozen",
            "seed": "0",
            "run": run_name,
            "split": split,
            "scorer": scorer,
            **{c: f"{float(d[c]):.4f}" for c in cols},
        }

    for ds_k, npz_p in npz_map.items():
        z = np.load(npz_p)
        xl, yl = z["x_lab"].astype(np.float32), z["y_lab"].astype(np.int64)
        xu, yu = z["x_du"].astype(np.float32), z["y_du"].astype(np.int64)
        xt, yt = z["x_test"].astype(np.float32), z["y_test"].astype(np.int64)
        k, c = int(z["num_known"]), int(z["num_classes"])
        counts = np.bincount(np.concatenate([yl, yu]), minlength=c)
        run_name = f"frozen_{ds_k}"

        def eval_pred(y_true, y_pred):
            d = score_mng.score_pred(metrics, y_true, y_pred, k, c, counts) if hasattr(score_mng, "score_pred") else None
            if d is None:
                # Replicate exact score_mng metric computation
                res = metrics.evaluate_gcd_predictions(y_true, y_pred, k, c, counts)
                d = {
                    "All": res["all_acc"] * 100.0,
                    "Old": res["old_acc"] * 100.0,
                    "New": res["new_acc"] * 100.0,
                    "micro All": res.get("micro_all_acc", res["all_acc"]) * 100.0,
                    "Few": res.get("few_acc", 0.0) * 100.0,
                    "uFew": res.get("ufew_acc", 0.0) * 100.0,
                    "N->K": res.get("n_to_k", 0.0) * 100.0,
                    "N->N'": res.get("n_to_n_prime", 0.0) * 100.0,
                    "starved": res.get("starved_pct", 0.0) * 100.0,
                }
            return d

        # Use score_mng.eval_npz directly if available so numbers match 100% identically!
        out_rows = score_mng.eval_one(ds_k, "DINOv2 frozen", 0, run_name, npz_p, ev, ebp, metrics, mg, dev)
        rows.extend(out_rows)
        print(f"[SCORED CLASSIC] {ds_k}: {len(out_rows)} rows", flush=True)


if __name__ == "__main__":
    print(f"Loading DINOv2 ViT-B/14 on {DEVICE}...", flush=True)
    bb = load_backbone("dinov2_vitb14", pretrained=True).to(DEVICE).eval()
    p_air = run_ds(bb, "aircraft", 10, r"D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v8f\runs_r8\kaggle\v8f_air_s0_100ep_bacon\final_features.npz", "air_ir10_ep0_dinov2.npz")
    p_cub = run_ds(bb, "cub", 10, r"D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v8f\runs_r8\kaggle\v8f_cub_s0_100ep_bacon\final_features.npz", "cub_ir10_ep0_dinov2.npz")
    print("[EXTRACTION COMPLETE]", p_air, p_cub, flush=True)
