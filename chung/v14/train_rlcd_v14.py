"""Official RLCD (Liu et al., ICML 2025; APORduo/RLCD) trainer adapted to worktree_v8 LT splits
and preemption-safe checkpointing + final_features.npz export for MNG evaluation.

Algorithmic fidelity:
- Exact TokViT, CosineLinear, DINOHead (mlp=Identity), DistillLoss, SupConLoss, CDR loss, and RLF
  reciprocal learning objective from https://github.com/APORduo/RLCD/blob/main/train.py.
- Exact worktree_v8 dataset loaders and LT splits (Herbarium 19 official split; ImageNet-100-LT IR 213;
  CIFAR-100-LT IR 100; Cars/Aircraft/CUB IR 10).
- Saves last.pt every --ckpt_every epochs (atomic replace) and auto-resumes after preemption.
- Exports final_features.npz (x_lab, y_lab, x_du, y_du, logits_du, [x_test, y_test, logits_test],
  num_known, num_classes) and summary.json (including RLCD HEAD All/Old/New/micro-All).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers.patch_embed import Format
from timm.models.vision_transformer import PatchEmbed, VisionTransformer, trunc_normal_
from torch.optim import SGD, lr_scheduler
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
WT = HERE / "worktree_v8"
if not WT.is_dir():
    # Inside Modal container, worktree_v8 is mounted at /root/simgcd
    WT = Path("/root/simgcd")
if str(WT) not in sys.path:
    sys.path.insert(0, str(WT))

from config import cifar_100_root
from data.augmentations import get_transform
from data.cifar import CustomCIFAR100
from data.data_utils import MergedDataset
from data.get_datasets import get_class_splits, get_datasets
from sowf_a6000 import metrics as gcd_metrics

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =============================================================================
# Exact Official RLCD Architecture & Losses (APORduo/RLCD, ICML 2025)
# =============================================================================
class TokViT(VisionTransformer):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        num_classes=1000,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        embed_layer=PatchEmbed,
        norm_layer=None,
        act_layer=None,
        init_values=None,
    ):
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            num_classes=num_classes,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            embed_layer=embed_layer,
            norm_layer=norm_layer,
            act_layer=act_layer,
            init_values=init_values,
        )
        self.Prompt_Token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        trunc_normal_(self.Prompt_Token, std=0.01)

    def forward_features(self, x: torch.Tensor):
        x = self.patch_embed(x)
        x = self._pos_embed(x)
        for i in range(len(self.blocks) - 1):
            x = self.blocks[i](x)
        token_x = torch.cat((x, self.Prompt_Token.expand(x.shape[0], -1, -1)), dim=1)
        token_x = self.blocks[-1](token_x)
        return token_x, token_x

    def forward(self, x: torch.Tensor):
        cls_x, token_x = self.forward_features(x)
        return cls_x[:, 0], token_x[:, -1]


class CosineLinear(nn.Module):
    def __init__(self, feat_dim: int, out_dim: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(out_dim, feat_dim))
        self.sigma = 1.0
        nn.init.kaiming_uniform_(self.weight, nonlinearity="linear")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x, dim=-1)
        w = F.normalize(self.weight, dim=-1)
        return self.sigma * F.linear(x, w)


class RLCDDINOHead(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, norm_last_layer: bool = True, nlayers: int = 3):
        super().__init__()
        self.mlp = nn.Identity()
        self.last_layer = nn.utils.weight_norm(nn.Linear(in_dim, out_dim, bias=False))
        self.last_layer.weight_g.data.fill_(1.0)
        if norm_last_layer:
            self.last_layer.weight_g.requires_grad = False
        nn.init.trunc_normal_(self.last_layer.weight_v, std=0.02)

    def forward(self, x: torch.Tensor):
        x_proj = self.mlp(x)
        x_norm = F.normalize(x, dim=-1, p=2)
        logits = self.last_layer(x_norm)
        return x_proj, logits


class RLCDModel(nn.Module):
    def __init__(self, backbone: TokViT, head: RLCDDINOHead, base_num: int):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.aux_fc = CosineLinear(768, base_num)
        self.aux_fc.sigma = 1.0

    def forward(self, x: torch.Tensor):
        ori_feat, tok_feat = self.backbone(x)
        logit_tok = self.aux_fc(tok_feat)
        proj_ori, logit_ori = self.head(ori_feat)
        return logit_tok, proj_ori, logit_ori


class DistillLoss(nn.Module):
    def __init__(self, warmup_teacher_temp_epochs: int, nepochs: int, ncrops: int = 2,
                 warmup_teacher_temp: float = 0.07, teacher_temp: float = 0.04, student_temp: float = 0.1):
        super().__init__()
        self.student_temp = student_temp
        self.ncrops = ncrops
        w = min(warmup_teacher_temp_epochs, nepochs)
        self.teacher_temp_schedule = np.concatenate((
            np.linspace(warmup_teacher_temp, teacher_temp, w),
            np.ones(max(0, nepochs - w)) * teacher_temp,
        ))

    def forward(self, student_output: torch.Tensor, teacher_output: torch.Tensor, epoch: int) -> torch.Tensor:
        student_out = (student_output / self.student_temp).chunk(self.ncrops)
        temp = float(self.teacher_temp_schedule[min(epoch, len(self.teacher_temp_schedule) - 1)])
        teacher_out = F.softmax(teacher_output / temp, dim=-1).detach().chunk(2)
        total_loss = 0.0
        n_loss_terms = 0
        for iq, q in enumerate(teacher_out):
            for v in range(len(student_out)):
                if v == iq:
                    continue
                loss = torch.sum(-q * F.log_softmax(student_out[v], dim=-1), dim=-1)
                nz = loss.nonzero(as_tuple=False)
                total_loss = total_loss + (loss[nz].mean() if nz.numel() > 0 else loss.mean())
                n_loss_terms += 1
        return total_loss / max(n_loss_terms, 1)


class SupConLoss(nn.Module):
    def __init__(self, temperature: float = 0.1, contrast_mode: str = "all", base_temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        device = features.device
        batch_size = features.shape[0]
        if batch_size < 2:
            return torch.tensor(0.0, device=device)
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == "one":
            anchor_feature = features[:, 0]
            anchor_count = 1
        else:
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        anchor_dot_contrast = torch.div(torch.matmul(anchor_feature, contrast_feature.T), self.temperature)
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(torch.ones_like(mask), 1, torch.arange(batch_size * anchor_count, device=device).view(-1, 1), 0)
        mask = mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-12)
        mask_pos_pairs = mask.sum(1)
        valid = mask_pos_pairs > 0
        if not valid.any():
            return torch.tensor(0.0, device=device)
        mean_log_prob_pos = (mask[valid] * log_prob[valid]).sum(1) / mask_pos_pairs[valid]
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos
        return loss.mean()


def cdr(prob1: torch.Tensor, prob2: torch.Tensor, y1: torch.Tensor, y2: torch.Tensor) -> torch.Tensor:
    if prob1.size(0) < 2:
        return torch.tensor(0.0, device=prob1.device)
    p1 = prob1.float()
    p2 = prob2.float()
    p_label_all = torch.cat([y1, y2], dim=0)
    unique_labels = torch.unique(p_label_all)
    a1 = torch.sum(p1, dim=0).clamp_min(1e-6)
    H1_norm = (torch.mm(p1.T, p1).T / a1).T
    a2 = torch.sum(p2, dim=0).clamp_min(1e-6)
    H2_norm = (torch.mm(p2.T, p2).T / a2).T
    H_mat = torch.mm(H1_norm, H2_norm.T)
    return 1.0 - torch.diagonal(H_mat)[unique_labels].mean()


class ContrastiveLearningViewGenerator:
    def __init__(self, base_transform, n_views: int = 2):
        self.base_transform = base_transform
        self.n_views = n_views

    def __call__(self, x):
        return [self.base_transform(x) for _ in range(self.n_views)]


def get_params_groups(model: nn.Module):
    regularized, not_regularized = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.endswith(".bias") or len(param.shape) == 1:
            not_regularized.append(param)
        else:
            regularized.append(param)
    return [{"params": regularized}, {"params": not_regularized, "weight_decay": 0.0}]


# =============================================================================
# Exact worktree_v8 Datasets (100% aligned with BaCon / SimGCD / SelEx)
# =============================================================================
class _DictRemap:
    def __init__(self, mapping: Dict[int, int]):
        self.mapping = dict(mapping)

    def __call__(self, x: int) -> int:
        return self.mapping[int(x)]


def _normalize_cifar_root(root: str, target_subfolder: str = "cifar-100-python") -> str:
    clean = str(root).rstrip("/\\")
    if clean.endswith(target_subfolder):
        return os.path.dirname(clean)
    if os.path.isdir(os.path.join(clean, target_subfolder)):
        return clean
    if os.path.isfile(os.path.join(clean, "train")) and os.path.isfile(os.path.join(clean, "test")):
        proxy_dir = os.path.join(tempfile.gettempdir(), f"rlcd_cifar_proxy_{os.getpid()}")
        sub_dir = os.path.join(proxy_dir, target_subfolder)
        os.makedirs(proxy_dir, exist_ok=True)
        if not os.path.exists(sub_dir):
            try:
                os.symlink(clean, sub_dir, target_is_directory=True)
            except Exception:
                shutil.copytree(clean, sub_dir)
        return proxy_dir
    return clean


def build_datasets_v8(dataset_name: str, imb_ratio: int, seed: int):
    base_train_tf, test_tf = get_transform("imagenet", image_size=224, args=Namespace(image_size=224, interpolation=3, crop_pct=0.875))
    train_tf = ContrastiveLearningViewGenerator(base_train_tf, n_views=2)

    if dataset_name == "cifar100":
        c_root = _normalize_cifar_root(os.environ.get("SIMGCD_CIFAR100_ROOT", cifar_100_root))
        tr_train_view = CustomCIFAR100(root=c_root, train=True, transform=train_tf, download=True)
        tr_test_view = CustomCIFAR100(root=c_root, train=True, transform=test_tf, download=False)
        te_full = CustomCIFAR100(root=c_root, train=False, transform=test_tf, download=False)
        sp_dir = WT / "data_uq_idxs_bacon" / f"cifar100_k80_imb{imb_ratio}"

        def _load_idx(fn: str) -> List[int]:
            obj = torch.load(sp_dir / fn, map_location="cpu", weights_only=False)
            return [int(x) for x in (obj.tolist() if torch.is_tensor(obj) else list(obj))]

        lk = _load_idx("l_k_uq_idxs.pt")
        du = _load_idx("unl_k_uq_idxs.pt") + _load_idx("unl_unk_uq_idxs.pt")
        all_targets = np.asarray(tr_train_view.targets, dtype=np.int64)
        known_cls = sorted(int(c) for c in np.unique(all_targets[lk]))
        novel_cls = sorted(int(c) for c in range(100) if c not in set(known_cls))
        K, C = len(known_cls), len(known_cls) + len(novel_cls)
        remap = _DictRemap({cls: i for i, cls in enumerate(known_cls + novel_cls)})
        for ds in (tr_train_view, tr_test_view, te_full):
            ds.target_transform = remap
        train_dataset = MergedDataset(labelled_dataset=Subset(tr_train_view, lk), unlabelled_dataset=Subset(tr_train_view, du))
        return train_dataset, te_full, Subset(tr_test_view, du), Subset(tr_test_view, lk), K, C

    s_args = Namespace(
        dataset_name=dataset_name,
        prop_train_labels=0.5,
        seed=seed,
        imb_ratio=imb_ratio if dataset_name in ("scars", "cub", "aircraft") else None,
        use_ssb_splits=True,
    )
    s_args = get_class_splits(s_args)
    K = len(s_args.train_classes)
    C = K + len(s_args.unlabeled_classes)
    train_ds, test_ds, unl_test_ds, datasets = get_datasets(dataset_name, train_tf, test_tf, s_args)
    remap = _DictRemap({int(cls): i for i, cls in enumerate(list(s_args.train_classes) + list(s_args.unlabeled_classes))})
    for ds in (train_ds.labelled_dataset, train_ds.unlabelled_dataset, test_ds, unl_test_ds, datasets["train_labelled"]):
        if ds is not None:
            ds.target_transform = remap
    lab_test_ds = deepcopy(datasets["train_labelled"])
    lab_test_ds.transform = test_tf
    return train_ds, test_ds, unl_test_ds, lab_test_ds, K, C


@torch.no_grad()
def extract_split(model: RLCDModel, loader: DataLoader, fp16: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    feats, logits_all, tgts = [], [], []
    for batch in loader:
        imgs = batch[0].to(DEVICE, non_blocking=True)
        labels = batch[1]
        with torch.cuda.amp.autocast(enabled=fp16):
            ori_feat, _ = model.backbone(imgs)
            _, logit_ori = model.head(ori_feat)
        feats.append(F.normalize(ori_feat.float(), dim=-1).cpu().numpy())
        logits_all.append(logit_ori.float().cpu().numpy())
        tgts.append(np.asarray(labels.cpu() if torch.is_tensor(labels) else labels, dtype=np.int64).reshape(-1))
    return (
        np.concatenate(feats, axis=0).astype(np.float32),
        np.concatenate(tgts, axis=0).astype(np.int64),
        np.concatenate(logits_all, axis=0).astype(np.float32),
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["herbarium_19", "imagenet_100", "cifar100", "scars", "aircraft", "cub"])
    ap.add_argument("--imb_ratio", type=int, default=100)
    ap.add_argument("--model_type", default="dinov2", choices=["dinov2", "dino"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--momentum", type=float, default=0.9)
    ap.add_argument("--weight_decay", type=float, default=5e-5)
    ap.add_argument("--grad_from_block", type=int, default=11)
    ap.add_argument("--sup_weight", type=float, default=0.35)
    ap.add_argument("--memax_weight", type=float, default=2.0)
    ap.add_argument("--cross_weight", type=float, default=0.5)
    ap.add_argument("--dw", type=float, default=1.0)
    ap.add_argument("--fc_weight", type=float, default=0.5)
    ap.add_argument("--fc_temp", type=float, default=0.1)
    ap.add_argument("--shrink_temp", type=float, default=0.1)
    ap.add_argument("--suptemp", type=float, default=0.1)
    ap.add_argument("--warmup_teacher_temp", type=float, default=0.07)
    ap.add_argument("--teacher_temp", type=float, default=0.04)
    ap.add_argument("--warmup_teacher_temp_epochs", type=int, default=30)
    ap.add_argument("--difflr", action="store_true")
    ap.add_argument("--fp16", action="store_true", default=True)
    ap.add_argument("--ckpt_every", type=int, default=5)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "summary.json").is_file():
        print(f"[SKIP] {out_dir} already has summary.json", flush=True)
        return

    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = True

    print(f"[INIT] RLCD dataset={args.dataset} imb={args.imb_ratio} model={args.model_type} ep={args.epochs} seed={args.seed} dw={args.dw} cross_w={args.cross_weight} fc_temp={args.fc_temp} difflr={args.difflr}", flush=True)
    train_ds, test_ds, du_test_ds, lab_test_ds, K, C = build_datasets_v8(args.dataset, args.imb_ratio, args.seed)
    print(f"[DATA] L={len(train_ds.labelled_dataset)} U={len(train_ds.unlabelled_dataset)} Test={len(test_ds)} K={K} C={C}", flush=True)

    # Exact official RLCD backbone creation
    if args.model_type == "dino":
        dino = timm.create_model("vit_base_patch16_224.dino", pretrained=True, num_classes=0)
        backbone = TokViT(img_size=224, patch_size=16)
    else:
        dino = timm.create_model("vit_base_patch14_dinov2", pretrained=True)
        backbone = TokViT(img_size=518, patch_size=14, num_classes=0, init_values=1e-5)
        backbone.dynamic_img_size = True
        backbone.patch_embed.strict_img_size = False
        backbone.patch_embed.flatten = False
        backbone.patch_embed.output_fmt = Format.NHWC
    msg = backbone.load_state_dict(dino.state_dict(), strict=False)
    print(f"[BACKBONE] loaded {args.model_type} | missing={msg.missing_keys} unexpected={msg.unexpected_keys[:4]}", flush=True)
    del dino

    for p in backbone.parameters():
        p.requires_grad = False
    for name, p in backbone.named_parameters():
        if "block" in name:
            block_num = int(name.split(".")[1])
            if block_num >= args.grad_from_block:
                p.requires_grad = True
    backbone.Prompt_Token.requires_grad_(True)

    projector = RLCDDINOHead(in_dim=768, out_dim=C, nlayers=3)
    model = RLCDModel(backbone, projector, base_num=K).to(DEVICE)

    if args.difflr:
        params_groups = [
            {"params": [p for p in model.backbone.blocks.parameters() if p.requires_grad], "lr": args.lr * 0.1},
            {"params": model.head.parameters(), "lr": args.lr},
            {"params": model.aux_fc.parameters(), "lr": args.lr},
            {"params": [model.backbone.Prompt_Token], "lr": args.lr},
        ]
    else:
        params_groups = get_params_groups(model)

    optimizer = SGD(params_groups, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 1e-3)
    scaler = torch.cuda.amp.GradScaler(enabled=args.fp16)
    cluster_criterion = DistillLoss(args.warmup_teacher_temp_epochs, args.epochs, 2, args.warmup_teacher_temp, args.teacher_temp)
    tok_supcon = SupConLoss(temperature=args.suptemp, base_temperature=args.suptemp, contrast_mode="one")
    ori_supcon = SupConLoss(temperature=args.suptemp, base_temperature=args.suptemp, contrast_mode="all")

    label_len = len(train_ds.labelled_dataset)
    unlabelled_len = len(train_ds.unlabelled_dataset)
    sample_weights = torch.DoubleTensor([1.0 if i < label_len else label_len / unlabelled_len for i in range(len(train_ds))])
    sampler = torch.utils.data.WeightedRandomSampler(sample_weights, num_samples=len(train_ds))
    train_loader = DataLoader(train_ds, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=False, sampler=sampler, drop_last=True, pin_memory=True)

    start_epoch = 0
    ckpt_p = out_dir / "last.pt"
    if ckpt_p.is_file():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch = int(ck["epoch"])
        print(f"[RESUME] Resumed from {ckpt_p} at epoch {start_epoch}", flush=True)

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs):
        ep_t0 = time.time()
        model.train()
        loss_sum, ce_sum, n_bat = 0.0, 0.0, 0
        for batch in train_loader:
            images, class_labels, _, mask_lab = batch
            mask_lab = mask_lab[:, 0].to(DEVICE, non_blocking=True).bool()
            class_labels = class_labels.to(DEVICE, non_blocking=True)
            images = torch.cat(images, dim=0).to(DEVICE, non_blocking=True)
            mask_lab_all = torch.cat([mask_lab, mask_lab], dim=0)

            with torch.cuda.amp.autocast(enabled=args.fp16):
                ori_feat, tok_feat = model.backbone(images)
                tok_feat_norm = F.normalize(tok_feat.float(), dim=-1)
                fc_out = model.aux_fc(tok_feat_norm)
                _, student_out = model.head(ori_feat)

            # Compute all losses in fp32 for numerical stability under heavy long-tail IR (exact same math)
            ori_feat = ori_feat.float()
            fc_out = fc_out.float()
            student_out = student_out.float()
            with torch.cuda.amp.autocast(enabled=False):
                teacher_out = student_out.detach()
                all_pred_base_mask = (student_out.argmax(1) < K) | mask_lab_all
                pred_base_mask_0, pred_base_mask_1 = all_pred_base_mask.chunk(2)
                pred_base_mask_single = pred_base_mask_0 & pred_base_mask_1

                tok_logits_0, tok_logits_1 = fc_out.chunk(2)
                tok_prob = F.softmax(fc_out.div(0.1), dim=1)
                tok_prob_0, tok_prob_1 = tok_prob.chunk(2)
                stu_prob = F.softmax(student_out / 0.1, dim=1)
                stu_prob_ft = F.softmax(student_out / args.fc_temp, dim=1)
                stu_prob_0, stu_prob_1 = stu_prob_ft.chunk(2)

                tok_feat_norm_0, tok_feat_norm_1 = tok_feat_norm.chunk(2)
                if pred_base_mask_single.sum() >= 2:
                    semi_loss = 0.5 * (
                        F.kl_div(F.log_softmax(tok_logits_0.div(0.1), dim=1)[pred_base_mask_single],
                                 F.softmax(tok_logits_1.div(0.1), dim=1)[pred_base_mask_single], reduction="batchmean")
                        + F.kl_div(F.log_softmax(tok_logits_1.div(0.1), dim=1)[pred_base_mask_single],
                                   F.softmax(tok_logits_0.div(0.1), dim=1)[pred_base_mask_single], reduction="batchmean")
                    )
                else:
                    semi_loss = torch.tensor(0.0, device=DEVICE)

                if mask_lab.sum() >= 2:
                    lab_tok_feat = torch.cat([tok_feat_norm_0[mask_lab].unsqueeze(1), tok_feat_norm_1[mask_lab].unsqueeze(1)], dim=1)
                    tok_supcon_loss = tok_supcon(lab_tok_feat, class_labels[mask_lab])
                    sup_logits = torch.cat([f[mask_lab] for f in (student_out / 0.1).chunk(2)], dim=0)
                    fc_logits = torch.cat([f[mask_lab] for f in (fc_out / args.fc_temp).chunk(2)], dim=0)
                    sup_labels = torch.cat([class_labels[mask_lab], class_labels[mask_lab]], dim=0)
                    cls_loss = F.cross_entropy(sup_logits, sup_labels)
                    fc_loss = F.cross_entropy(fc_logits, sup_labels)
                else:
                    tok_supcon_loss = torch.tensor(0.0, device=DEVICE)
                    cls_loss = torch.tensor(0.0, device=DEVICE)
                    fc_loss = torch.tensor(0.0, device=DEVICE)

                stu_base_prob = F.softmax(student_out[:, :K] / 0.1, dim=1)
                tok_prob_shrink = F.softmax(fc_out / args.shrink_temp, dim=1)

                cluster_loss = cluster_criterion(student_out, teacher_out, epoch)
                avg_probs = stu_prob.mean(dim=0)
                me_max_loss = torch.sum(avg_probs * torch.log(avg_probs + 1e-6)) + math.log(float(len(avg_probs)))
                cluster_loss = cluster_loss + args.memax_weight * me_max_loss

                ori_feat_norm = F.normalize(ori_feat, dim=-1)
                y1, y2 = stu_prob_0.argmax(1).clone(), stu_prob_1.argmax(1).clone()
                y_tok_1, y_tok_2 = tok_prob_0.argmax(1).clone(), tok_prob_1.argmax(1).clone()
                y1[mask_lab] = class_labels[mask_lab]
                y2[mask_lab] = class_labels[mask_lab]
                y_tok_1[mask_lab] = class_labels[mask_lab]
                y_tok_2[mask_lab] = class_labels[mask_lab]

                cdr_loss = cdr(stu_prob_0, stu_prob_1, y1, y2)
                if pred_base_mask_single.sum() >= 2:
                    cdr_aux_loss = cdr(tok_prob_0[pred_base_mask_single], tok_prob_1[pred_base_mask_single],
                                       y_tok_1[pred_base_mask_single], y_tok_2[pred_base_mask_single])
                else:
                    cdr_aux_loss = torch.tensor(0.0, device=DEVICE)

                if mask_lab.sum() >= 2:
                    lab_feat = torch.cat([f[mask_lab].unsqueeze(1) for f in ori_feat_norm.chunk(2)], dim=1)
                    sup_con_loss = ori_supcon(lab_feat, labels=class_labels[mask_lab])
                else:
                    sup_con_loss = torch.tensor(0.0, device=DEVICE)

                cluster_loss = cluster_loss + args.dw * cdr_loss
                semi_loss = semi_loss + args.dw * cdr_aux_loss

                tok_prob_max_value = tok_prob_shrink.max(dim=1).values.detach()
                cross_vec = torch.sum(-tok_prob_shrink.detach() * torch.log(stu_base_prob + 1e-6), dim=1) * tok_prob_max_value
                cross_loss = cross_vec[all_pred_base_mask].mean() if all_pred_base_mask.any() else torch.tensor(0.0, device=DEVICE)

                loss = (
                    args.cross_weight * cross_loss
                    + (1.0 - args.fc_weight) * semi_loss
                    + args.fc_weight * (fc_loss + tok_supcon_loss)
                    + (1.0 - args.sup_weight) * cluster_loss
                    + args.sup_weight * (cls_loss + sup_con_loss)
                )

            if not torch.isfinite(loss):
                raise RuntimeError(f"NaN/Inf loss at epoch {epoch}")

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.item())
            ce_sum += float(cls_loss.item())
            n_bat += 1

        scheduler.step()
        ep_s = time.time() - ep_t0
        print(f"[EP {epoch+1:03d}/{args.epochs:03d}] loss={loss_sum/max(n_bat,1):.4f} ce={ce_sum/max(n_bat,1):.4f} lr={optimizer.param_groups[0]['lr']:.5f} ({ep_s:.1f}s)", flush=True)

        if ((epoch + 1) % args.ckpt_every == 0) or (epoch + 1 == args.epochs):
            tmp = out_dir / "last.pt.tmp"
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch + 1,
            }, tmp)
            os.replace(tmp, ckpt_p)
            print(f"[CKPT] epoch {epoch + 1}", flush=True)

    # Extract final features and RLCD head logits
    print("[EXTRACT] Extracting D_L, D_U, Test features and RLCD logits...", flush=True)
    xl, yl, _ = extract_split(model, DataLoader(lab_test_ds, batch_size=256, shuffle=False, num_workers=args.num_workers, pin_memory=True), args.fp16)
    xu, yu, lgu = extract_split(model, DataLoader(du_test_ds, batch_size=256, shuffle=False, num_workers=args.num_workers, pin_memory=True), args.fp16)
    save_kw = dict(x_lab=xl, y_lab=yl, x_du=xu, y_du=yu, logits_du=lgu, num_known=np.int32(K), num_classes=np.int32(C))

    counts = np.bincount(np.concatenate([yl, yu]), minlength=C)
    du_head = gcd_metrics.evaluate_predictions(yu, lgu.argmax(1), C, K, counts)
    summary = {
        "dataset": args.dataset,
        "imb_ratio": args.imb_ratio,
        "model_type": args.model_type,
        "seed": args.seed,
        "epochs": args.epochs,
        "K": K,
        "C": C,
        "minutes": round((time.time() - t_start) / 60.0, 2),
        "head_du_all": float(du_head["macro_all"]),
        "head_du_old": float(du_head["macro_old"]),
        "head_du_new": float(du_head["macro_new"]),
        "head_du_micro_all": float(du_head["micro_all"]),
    }
    print(f"[HEAD D_U] All={summary['head_du_all']:.2f} Old={summary['head_du_old']:.2f} New={summary['head_du_new']:.2f} microAll={summary['head_du_micro_all']:.2f}", flush=True)

    if args.dataset != "herbarium_19":
        xt, yt, lgt = extract_split(model, DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=args.num_workers, pin_memory=True), args.fp16)
        save_kw.update(x_test=xt, y_test=yt, logits_test=lgt)
        te_head = gcd_metrics.evaluate_predictions(yt, lgt.argmax(1), C, K, counts)
        summary.update(head_test_all=float(te_head["macro_all"]), head_test_old=float(te_head["macro_old"]), head_test_new=float(te_head["macro_new"]))
        print(f"[HEAD Test] All={summary['head_test_all']:.2f} Old={summary['head_test_old']:.2f} New={summary['head_test_new']:.2f}", flush=True)

    np.savez_compressed(out_dir / "final_features.npz", **save_kw)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_dir / 'final_features.npz'} and summary.json", flush=True)


if __name__ == "__main__":
    main()
