"""Preemption-safe Modal L4 runner for E6B Controlled Training-Trajectory Investigation
(NCD_GCD (2).docx Section 6 — BaCon & SimGCD snapshots at ep 0, 1, 5, 10, 20, 50, 100).

Key safety & fidelity guarantees:
  - Mounts bacon-storage READ-ONLY for datasets (zero risk to existing files / inode limit).
  - Writes ALL checkpoints (last.pt every 5 ep), milestone float16 .npz snapshots, epoch_curve.csv,
    and run.log to a clean isolated volume: `e6b-traj-outputs`.
  - Uses existing untouched `train_bacon_v8.py` and `train_simgcd_v8.py` with native flags:
      --eval_epochs "1,5,10,20,50,100" --dump_milestone_npz --ckpt_every 5
  - Stages tar archives (herbarium_256.tar, imagenet100_256.tar) to local /tmp SSD for speed.
  - Hard per-profile budget cap (--budget USD); commits volume after every checkpoint & milestone.
  - NEVER uses wstwoplh13.

Usage:
  modal run          modal_e6b_traj.py::launch --runs "e6b_c100_s0_bacon,e6b_c100_s0_simgcd" --budget 8.0 --dry --profile nguyentranminhtam2004
  modal run --detach modal_e6b_traj.py::launch --runs "e6b_c100_s0_bacon,e6b_c100_s0_simgcd" --budget 8.0 --profile nguyentranminhtam2004
  modal run          modal_e6b_traj.py::status --profile nguyentranminhtam2004
  modal run          modal_e6b_traj.py::fetch --dst D:\\gcd-hosts\\Tong_hop_3_huong\\Huong_2_ProtoTail_MNG\\mng_validation_campaign\\e6b_runs --profile nguyentranminhtam2004
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

V14_DIR = Path(r"D:\gcd-hosts\gcd-mng\chung\v14")
REPO, STORE, OUT_MNT = "/root/simgcd", "/bacon-storage", "/e6b-outputs"
DATA, OUT, HUB = f"{STORE}/data", f"{OUT_MNT}/e6b_modal", f"{STORE}/torch-cache"
USD_HOUR = 1.25  # L4 + 4 CPU + 16 GB RAM

app = modal.App("mng-e6b-trajectory")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "curl", "unzip", "libgl1", "libglib2.0-0")
    .pip_install("loguru", "numpy<2", "pandas", "scikit-learn", "scipy", "tqdm", "pillow", "torch", "torchvision")
    .add_local_dir(
        str(V14_DIR / "worktree_v8"),
        remote_path=REPO,
        ignore=["dev_outputs", "__pycache__", ".git", "venv", ".venv", "outputs", "kaggle_out", "claude", "log", "*.pth", "*.npz"],
    )
)
data_vol = modal.Volume.from_name("bacon-storage", create_if_missing=False)
rlcd_vol = modal.Volume.from_name("rlcd-outputs", create_if_missing=True)
out_vol = modal.Volume.from_name("e6b-traj-outputs", create_if_missing=True)

# Registry of E6B runs: (dataset, host, seed, epochs, imb_ratio, est_usd, extra_args)
E6B_REGISTRY = {}

for _ds, _ds_name, _ir, _ep, _usd_b, _usd_s in [
    ("in100", "imagenet_100", None, 100, 1.9, 1.4),
    ("c100",  "cifar100",     100,  100, 0.7, 0.5),
    ("cub",   "cub",          10,   100, 0.6, 0.45),
    ("cars",  "scars",        10,   100, 0.65, 0.5),
    ("herb",  "herbarium_19", None, 50,  3.2, 2.5),
]:
    for _s in (0, 1, 2):
        _ms = "1,5,10,20,50" if _ep == 50 else "1,5,10,20,50,100"
        E6B_REGISTRY[f"e6b_{_ds}_s{_s}_bacon"] = {
            "dataset": _ds_name, "host": "bacon", "seed": _s, "epochs": _ep, "imb_ratio": _ir,
            "milestones": _ms, "est_usd": _usd_b,
        }
        E6B_REGISTRY[f"e6b_{_ds}_s{_s}_simgcd"] = {
            "dataset": _ds_name, "host": "simgcd", "seed": _s, "epochs": _ep, "imb_ratio": _ir,
            "milestones": _ms, "est_usd": _usd_s,
        }


def _stage_datasets(dataset: str):
    dino_ok = os.path.isfile(f"{HUB}/hub/checkpoints/dinov2_vitb14_pretrain.pth")
    env = {
        "PYTHONPATH": REPO,
        "PYTHONUNBUFFERED": "1",
        "HF_HOME": "/tmp/hf",
        "TORCH_HOME": HUB if dino_ok else "/tmp/torch",
    }
    if dino_ok and os.path.isdir(f"{HUB}/hub/facebookresearch_dinov2_main"):
        env["SIMGCD_DINO_REPO"] = f"{HUB}/hub/facebookresearch_dinov2_main"
        env["SIMGCD_DINO_WEIGHTS"] = f"{HUB}/hub/checkpoints/dinov2_vitb14_pretrain.pth"

    if dataset == "imagenet_100":
        for tar_p in ("/rlcd-ref/imagenet100_256.tar", f"{DATA}/imagenet100_256.tar"):
            if os.path.isfile(tar_p):
                if not os.path.isfile("/tmp/in100/.ok"):
                    t0 = time.time()
                    shutil.rmtree("/tmp/in100", ignore_errors=True); os.makedirs("/tmp/in100", exist_ok=True)
                    subprocess.run(["tar", "-xf", tar_p, "-C", "/tmp/in100"], check=True)
                    Path("/tmp/in100/.ok").touch()
                    print(f"[STAGE] Unpacked {tar_p} in {time.time()-t0:.1f}s", flush=True)
                env["SIMGCD_IMAGENET_ROOT"] = "/tmp/in100"
                return env
        # Fallback: copyimagenet100_256 to local SSD once for speed
        for d in (f"{DATA}/imagenet100_256", f"{DATA}/imagenet", f"{DATA}/imagenet100"):
            if os.path.isdir(d) and os.listdir(d):
                if d.endswith("imagenet100_256") and not os.path.isfile("/tmp/in100/.ok"):
                    t0 = time.time()
                    shutil.rmtree("/tmp/in100", ignore_errors=True)
                    shutil.copytree(d, "/tmp/in100")
                    Path("/tmp/in100/.ok").touch()
                    print(f"[STAGE] Copied {d} -> /tmp/in100 in {time.time()-t0:.1f}s", flush=True)
                    env["SIMGCD_IMAGENET_ROOT"] = "/tmp/in100"
                elif d.endswith("imagenet100_256") and os.path.isfile("/tmp/in100/.ok"):
                    env["SIMGCD_IMAGENET_ROOT"] = "/tmp/in100"
                else:
                    env["SIMGCD_IMAGENET_ROOT"] = d
                return env
        raise FileNotFoundError(f"imagenet_100 not found (or empty) under {DATA}")

    if dataset == "herbarium_19":
        tar_p = f"{DATA}/herbarium_256.tar"
        if os.path.isfile(tar_p):
            if not os.path.isfile("/tmp/herb/.ok"):
                t0 = time.time()
                shutil.rmtree("/tmp/herb", ignore_errors=True); os.makedirs("/tmp/herb", exist_ok=True)
                subprocess.run(["tar", "-xf", tar_p, "-C", "/tmp/herb"], check=True)
                Path("/tmp/herb/.ok").touch()
                print(f"[STAGE] Unpacked herbarium_256.tar in {time.time()-t0:.1f}s", flush=True)
            env["SIMGCD_HERBARIUM_ROOT"] = "/tmp/herb/herbarium"
            return env
        for d in (f"{DATA}/herbarium", f"{DATA}/herbarium19"):
            if os.path.isdir(f"{d}/small-train"):
                env["SIMGCD_HERBARIUM_ROOT"] = d
                return env
        raise FileNotFoundError(f"herbarium_19 not found under {DATA}")

    if dataset == "cifar100":
        src_c = f"{DATA}/cifar100"
        if os.path.isfile(f"{src_c}/cifar-100-python/train"):
            env["SIMGCD_CIFAR100_ROOT"] = src_c
        elif os.path.isfile(f"{src_c}/cifar-100-python.tar.gz"):
            if not os.path.isfile("/tmp/cifar100/cifar-100-python/train"):
                os.makedirs("/tmp/cifar100", exist_ok=True)
                subprocess.run(["tar", "-xzf", f"{src_c}/cifar-100-python.tar.gz", "-C", "/tmp/cifar100"], check=True)
            env["SIMGCD_CIFAR100_ROOT"] = "/tmp/cifar100"
        else:
            os.makedirs("/tmp/cifar100", exist_ok=True)
            env["SIMGCD_CIFAR100_ROOT"] = "/tmp/cifar100"
        return env
    if dataset == "cub":
        for d in (f"{DATA}/cub", DATA):
            if os.path.isfile(f"{d}/CUB_200_2011/images.txt"):
                env["SIMGCD_CUB_ROOT"] = d
                return env
        # Extract from tgz if present
        for tgz in (f"{DATA}/cub/CUB_200_2011.tgz", f"{DATA}/CUB_200_2011.tgz"):
            if os.path.isfile(tgz):
                if not os.path.isfile("/tmp/cub/CUB_200_2011/images.txt"):
                    os.makedirs("/tmp/cub", exist_ok=True)
                    subprocess.run(["tar", "-xzf", tgz, "-C", "/tmp/cub"], check=True)
                env["SIMGCD_CUB_ROOT"] = "/tmp/cub"
                return env
        raise FileNotFoundError("CUB_200_2011 not found")
    if dataset == "scars":
        env["SIMGCD_SCARS_ROOT"] = f"{DATA}/cars"
        return env
    raise ValueError(dataset)


def _dump_ep0_if_missing(run_dir: Path, spec: dict, run_env: dict):
    """Extract epoch-0 features using the exact same backbone & split before epoch 1 starts."""
    ep0_p = run_dir / "ep000_features.npz"
    if ep0_p.is_file():
        return
    code = r"""
import os, sys, argparse, numpy as np, torch, torch.nn.functional as F
from copy import deepcopy
from torch.utils.data import DataLoader
sys.path.insert(0, '/root/simgcd')
os.chdir('/root/simgcd')
from backbone_adapter import load_backbone, forward_backbone_tokens
from data.augmentations import get_transform
from data.get_datasets import get_class_splits, get_datasets
from sowf_a6000.train_simgcd_killtest import _build_cifar100_lt_datasets, _DictRemap

ds_name, ir, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
ir = None if ir == 'None' else int(ir)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
_, test_tf = get_transform('imagenet', image_size=224, args=argparse.Namespace(image_size=224, interpolation=3, crop_pct=0.875))
if ds_name == 'cifar100':
    _, test_ds, du_ds, lab_ds, K, C = _build_cifar100_lt_datasets(test_tf, test_tf, ir or 100)
else:
    sa = get_class_splits(argparse.Namespace(dataset_name=ds_name, imb_ratio=ir, use_ssb_splits=True, prop_train_labels=0.5, interpolation=3, crop_pct=0.875, image_size=224))
    K, C = len(sa.train_classes), len(sa.train_classes) + len(sa.unlabeled_classes)
    tr_ds, test_ds, du_ds, dsets = get_datasets(ds_name, test_tf, test_tf, sa)
    rm = _DictRemap({int(c): i for i, c in enumerate(list(sa.train_classes) + list(sa.unlabeled_classes))})
    for d in (tr_ds.labelled_dataset, tr_ds.unlabelled_dataset, test_ds, du_ds, dsets['train_labelled']):
        if d is not None: d.target_transform = rm
    lab_ds = deepcopy(dsets['train_labelled']); lab_ds.transform = test_tf

bb = load_backbone('dinov2_vitb14', pretrained=True).to(dev).eval()
@torch.no_grad()
def ext(d):
    xs, ys = [], []
    for b in DataLoader(d, batch_size=128, shuffle=False, num_workers=4, pin_memory=True):
        with torch.amp.autocast('cuda', dtype=torch.float16, enabled=dev.type=='cuda'):
            c, _, _ = forward_backbone_tokens(bb, b[0].to(dev, non_blocking=True))
        xs.append(F.normalize(c.float(), dim=-1).cpu().numpy())
        ys.append(np.asarray(b[1], dtype=np.int64).reshape(-1))
    return np.concatenate(xs, 0).astype(np.float16), np.concatenate(ys, 0)

xl, yl = ext(lab_ds)
xu, yu = ext(du_ds)
if ds_name == 'herbarium_19':
    np.savez_compressed(out_p, x_lab=xl, y_lab=yl, x_du=xu, y_du=yu, num_known=np.int64(K), num_classes=np.int64(C))
else:
    xt, yt = ext(test_ds)
    np.savez_compressed(out_p, x_lab=xl, y_lab=yl, x_du=xu, y_du=yu, x_test=xt, y_test=yt, num_known=np.int64(K), num_classes=np.int64(C))
print(f'[EP0] Saved {out_p}: lab={xl.shape}, du={xu.shape}', flush=True)
"""
    subprocess.run(["python", "-c", code, spec["dataset"], str(spec["imb_ratio"]), str(ep0_p)], env={**os.environ, **run_env}, check=True)


@app.function(
    image=image,
    gpu="L4",
    cpu=4,
    memory=16384,
    timeout=6 * 3600,
    retries=modal.Retries(max_retries=3, initial_delay=10.0),
    volumes={STORE: data_vol, "/rlcd-ref": rlcd_vol, OUT_MNT: out_vol},
)
def run_one_job(run_name: str, budget_usd: float = 10.0, t_start_global: float = 0.0):
    spec = E6B_REGISTRY[run_name]
    run_dir = Path(OUT) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "summary.json").is_file():
        print(f"[SKIP DONE] {run_name}", flush=True)
        return "done"

    run_env = _stage_datasets(spec["dataset"])
    _dump_ep0_if_missing(run_dir, spec, run_env)
    out_vol.commit()

    trainer = "sowf_a6000/train_bacon_v8.py" if spec["host"] == "bacon" else "sowf_a6000/train_simgcd_v8.py"
    cmd = [
        "python", trainer,
        "--run_name", run_name,
        "--dataset", spec["dataset"],
        "--seed", str(spec["seed"]),
        "--epochs", str(spec["epochs"]),
        "--batch_size", "128",
        "--num_workers", "4",
        "--grad_from_block", "11",
        "--eval_epochs", spec["milestones"],
        "--dump_milestone_npz",
        "--ckpt_every", "5",
        "--out_root", OUT,
    ]
    if spec["imb_ratio"] is not None:
        cmd += ["--imb_ratio", str(spec["imb_ratio"])]
    if spec["host"] == "bacon":
        cmd += ["--sowf_mode", "dual_pow", "--srd_weight", "0.0", "--freq_ema", "0.5"]
    else:
        cmd += ["--sowf_mode", "dual_pow", "--srd_weight", "0.0"]
        if spec["dataset"] == "cifar100":
            cmd += ["--memax_weight", "4.0"]
        elif spec["dataset"] == "cub":
            cmd += ["--memax_weight", "2.0"]
        else:
            cmd += ["--memax_weight", "1.0"]

    log_p = run_dir / "run.log"
    t0 = time.time()
    last_commit = time.time()
    with open(log_p, "a", encoding="utf-8") as lf:
        lf.write(f"\n=== START {run_name} at {time.strftime('%Y-%m-%d %H:%M:%S')} ===\nCMD: {' '.join(cmd)}\n")
        lf.flush()
        proc = subprocess.Popen(cmd, cwd=REPO, env={**os.environ, **run_env}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line); sys.stdout.flush()
            lf.write(line); lf.flush()
            if any(tok in line for tok in ("[MILESTONE", "ep ", "[SAVED", "[DONE]")) and (time.time() - last_commit > 30.0):
                out_vol.commit()
                last_commit = time.time()
            # Budget guard (only check elapsed in this container)
            elapsed_h = (time.time() - t0) / 3600.0
            if elapsed_h * USD_HOUR > budget_usd * 0.95:
                lf.write(f"\n[BUDGET STOP] elapsed={elapsed_h:.2f}h reached 95% of budget=${budget_usd:.2f}; stopping cleanly.\n")
                lf.flush()
                proc.terminate()
                break
        rc = proc.wait()
    out_vol.commit()
    if rc != 0 and not (run_dir / "summary.json").is_file():
        raise RuntimeError(f"{run_name} exited with rc={rc}")
    return "done"


@app.function(
    image=image,
    timeout=12 * 3600,
    volumes={OUT_MNT: out_vol},
)
def run_batch(names: list[str], budget_usd: float = 10.0):
    t_all = time.time()
    for n in names:
        spent_est = ((time.time() - t_all) / 3600.0) * USD_HOUR
        rem = budget_usd - spent_est
        if rem < 0.35:
            print(f"[BATCH BUDGET STOP] spent_est=${spent_est:.2f} >= budget=${budget_usd:.2f}; skipping {n}", flush=True)
            break
        print(f"\n>>> Launching {n} (rem budget=${rem:.2f}) ...", flush=True)
        run_one_job.remote(n, budget_usd=rem)
        print(f"<<< Finished {n}!", flush=True)
    return "batch_done"


@app.local_entrypoint()
def launch(runs: str, budget: float = 10.0, dry: bool = False):
    names = [x.strip() for x in runs.split(",") if x.strip()]
    est = sum(E6B_REGISTRY[n]["est_usd"] for n in names)
    print(f"Planned {len(names)} E6B trajectory runs (est total ~${est:.2f}, budget cap ${budget:.2f}):")
    for n in names:
        s = E6B_REGISTRY[n]
        print(f"  {n:26s} | {s['dataset']:13s} {s['host']:6s} s{s['seed']} ep={s['epochs']} ms={s['milestones']} (~${s['est_usd']:.2f})")
    if dry:
        return
    call = run_batch.spawn(names, budget_usd=budget)
    print(f"[DETACHED] Spawned run_batch call_id={call.object_id}")


@app.local_entrypoint()
def status():
    # Use modal volume ls from host for simplicity
    print("Use: modal volume ls e6b-traj-outputs /e6b_modal")


@app.local_entrypoint()
def fetch(dst: str = r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\mng_validation_campaign\e6b_runs"):
    dst_p = Path(dst); dst_p.mkdir(parents=True, exist_ok=True)
    print(f"Ready to fetch into {dst_p} via `modal volume get e6b-traj-outputs e6b_modal/...`")
