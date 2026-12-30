"""Isolated Modal L4 launcher for RLCD DINO ViT-B/16 IN100-LT (200ep, 3 seeds) WITH --difflr fix.
Uses swgcd-in100-lt/in100_lt_d02.tar already on aloalo01 and writes cleanly to rlcd-outputs.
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
REPO, IN_MNT, OUT_MNT = "/root/simgcd", "/in100-tar", "/rlcd-outputs"
OUT = f"{OUT_MNT}/rlcd_modal"

app = modal.App("mng-rlcd-in100-dino1-dlr")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "curl", "unzip", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.3.0", "torchvision==0.18.0", "timm==0.9.16",
        "huggingface_hub==0.24.7", "numpy==1.26.4", "pandas",
        "scikit-learn", "scipy", "tqdm", "pillow", "loguru",
    )
    .add_local_dir(
        str(V14_DIR / "worktree_v8"), remote_path=REPO,
        ignore=["dev_outputs", "__pycache__", ".git", "venv", ".venv", "outputs", "kaggle_out", "claude", "log", "*.pth", "*.npz"],
    )
    .add_local_file(str(V14_DIR / "train_rlcd_v14.py"), "/root/train_rlcd_v14.py")
)
in_vol = modal.Volume.from_name("swgcd-in100-lt", create_if_missing=False)
out_vol = modal.Volume.from_name("rlcd-outputs", create_if_missing=True)


def _stage_in100():
    dst = "/tmp/in100"
    if not os.path.isfile(f"{dst}/.ok"):
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(dst, exist_ok=True)
        t0 = time.time()
        subprocess.run(["tar", "-xf", f"{IN_MNT}/in100_lt_d02.tar", "-C", dst], check=True)
        Path(f"{dst}/.ok").touch()
        print(f"[STAGE] Unpacked in100_lt_d02.tar in {time.time()-t0:.1f}s", flush=True)
    # Locate exact root with train/ and val/
    for root, dirs, _ in os.walk(dst):
        if "train" in dirs and "val" in dirs:
            return root
    raise FileNotFoundError(f"Could not find train/ + val/ inside {dst}")


@app.function(
    image=image,
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=6 * 3600,
    retries=modal.Retries(max_retries=3, initial_delay=15.0),
    volumes={IN_MNT: in_vol, OUT_MNT: out_vol},
    max_containers=3,
)
def run_seed(seed: int):
    name = f"rlcd_in100_s{seed}_200ep_dino1_dlr"
    out_d = Path(OUT) / name
    out_d.mkdir(parents=True, exist_ok=True)
    if (out_d / "summary.json").is_file():
        return f"SKIP {name}: done"

    in_root = _stage_in100()
    # Verify exact 17,205 images match canonical split lists
    chk = subprocess.run(
        ["python", "-c",
         "import sys, os; sys.path.insert(0,'.'); from data.imagenet import resolve_imagenet100_split_txts; "
         "from data.LT_dataset import LT_Dataset; r=sys.argv[1]; "
         "p=[x for t in resolve_imagenet100_split_txts(r) for x in LT_Dataset(root=r, txt=t).img_path]; "
         "print('FOUND', sum(os.path.isfile(x) for x in p), len(p))", in_root],
        cwd=REPO, capture_output=True, text=True,
    )
    print(f"[CHECK {name}] {chk.stdout.strip()}", flush=True)

    env = dict(
        os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
        SIMGCD_IMAGENET_ROOT=in_root, TORCH_HOME="/tmp/torch_cache",
        HF_HOME="/tmp/hf_cache", TIMM_CACHE_DIR="/tmp/hf_cache",
    )
    cmd = [
        "python", "/root/train_rlcd_v14.py",
        "--dataset", "imagenet_100", "--imb_ratio", "213",
        "--model_type", "dino", "--epochs", "200", "--seed", str(seed),
        "--dw", "1.0", "--cross_weight", "0.5", "--fc_temp", "0.1",
        "--difflr", "--ckpt_every", "5", "--out_dir", str(out_d),
    ]
    last_c = time.time()
    with open(out_d / "run.log", "a", encoding="utf-8") as lf:
        lf.write(f"\n=== START {name} ===\nCMD: {' '.join(cmd)}\n"); lf.flush()
        proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(f"[{name}] {line}"); sys.stdout.flush()
            lf.write(line); lf.flush()
            if (line.startswith("[CKPT]") or "[EP " in line or "[DONE]" in line) and (time.time() - last_c > 30.0):
                out_vol.commit(); last_c = time.time()
        rc = proc.wait()
    out_vol.commit()
    if rc != 0 and not (out_d / "summary.json").is_file():
        raise RuntimeError(f"{name} failed rc={rc}")
    return f"DONE {name}"


@app.local_entrypoint()
def launch():
    for s in (0, 1, 2):
        c = run_seed.spawn(s)
        print(f"[SPAWNED] rlcd_in100_s{s}_200ep_dino1_dlr -> {c.object_id}", flush=True)
