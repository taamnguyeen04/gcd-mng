"""Preemption-safe Modal L4 runner for official RLCD (ICML 2025) + MNG feature export.
Uses existing bacon-storage volume (never above 30 USD per account; never uses wstwoplh13).

Usage:
  modal run          modal_rlcd.py::drill --run rlcd_smoke_c100_s0_2ep_dinov2 --profile aloalo01
  modal run          modal_rlcd.py::launch --runs "rlcd_herb_s0_200ep_dinov2" --budget 18 --dry --profile tam05
  modal run --detach modal_rlcd.py::launch --runs "rlcd_herb_s0_200ep_dinov2" --budget 18 --profile tam05
  modal run          modal_rlcd.py::status --profile tam05
  modal run          modal_rlcd.py::fetch --dst D:\\gcd-hosts\\Tong_hop_3_huong\\Huong_2_ProtoTail_MNG\\runs_rlcd --profile tam05
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO, STORE, OUT_MNT = "/root/simgcd", "/bacon-storage", "/rlcd-outputs"
DATA, OUT, HUB = f"{STORE}/data", f"{OUT_MNT}/rlcd_modal", f"{STORE}/torch-cache"
USD_HOUR = 1.25  # L4 + 4 CPU + 16 GB
KEEP = ("run.log", "summary.json", "attempts.json", "final_features.npz")

app = modal.App("mng-rlcd-icml25")
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "curl", "unzip", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.3.0",
        "torchvision==0.18.0",
        "timm==0.9.16",
        "huggingface_hub==0.24.7",
        "numpy==1.26.4",
        "pandas",
        "scikit-learn",
        "scipy",
        "tqdm",
        "pillow",
        "loguru",
    )
    .add_local_dir(
        str(HERE / "worktree_v8"),
        remote_path=REPO,
        ignore=["dev_outputs", "__pycache__", ".git", "venv", ".venv", "outputs", "kaggle_out", "claude", "log", "*.pth", "*.npz"],
    )
    .add_local_file(str(HERE / "train_rlcd_v14.py"), "/root/train_rlcd_v14.py")
)
data_vol = modal.Volume.from_name("bacon-storage", create_if_missing=False)
out_vol = modal.Volume.from_name("rlcd-outputs", create_if_missing=True)

FIND_IN100 = """
import sys, os
sys.path.insert(0, '.')
from data.imagenet import resolve_imagenet100_split_txts
from data.LT_dataset import LT_Dataset
r = sys.argv[1]
p = [x for t in resolve_imagenet100_split_txts(r) for x in LT_Dataset(root=r, txt=t).img_path]
print('FOUND', sum(os.path.isfile(x) for x in p), len(p))
"""


def find_in100():
    if os.path.isfile(f"{OUT_MNT}/imagenet100_256.tar"):
        return f"{OUT_MNT}/imagenet100_256.tar"
    for d in (f"{DATA}/imagenet100_256", f"{DATA}/imagenet", f"{DATA}/imagenet100"):
        if os.path.isdir(d):
            r = subprocess.run([sys.executable, "-c", FIND_IN100, d], cwd=REPO, capture_output=True, text=True)
            line = [x.split() for x in r.stdout.splitlines() if x.startswith("FOUND")]
            if line and line[0][1] == line[0][2] == "17205":
                return d
    return None


def find_herb():
    if os.path.isfile(f"{OUT_MNT}/herbarium_256.tar"):
        return ("tar", f"{OUT_MNT}/herbarium_256.tar")
    if os.path.isfile(f"{DATA}/herbarium_256.tar"):
        return ("tar", f"{DATA}/herbarium_256.tar")
    for d in (f"{DATA}/herbarium", f"{DATA}/herbarium19"):
        if os.path.isdir(f"{d}/small-train"):
            return ("dir", d)
    return (None, None)


def stage_herb_local(kind, src, dst="/tmp/herb"):
    if kind != "tar":
        return src
    marker = f"{dst}/.ok"
    if os.path.isfile(marker):
        return f"{dst}/herbarium"
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst, exist_ok=True)
    t0 = time.time()
    subprocess.run(["tar", "-xf", src, "-C", dst], check=True)
    Path(marker).touch()
    print(f"[DATA] Unpacked Herbarium tar -> {dst}/herbarium in {time.time() - t0:.1f}s", flush=True)
    return f"{dst}/herbarium"


def stage_in100_local(src, dst="/tmp/in100"):
    if src.endswith(".tar"):
        if not os.path.isfile(f"{dst}/.ok"):
            t0 = time.time()
            shutil.rmtree(dst, ignore_errors=True)
            os.makedirs(dst, exist_ok=True)
            subprocess.run(["tar", "-xf", src, "-C", dst], check=True)
            Path(f"{dst}/.ok").touch()
            print(f"[DATA] Unpacked IN100 tar -> {dst} in {time.time() - t0:.1f}s", flush=True)
        return dst
    if src.endswith("imagenet100_256") and not os.path.isfile(f"{dst}/.ok"):
        t0 = time.time()
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src, dst)
        Path(f"{dst}/.ok").touch()
        print(f"[DATA] Staged IN100 -> {dst} in {time.time() - t0:.1f}s", flush=True)
        return dst
    return dst if os.path.isfile(f"{dst}/.ok") else src


def build_env(dataset: str):
    hf_cache = "/tmp/hf_cache"
    os.makedirs(hf_cache, exist_ok=True)
    env = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        TORCH_HOME="/tmp/torch_cache",
        HF_HOME=hf_cache,
        TIMM_CACHE_DIR=hf_cache,
    )
    if dataset == "herbarium_19":
        kind, src = find_herb()
        assert src, "Herbarium 19 not found on bacon-storage!"
        env["SIMGCD_HERBARIUM_ROOT"] = stage_herb_local(kind, src)
    elif dataset == "imagenet_100":
        src = find_in100()
        assert src, "ImageNet-100 not found on bacon-storage!"
        env["SIMGCD_IMAGENET_ROOT"] = stage_in100_local(src)
    elif dataset == "cifar100":
        if os.path.isfile(f"{DATA}/cifar100/cifar-100-python/train"):
            env["SIMGCD_CIFAR100_ROOT"] = f"{DATA}/cifar100"
        else:
            os.makedirs("/tmp/cifar100", exist_ok=True)
            env["SIMGCD_CIFAR100_ROOT"] = "/tmp/cifar100"
    elif dataset == "scars":
        env["SIMGCD_SCARS_ROOT"] = f"{DATA}/cars"
    elif dataset == "aircraft":
        env["SIMGCD_AIRCRAFT_ROOT"] = f"{DATA}/aircraft/fgvc-aircraft-2013b" if os.path.isdir(f"{DATA}/aircraft/fgvc-aircraft-2013b/data/images") else f"{DATA}/aircraft"
    elif dataset == "cub":
        env["SIMGCD_CUB_ROOT"] = f"{DATA}/cub" if os.path.isfile(f"{DATA}/cub/CUB_200_2011/images.txt") else DATA
    return env


def run_catalog():
    """Exact official RLCD recipes across all datasets & both backbones."""
    jobs = {}

    def add(name, dataset, model_type, epochs, seed, est_h, imb=100, dw=1.0, cross_w=0.5, fc_temp=0.1, difflr=False, ckpt_every=5):
        cmd = [
            "python", "/root/train_rlcd_v14.py",
            "--dataset", dataset,
            "--imb_ratio", str(imb),
            "--model_type", model_type,
            "--epochs", str(epochs),
            "--seed", str(seed),
            "--dw", str(dw),
            "--cross_weight", str(cross_w),
            "--fc_temp", str(fc_temp),
            "--ckpt_every", str(ckpt_every),
            "--out_dir", f"{OUT}/{name}",
        ]
        if difflr:
            cmd.append("--difflr")
        jobs[name] = {
            "run_name": name,
            "dataset": dataset,
            "cmd": cmd,
            "est_h": est_h,
            "cap": max(30.0, est_h * 60.0 * 1.8),
        }

    # Smoke drills (2 epochs, ckpt every 1 epoch)
    add("rlcd_smoke_c100_s0_2ep_dinov2", "cifar100", "dinov2", 2, 0, 0.15, imb=100, dw=0.5, difflr=True, ckpt_every=1)
    add("rlcd_smoke_herb_s0_2ep_dinov2", "herbarium_19", "dinov2", 2, 0, 0.25, imb=46, dw=1.0, fc_temp=0.07, ckpt_every=1)

    for s in (0, 1, 2):
        # 1. Herbarium 19 (official ICML 2025 RLCD recipe: DINOv2, 200ep, dw=1.0, cross_w=0.5, fc_temp=0.07)
        add(f"rlcd_herb_s{s}_200ep_dinov2", "herbarium_19", "dinov2", 200, s, 7.5, imb=46, dw=1.0, cross_w=0.5, fc_temp=0.07)
        # 2. IN100-LT & C100-LT DINOv2 (100ep -> Table 1 & 2 4th trained host)
        add(f"rlcd_in100_s{s}_100ep_dinov2", "imagenet_100", "dinov2", 100, s, 1.8, imb=213, dw=1.0, cross_w=0.5, fc_temp=0.1, difflr=True)
        add(f"rlcd_c100ir100_s{s}_100ep_dinov2", "cifar100", "dinov2", 100, s, 1.3, imb=100, dw=0.5, cross_w=0.5, fc_temp=0.1, difflr=True)
        # 3. IN100-LT & C100-LT DINO ViT-B/16 (200ep -> Table 4 same-backbone SOTA)
        add(f"rlcd_in100_s{s}_200ep_dino1", "imagenet_100", "dino", 200, s, 2.8, imb=213, dw=1.0, cross_w=0.5, fc_temp=0.1, difflr=True)
        add(f"rlcd_c100ir100_s{s}_200ep_dino1", "cifar100", "dino", 200, s, 2.0, imb=100, dw=0.5, cross_w=0.5, fc_temp=0.1, difflr=True)
        # 4. Fine-Grained DINOv2 (100ep -> Table 1 & 2 complete 6-benchmark RLCD host)
        add(f"rlcd_cars_s{s}_100ep_dinov2", "scars", "dinov2", 100, s, 1.0, imb=10, dw=1.0, cross_w=0.5, fc_temp=0.1)
        add(f"rlcd_cub_s{s}_100ep_dinov2", "cub", "dinov2", 100, s, 0.8, imb=10, dw=0.5, cross_w=0.5, fc_temp=0.1, difflr=True)
        add(f"rlcd_air_s{s}_100ep_dinov2", "aircraft", "dinov2", 100, s, 0.8, imb=10, dw=1.0, cross_w=0.5, fc_temp=0.1)
    return jobs


def _train_worker(j, d: Path, env: dict, commit):
    name, bf = j["run_name"], d / "attempts.json"
    if (d / "summary.json").is_file():
        return f"SKIP {name}: already done"
    d.mkdir(parents=True, exist_ok=True)
    book = json.loads(bf.read_text(encoding="utf-8")) if bf.is_file() else []
    spent, n = sum(a["minutes"] for a in book), len(book) + 1
    last = max([a["epoch"] for a in book] or [0])
    if spent >= j["cap"]:
        return f"STOPPED {name}: cap {j['cap']:.0f}m reached"
    t0 = time.time()
    me = {"start": time.strftime("%Y-%m-%d %H:%M:%S"), "epoch": last, "minutes": 0.0, "end": "running"}
    book.append(me)

    def note(end=None):
        me["minutes"] = round((time.time() - t0) / 60.0, 2)
        if end:
            me["end"] = end
        tmp = d / "attempts.json.tmp"
        tmp.write_text(json.dumps(book, indent=1), encoding="utf-8")
        os.replace(tmp, bf)
        commit()

    p = None
    with open(d / "run.log", "a", encoding="utf-8") as lf:
        def out(x):
            print(f"[{name}] {x}", flush=True)
            lf.write(x + "\n")
        try:
            out(f"[ATTEMPT {n}] {name}: start_ep={last}, prior_min={spent:.1f}")
            note()
            p = subprocess.Popen(j["cmd"], cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                out(line.rstrip("\n"))
                if line.startswith("[CKPT] epoch "):
                    me["epoch"] = int(line.split()[2])
                    lf.flush()
                    note()
                if j.get("drill") and not (d / "drill_killed").is_file() and line.startswith("[CKPT] epoch "):
                    (d / "drill_killed").touch()
                    commit()
                    raise RuntimeError("DRILL: killed on purpose after epoch 1 to verify resume")
                if spent + (time.time() - t0) / 60.0 > j["cap"]:
                    p.kill()
                    p.wait()
                    note("cap")
                    return f"STOPPED {name}: cap"
            rc = p.wait()
            if rc or not (d / "summary.json").is_file():
                raise RuntimeError(f"{name} exited rc={rc}")
        except BaseException as e:
            if p is not None and p.poll() is None:
                p.kill()
                p.wait()
            out(f"[ATTEMPT {n} ENDED] {type(e).__name__}: {str(e)[:200]}, last_ep={me['epoch']}")
            lf.flush()
            note("preempted" if isinstance(e, (KeyboardInterrupt, SystemExit)) else "drill_kill" if "DRILL" in str(e) else f"err: {str(e)[:120]}")
            raise
    for f in ("last.pt", "last.pt.tmp"):
        (d / f).unlink(missing_ok=True)
    note("done")
    return f"DONE {name}: {n} attempts, {sum(a['minutes'] for a in book):.1f}m"


@app.function(
    image=image,
    gpu="L4",
    volumes={STORE: data_vol, OUT_MNT: out_vol},
    cpu=4.0,
    memory=16384,
    timeout=20 * 60 * 60,
    retries=modal.Retries(max_retries=4, backoff_coefficient=1.0, initial_delay=20.0),
    max_containers=4,
)
def run_one(j):
    try:
        out_vol.reload()
    except RuntimeError:
        pass
    return _train_worker(j, Path(OUT) / j["run_name"], build_env(j["dataset"]), out_vol.commit)


@app.function(image=image, volumes={OUT_MNT: out_vol}, cpu=2.0, memory=4096, timeout=15 * 60)
def look():
    try:
        out_vol.reload()
    except RuntimeError:
        pass
    runs = {}
    if os.path.isdir(OUT):
        for d in sorted(Path(OUT).iterdir()):
            if d.is_dir():
                b = json.loads((d / "attempts.json").read_text(encoding="utf-8")) if (d / "attempts.json").is_file() else []
                runs[d.name] = {
                    "done": (d / "summary.json").is_file(),
                    "epoch": max([a["epoch"] for a in b] or [0]),
                    "minutes": round(sum(a["minutes"] for a in b), 1),
                    "attempts": len(b),
                    "last_end": b[-1]["end"] if b else "",
                    "files": [f for f in KEEP if (d / f).is_file()],
                }
    return {"runs": runs}


@app.function(image=image, volumes={STORE: data_vol, OUT_MNT: out_vol}, cpu=8.0, memory=16384, timeout=45 * 60)
def build_herb_tar():
    """CPU-only: resize Herbarium 19 small-train to 256px and pack into /rlcd-outputs/herbarium_256.tar (~$0.05)."""
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image

    out_vol.reload()
    tar_p = Path(f"{OUT_MNT}/herbarium_256.tar")
    if tar_p.is_file() and tar_p.stat().st_size > 100_000_000:
        return f"SKIP: {tar_p} already exists ({tar_p.stat().st_size / 1e6:.1f} MB)"
    src_root = next((Path(d) for d in (f"{DATA}/herbarium", f"{DATA}/herbarium19") if os.path.isdir(f"{d}/small-train")), None)
    assert src_root is not None, "Herbarium small-train not found on bacon-storage!"
    t0 = time.time()
    tmp_root = Path("/tmp/herb_build/herbarium")
    shutil.rmtree("/tmp/herb_build", ignore_errors=True)
    imgs = [p for p in (src_root / "small-train").rglob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    print(f"[PREP] Found {len(imgs)} images in {src_root}/small-train; resizing to 256px with 16 threads...", flush=True)

    def proc(p: Path):
        rel = p.relative_to(src_root)
        dst = tmp_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(p) as im:
            im = im.convert("RGB")
            w, h = im.size
            s = 256.0 / min(w, h)
            if s < 1.0:
                im = im.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), Image.BILINEAR)
            im.save(dst, format="JPEG", quality=92)

    with ThreadPoolExecutor(max_workers=16) as ex:
        for i, _ in enumerate(ex.map(proc, imgs), 1):
            if i % 5000 == 0 or i == len(imgs):
                print(f"[PREP] Resized {i}/{len(imgs)} in {time.time()-t0:.1f}s", flush=True)
    for fn in ("categories.txt", "train_metadata.tsv"):
        if (src_root / fn).is_file():
            shutil.copy2(src_root / fn, tmp_root / fn)
    tmp_tar = Path("/tmp/herbarium_256.tar")
    subprocess.run(["tar", "-cf", str(tmp_tar), "-C", "/tmp/herb_build", "herbarium"], check=True)
    shutil.copy2(tmp_tar, tar_p)
    out_vol.commit()
    return f"DONE: {tar_p} ({tar_p.stat().st_size / 1e6:.1f} MB) in {time.time()-t0:.1f}s"


@app.local_entrypoint()
def prep_herb():
    print(build_herb_tar.remote(), flush=True)


@app.local_entrypoint()
def drill(run: str = "rlcd_smoke_c100_s0_2ep_dinov2"):
    cat = run_catalog()
    assert run in cat, f"Unknown drill {run}"
    j = dict(cat[run], drill=True)
    res = run_one.remote(j)
    print("DRILL RESULT:", res)
    st = look.remote()["runs"].get(run, {})
    if st.get("done") and st.get("attempts", 0) >= 2:
        print("DRILL PASS", st)
    else:
        print("DRILL FAIL", st)


@app.local_entrypoint()
def launch(runs: str = "", budget: float = 20.0, dry: bool = False):
    cat = run_catalog()
    names = [x.strip() for x in runs.split(",") if x.strip()]
    assert names, "Pass --runs 'name1,name2'"
    todo = [cat[n] for n in names]
    est_usd = sum(j["est_h"] for j in todo) * USD_HOUR
    print(f"Plan: {len(todo)} runs | est={est_usd:.2f} USD | budget={budget:.2f} USD")
    for j in todo:
        print(f"  - {j['run_name']} (est {j['est_h']:.1f}h = ${j['est_h']*USD_HOUR:.2f})")
    assert est_usd <= budget, f"Estimated ${est_usd:.2f} exceeds budget ${budget:.2f}!"
    if dry:
        print("[DRY] OK")
        return
    for j in todo:
        print("[SPAWNED]", j["run_name"], run_one.spawn(j).object_id, flush=True)


@app.local_entrypoint()
def status():
    r = look.remote()["runs"]
    if not r:
        print("No RLCD runs yet.")
        return
    for k, v in r.items():
        print(f"{k:34s} | done={str(v['done']):5s} | ep={v['epoch']:3d} | min={v['minutes']:5.1f} | att={v['attempts']} | {v['last_end']}")


@app.local_entrypoint()
def fetch(dst: str = r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\runs_rlcd"):
    dst_p = Path(dst)
    dst_p.mkdir(parents=True, exist_ok=True)
    r = look.remote()["runs"]
    got = 0
    for name, info in r.items():
        if not info["done"] or "smoke" in name:
            continue
        out_d = dst_p / name
        if (out_d / "final_features.npz").is_file() and (out_d / "summary.json").is_file():
            print(f"[SKIP] {name} already fetched")
            continue
        out_d.mkdir(parents=True, exist_ok=True)
        for fn in info["files"]:
            remote_p = f"rlcd_modal/{name}/{fn}"
            data = b"".join(out_vol.read_file(remote_p))
            (out_d / fn).write_bytes(data)
        print(f"[FETCHED] {name} ({len(info['files'])} files)")
        got += 1
    print(f"Fetched {got} runs into {dst_p}")
