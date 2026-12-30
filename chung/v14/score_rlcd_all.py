"""Score all completed RLCD (ICML 2025) runs in runs_rlcd/ and save persistent CSVs
matching all_scores.csv and part_b_scores.csv schemas for build_revised_paper_v2.py.

Supports --resume so overnight Herbarium 200ep runs can be added in seconds once fetched.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch

V14_DIR = Path(__file__).resolve().parent
WT_DIR = V14_DIR / "worktree_v8"
sys.path.insert(0, str(V14_DIR))
sys.path.insert(0, str(WT_DIR))
sys.path.insert(0, str(WT_DIR / "sowf_a6000"))

import run_part_b_revision as pb
import score_mng
from sowf_a6000 import ebward_plugin as ebp, eval_suite as ev, metrics

RUNS_ROOT = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\runs_rlcd")
OUT_DIR = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v2")


def parse_run(name: str):
    """Map rlcd_<ds>_s<seed>_<ep>ep_<bb> -> (ds_key, arm_label, seed)."""
    parts = name.split("_")
    if len(parts) < 5 or parts[0] != "rlcd" or "smoke" in name:
        return None
    ds = parts[1]
    seed = int(parts[2].lstrip("s"))
    ep = parts[3]  # e.g. 100ep, 200ep
    bb = parts[4]  # dinov2, dino1
    if bb == "dino1":
        arm = "RLCD, DINO ViT-B/16"
    elif ds == "herb" and ep == "200ep":
        arm = "RLCD, 200 epochs"
    else:
        arm = "RLCD"
    return ds, arm, seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    classic_csv = OUT_DIR / "rlcd_classic_scores.csv"
    pb_csv = OUT_DIR / "rlcd_part_b_scores.csv"

    classic_header = ["set", "features of", "seed", "run", "split", "scorer"] + list(score_mng.COLS)
    pb_header = ["set", "features of", "seed", "run", "split", "method", "r_hat"] + list(pb.COLS)

    classic_rows, pb_rows = [], []
    done_classic, done_pb = set(), set()
    if args.resume and classic_csv.is_file():
        with open(classic_csv, newline="", encoding="utf-8-sig") as f:
            classic_rows = list(csv.reader(f))[1:]
        done_classic = {r[3] for r in classic_rows}
    if args.resume and pb_csv.is_file():
        with open(pb_csv, newline="", encoding="utf-8-sig") as f:
            pb_rows = list(csv.reader(f))[1:]
        done_pb = {r[3] for r in pb_rows}

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[RLCD SCORE] device={dev}", flush=True)
    mods = (ev, ebp, metrics)

    run_dirs = sorted(d for d in RUNS_ROOT.iterdir() if d.is_dir() and (d / "final_features.npz").is_file() and parse_run(d.name) is not None)
    print(f"[RLCD SCORE] Found {len(run_dirs)} completed RLCD runs", flush=True)

    for d in run_dirs:
        rn = d.name
        ds, arm, seed = parse_run(rn)
        fp = d / "final_features.npz"
        t0 = time.time()

        if rn not in done_classic:
            res = score_mng.score_file(mods, fp, (0, 1, 2))
            for (sp, sc_name), vals in sorted(res.items()):
                classic_rows.append([ds, arm, str(seed), rn, sp, sc_name] + [f"{vals[c]:.4f}" for c in score_mng.COLS])
            done_classic.add(rn)
            with open(classic_csv, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerows([classic_header] + classic_rows)

        if rn not in done_pb:
            new_pb = pb.score_one_run(ds, arm, seed, rn, fp, ev, ebp, metrics, dev)
            pb_rows.extend([[str(x) for x in r] for r in new_pb])
            done_pb.add(rn)
            with open(pb_csv, "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerows([pb_header] + pb_rows)

        print(f"  [OK] {rn:34s} ({arm:20s}) done in {time.time()-t0:.1f}s", flush=True)

    print(f"[DONE] classic={len(classic_rows)} rows -> {classic_csv}", flush=True)
    print(f"[DONE] part_b={len(pb_rows)} rows  -> {pb_csv}", flush=True)


if __name__ == "__main__":
    main()
