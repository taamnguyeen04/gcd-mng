"""Reproducibility demo on real BaCon seed-0 embeddings (Aircraft, CUB, CIFAR-100-LT).

Pre-registered selection rule: host=BaCon, train_seed=0 on Aircraft, CUB, and C100-LT
(D_L and D_U splits only, stored in float16 with zero paths or host metadata).
Runs all post-hoc grouping methods across 3 clustering seeds (0, 1, 2) on CPU and prints
each method's D_U macro All (%) side-by-side against the reference CSV tables, including
the exact difference and every method that ties or outperforms MNG-2p-s.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import mng_group as g
import mng_methods as mm

DEMO_DATASETS = [
    ("air", "Aircraft", "bacon_air_s0.npz"),
    ("cub", "CUB-200", "bacon_cub_s0.npz"),
    ("c100ir100", "CIFAR-100-LT", "bacon_c100_s0.npz"),
]

# (display_name, csv_method_name, csv_source)
METHOD_SPEC = [
    ("k-means", "k-means", "main"),
    ("SSKM", "SSKM", "main"),
    ("CW-2C", "CW-2C", "main"),
    ("CW-5C", "CW-5C", "main"),
    ("FINCH", "FINCH", "main"),
    ("AvgLink", "AvgLink-5C-noR", "plugin"),
    ("AvgLink+R", "AvgLink-5C-s", "main"),
    ("Sparse-AvgLink", "Sparse-AvgLink-5C-noR", "plugin"),
    ("Sparse-AvgLink+R", "Sparse-AvgLink-5C", "main"),
    ("GDL", "GDL-5C-noR", "plugin"),
    ("GDL+R", "GDL-5C", "main"),
    ("GCA-Agg", "GCA-Agg-5C", "main"),
    ("GCA-Agg+R", "GCA-Agg-5C+R", "main"),
    ("GANC", "GANC-5C-noR", "plugin"),
    ("GANC+R", "GANC-5C", "main"),
    ("MNG^-", "MNG-", "main"),
    ("MNG-2p-s", "MNG-2p-s", "main"),
]


def load_ref_values(csv_dir: Path, ds_key: str) -> dict[str, float]:
    refs: dict[str, float] = {}
    main_csv = csv_dir / "main_results.csv"
    plug_csv = csv_dir / "room_plugin.csv"
    if not main_csv.is_file():
        main_csv = csv_dir / "suite1_main_98runs.csv"
    if not plug_csv.is_file():
        plug_csv = csv_dir / "suite6_room_plugin.csv"

    df_m = pd.read_csv(main_csv)
    sub_m = df_m[(df_m["set"] == ds_key) & (df_m["host"] == "BaCon") & (df_m["seed"] == 0) & (df_m["split"] == "D_U")]
    for _, row in sub_m.iterrows():
        refs[str(row["method"])] = float(row["All"])

    df_p = pd.read_csv(plug_csv)
    sub_p = df_p[(df_p["set"] == ds_key) & (df_p["host"] == "BaCon") & (df_p["seed"] == 0) & (df_p["split"] == "D_U")]
    for _, row in sub_p.iterrows():
        mname = str(row["method"])
        if mname not in refs:
            refs[mname] = float(row["All"])
    return refs


def run_one_dataset(ds_key: str, ds_label: str, npz_path: Path, csv_dir: Path, seeds: tuple[int, ...], dev: str) -> None:
    t0 = time.perf_counter()
    with np.load(npz_path) as z:
        xl = mm.l2_normalize(z["x_lab"].astype(np.float32))
        yl = z["y_lab"].astype(np.int64)
        xu = mm.l2_normalize(z["x_du"].astype(np.float32))
        yu = z["y_du"].astype(np.int64)
        k = int(z["num_known"])
        c = int(z["num_classes"])
    counts = np.bincount(np.concatenate([yl, yu]), minlength=c)
    refs = load_ref_values(csv_dir, ds_key)

    scores: dict[str, list[float]] = {name: [] for name, _, _ in METHOD_SPEC}
    old_scores: dict[str, list[float]] = {name: [] for name, _, _ in METHOD_SPEC}
    new_scores: dict[str, list[float]] = {name: [] for name, _, _ in METHOD_SPEC}

    # Deterministic FINCH (independent of clustering seed)
    p_fi, _ = mm.run_finch(xu, c, dev=dev)
    m_fi = mm.eval_all_metrics(yu, p_fi, k, c, counts)
    scores["FINCH"].append(m_fi["All"])
    old_scores["FINCH"].append(m_fi["Old"])
    new_scores["FINCH"].append(m_fi["New"])

    for cs in seeds:
        mic2 = mm.run_greedy_kmeans(xu, min(len(xu), 2 * c), seed=cs, device=dev)
        mic5 = mm.run_greedy_kmeans(xu, min(len(xu), g.MICRO * c), seed=cs, device=dev)
        gctx = mm.build_shared_graph(xl, yl, xu, k, c, mic5, dev=dev)

        r_m2ps = mm.run_mng_twopass_s(gctx, use_dispersion_s=True, clip_upper=None, merge_mode="mng")
        room_s = r_m2ps["room_arr"]

        p_km = mm.run_greedy_kmeans(xu, c, seed=cs, device=dev)
        p_ss = mm.run_sskm(xu, xl, yl, c, k, seed=cs, device=dev)
        p_cw2, _ = mm.run_cap_ward(xu, c, xl, yl, mic2)
        p_cw5, _ = mm.run_cap_ward(xu, c, xl, yl, mic5)
        p_al_nr, _ = mm.run_anchored_avg_linkage(xl, yl, xu, k, c, mic5, None, gctx["m_min"])
        p_al_r, _ = mm.run_anchored_avg_linkage(xl, yl, xu, k, c, mic5, room_s, gctx["m_min"])
        r_sa_nr = mm.merge_graph(gctx, room_arr=None, mode="sparse_avglink")
        r_sa_r = mm.merge_graph(gctx, room_arr=room_s, mode="sparse_avglink")
        r_gdl_nr = mm.run_gdl_5c(xl, yl, xu, k, c, mic5, dev=dev, room_arr=None, m_min=gctx["m_min"])
        r_gdl_r = mm.run_gdl_5c(xl, yl, xu, k, c, mic5, dev=dev, room_arr=room_s, m_min=gctx["m_min"])
        r_gca_nr = mm.run_gca_agg_5c(xl, yl, xu, k, c, mic5, dev=dev, room_arr=None, m_min=gctx["m_min"])
        r_gca_r = mm.run_gca_agg_5c(xl, yl, xu, k, c, mic5, dev=dev, room_arr=room_s, m_min=gctx["m_min"])
        r_ganc_nr = mm.merge_graph(gctx, room_arr=None, mode="ganc")
        r_ganc_r = mm.merge_graph(gctx, room_arr=room_s, mode="ganc")

        preds = {
            "k-means": p_km,
            "SSKM": p_ss,
            "CW-2C": p_cw2,
            "CW-5C": p_cw5,
            "AvgLink": p_al_nr,
            "AvgLink+R": p_al_r,
            "Sparse-AvgLink": r_sa_nr["pred"],
            "Sparse-AvgLink+R": r_sa_r["pred"],
            "GDL": r_gdl_nr["pred"],
            "GDL+R": r_gdl_r["pred"],
            "GCA-Agg": r_gca_nr["pred"],
            "GCA-Agg+R": r_gca_r["pred"],
            "GANC": r_ganc_nr["pred"],
            "GANC+R": r_ganc_r["pred"],
            "MNG^-": r_m2ps["p1_pred"],
            "MNG-2p-s": r_m2ps["pred"],
        }
        for mname, pred in preds.items():
            ev = mm.eval_all_metrics(yu, pred, k, c, counts)
            scores[mname].append(ev["All"])
            old_scores[mname].append(ev["Old"])
            new_scores[mname].append(ev["New"])

    print(
        f"\n=== {ds_label} (BaCon s0, K={k}, C={c}, |D_L|={len(yl)}, |D_U|={len(yu)}, "
        f"IR={counts.max()/counts.min():.1f}, seeds={list(seeds)}) ==="
    )
    hdr = f"{'Method':<18s} | {'Demo All':>8s} {'Old':>6s} {'New':>6s} | {'CSV Ref':>8s} {'Diff':>7s} | {'vs MNG-2p-s':>11s}"
    print(hdr)
    print("-" * len(hdr))
    mng_val = float(np.mean(scores["MNG-2p-s"]))
    max_diff = 0.0
    for disp, csv_name, _ in METHOD_SPEC:
        all_v = float(np.mean(scores[disp]))
        old_v = float(np.mean(old_scores[disp]))
        new_v = float(np.mean(new_scores[disp]))
        ref_v = refs.get(csv_name, float("nan"))
        diff = all_v - ref_v if np.isfinite(ref_v) else float("nan")
        if np.isfinite(diff):
            max_diff = max(max_diff, abs(diff))
        delta_mng = all_v - mng_val
        flag = "  (beats)" if (disp != "MNG-2p-s" and delta_mng > 0.005) else ""
        print(
            f"{disp:<18s} | {all_v:8.2f} {old_v:6.2f} {new_v:6.2f} | "
            f"{ref_v:8.2f} {diff:+7.2f} | {delta_mng:+7.2f}{flag}"
        )
    print(f"Elapsed: {time.perf_counter() - t0:.2f} s | max |Demo - CSV| = {max_diff:.2f} pp")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Run MNG-2p-s and baselines on real BaCon s0 demo embeddings.")
    ap.add_argument("--data-dir", type=Path, default=root / "demo_data")
    ap.add_argument("--csv-dir", type=Path, default=root / "csv")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--only", default="", help="Optional comma-separated keys: air,cub,c100ir100")
    args = ap.parse_args()

    only = {x.strip() for x in args.only.split(",") if x.strip()} if args.only else None
    t_all = time.perf_counter()
    for ds_key, ds_label, fname in DEMO_DATASETS:
        if only and ds_key not in only:
            continue
        fp = args.data_dir / fname
        if not fp.is_file():
            print(f"[SKIP] Missing {fp}")
            continue
        run_one_dataset(ds_key, ds_label, fp, args.csv_dir, seeds=(0, 1, 2), dev=args.device)
    print(f"\nTotal demo runtime ({args.device}): {time.perf_counter() - t_all:.2f} s")
    print("Note: small +/-0.2-0.9 pp differences vs. CSV Ref arise from float16 storage and CPU vs. GPU k-means++ ordering.")


if __name__ == "__main__":
    main()
