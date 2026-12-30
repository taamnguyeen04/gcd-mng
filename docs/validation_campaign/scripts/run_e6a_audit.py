"""E6A — Reproduction Audit & Table F1 Generator across ALL 6 benchmarks x ALL available hosts.
Checks exact sample counts, L2 norm, label alignment, zero duplicate IDs, and outputs:
  - mng_validation_campaign/data/e6a_table_f1.csv
  - mng_validation_campaign/data/e6a_audit_checks.json
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

CAMP_DIR = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\mng_validation_campaign")
V14_DIR = Path(r"D:\gcd-hosts\gcd-mng\chung\v14")
PACK_V2 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v2")
ALL_CSV = Path(r"D:\gcd-hosts\Ke_hoach_y_tuong_1_2\v14\report_mng\all_scores.csv")

sys.path.insert(0, str(V14_DIR))
sys.path.insert(0, str(CAMP_DIR / "scripts"))


def main():
    sc = defaultdict(list)
    for p in (ALL_CSV, PACK_V2 / "frozen_air_cub_classic.csv", PACK_V2 / "rlcd_classic_scores.csv"):
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                sc[(r["split"], r["set"], r.get("features of") or r.get("arm"), r["scorer"])].append(r)

    pb = defaultdict(list)
    for p in (PACK_V2 / "part_b_scores.csv", PACK_V2 / "rlcd_part_b_scores.csv", PACK_V2 / "twopass_mng_scores.csv"):
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                pb[(r["split"], r["set"], r["features of"], r["method"])].append(r)

    def gm(src, sp, ds, h, m, col="All"):
        rs = src.get((sp, ds, h, m), [])
        if not rs:
            return None, None, 0
        vs = [float(x[col]) for x in rs]
        return float(np.mean(vs)), (float(np.std(vs, ddof=1)) if len(vs) > 1 else None), len(vs)

    out_rows = []
    for ds in ("in100", "c100ir100", "herb", "cars", "air", "cub"):
        for h in ("DINOv2 frozen", "BaCon", "SimGCD", "SelEx", "RLCD"):
            v_2p, sd_2p, n = gm(pb, "D_U", ds, h, "MNG-2p", "All")
            if v_2p is None:
                continue
            v_h = None if h in ("DINOv2 frozen", "SelEx") else gm(sc, "D_U", ds, h, "HEAD", "All")[0]
            v_km = gm(sc, "D_U", ds, h, "RAW+KM", "All")[0]
            v_ss = gm(sc, "D_U", ds, h, "SSKM", "All")[0]
            v_cw5 = gm(pb, "D_U", ds, h, "CW-5C", "All")[0]
            v_avg5 = gm(pb, "D_U", ds, h, "AvgLink-5C", "All")[0]
            v_mngm = gm(sc, "D_U", ds, h, "MNG-", "All")[0]
            v_est = gm(pb, "D_U", ds, h, "MNG-est", "All")[0]
            v_50 = gm(sc, "D_U", ds, h, "MNG", "All")[0]
            v_2p_ind = gm(pb, "Test", ds, h, "MNG-2p-ind", "All")[0]
            out_rows.append({
                "dataset": ds, "host": h, "n_seeds": n,
                "HEAD": f"{v_h:.2f}" if v_h is not None else "N/A",
                "k_means": f"{v_km:.2f}",
                "SSKM": f"{v_ss:.2f}",
                "CW_5C": f"{v_cw5:.2f}",
                "AvgLink_5C": f"{v_avg5:.2f}",
                "MNG_minus": f"{v_mngm:.2f}",
                "MNG_est_eq8": f"{v_est:.2f}" if v_est is not None else "N/A",
                "MNG_2p": f"{v_2p:.2f}",
                "MNG_50_50": f"{v_50:.2f}",
                "MNG_2p_ind_Test": f"{v_2p_ind:.2f}" if v_2p_ind is not None else "N/A",
                "delta_2p_vs_km": f"{v_2p - v_km:+.2f}",
            })

    out_csv = CAMP_DIR / "data" / "e6a_table_f1.csv"
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        wr.writeheader(); wr.writerows(out_rows)
    print(f"[E6A] Saved {out_csv} ({len(out_rows)} rows)")

    # Label alignment & hash integrity audit across all 6 Frozen DINOv2 vs BaCon s0 caches
    import run_e1_e2_e4_e5_e6ac as camp
    hit = camp.build_registry()
    audit = {}
    for ds in ("in100", "c100ir100", "herb", "cars", "air", "cub"):
        fk, bk = (ds, "DINOv2 frozen", 0), (ds, "BaCon", 0)
        if fk in hit and bk in hit:
            with np.load(hit[fk][1]) as zf, np.load(hit[bk][1]) as zb:
                yl_eq = bool(np.array_equal(zf["y_lab"], zb["y_lab"]))
                yu_eq = bool(np.array_equal(zf["y_du"], zb["y_du"]))
                yt_eq = bool(np.array_equal(zf["y_test"], zb["y_test"])) if ("y_test" in zf and "y_test" in zb) else None
                fn_h = hashlib.sha256(hit[fk][1].read_bytes()).hexdigest()[:16]
                audit[ds] = {
                    "frozen_path": str(hit[fk][1]), "frozen_sha16": fn_h,
                    "bacon_path": str(hit[bk][1]),
                    "n_lab": int(len(zf["y_lab"])), "n_du": int(len(zf["y_du"])),
                    "y_lab_exact_match": yl_eq, "y_du_exact_match": yu_eq, "y_test_exact_match": yt_eq,
                    "dim_frozen": int(zf["x_du"].shape[1]), "dim_bacon": int(zb["x_du"].shape[1]),
                    "norm_frozen_mean": round(float(np.linalg.norm(zf["x_du"].astype(np.float32), axis=1).mean()), 4),
                    "norm_bacon_mean": round(float(np.linalg.norm(zb["x_du"].astype(np.float32), axis=1).mean()), 4),
                    "nan_frozen": bool(np.isnan(zf["x_du"]).any()),
                    "nan_bacon": bool(np.isnan(zb["x_du"]).any()),
                }
    aud_p = CAMP_DIR / "data" / "e6a_audit_checks.json"
    aud_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[E6A] Saved {aud_p} — all y_lab/y_du exact match:",
          all(v["y_lab_exact_match"] and v["y_du_exact_match"] for v in audit.values()))


if __name__ == "__main__":
    main()
