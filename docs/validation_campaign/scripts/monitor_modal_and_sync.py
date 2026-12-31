"""Lightweight overnight Modal monitor & progress dashboard generator.
Checks all active Modal profiles (NEVER wstwoplh13), records spend/remaining credit,
active apps, latest epochs, errors/preemptions, and writes PROGRESS_LIVE.md to BOTH:
  - mng_validation_campaign/PROGRESS_LIVE.md
  - Google Drive GCD/mng/PROGRESS_LIVE.md
Prints clear LOW_CREDIT / ERR / DONE alerts so the scheduled watchdog acts immediately.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PY = r"D:\gcd-hosts\venv-hosts\Scripts\python.exe"
CAMP_DIR = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\mng_validation_campaign")
DRIVE_MNG = Path(r"G:\.shortcut-targets-by-id\1Dy-6j8JpH_FBhI1QHFHX8b2JkOSXBB2k\GCD\mng")

# (profile, volume, prefix, expected_runs)
TARGETS = [
    ("tam05", "rlcd-outputs", "rlcd_modal", ["rlcd_herb_s0_200ep_dinov2"]),
    ("tam05", "e6b-traj-outputs", "e6b_modal", ["e6b_herb_s0_bacon"]),
    ("hieuphanle04-one", "rlcd-outputs", "rlcd_modal", ["rlcd_herb_s1_200ep_dinov2"]),
    ("tam03", "rlcd-outputs", "rlcd_modal", ["rlcd_herb_s2_200ep_dinov2"]),
    ("aloalo01", "rlcd-outputs", "rlcd_modal", [
        "rlcd_in100_s0_200ep_dino1_dlr", "rlcd_in100_s1_200ep_dino1_dlr", "rlcd_in100_s2_200ep_dino1_dlr"
    ]),
    ("aloalo01", "e6b-traj-outputs", "e6b_modal", [
        f"e6b_cars_s{s}_{h}" for s in (0, 1, 2) for h in ("bacon", "simgcd")
    ] + ["e6b_in100_s2_bacon"] + [
        f"e6b_cub_s{s}_{h}" for s in (1, 2) for h in ("bacon", "simgcd")
    ]),
    ("tam01", "e6b-traj-outputs", "e6b_modal", [
        "e6b_in100_s0_bacon", "e6b_in100_s0_simgcd", "e6b_in100_s1_bacon", "e6b_in100_s1_simgcd"
    ]),
    ("cyclegan", "e6b-traj-outputs", "e6b_modal", [
        "e6b_in100_s2_simgcd"
    ]),
    ("wsthreeplh10", "e6b-traj-outputs", "e6b_modal", [
        "e6b_herb_s0_simgcd", "e6b_cub_s0_simgcd", "e6b_cub_s0_bacon"
    ]),
    ("nguyentranminhtam04", "e6b-traj-outputs", "e6b_modal", [
        f"e6b_c100_s{s}_{h}" for s in (0, 1, 2) for h in ("bacon", "simgcd")
    ]),
]


def _run_modal(profile: str, args: list[str], timeout: int = 25):
    env = {**os.environ, "MODAL_PROFILE": profile, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([PY, "-m", "modal", *args], env=env, capture_output=True, text=True, timeout=timeout)


def check_profile_balance(profile: str):
    spent = None
    try:
        rb = _run_modal(profile, ["billing", "report", "--for", "this month", "--json"], 25)
        if rb.returncode == 0 and rb.stdout.strip():
            spent = sum(float(x.get("Cost") or x.get("cost") or 0.0) for x in json.loads(rb.stdout))
    except Exception:
        pass
    apps = []
    try:
        ra = _run_modal(profile, ["app", "list"], 20)
        if ra.returncode == 0:
            for ln in ra.stdout.splitlines():
                if any(k in ln for k in ("mng-rlcd", "mng-e6b")) and ("ephemeral" in ln or "deployed" in ln):
                    parts = [z.strip() for z in ln.split("│") if z.strip()]
                    if len(parts) >= 4:
                        apps.append(f"{parts[1][:11]}({parts[3]}t)")
    except Exception:
        pass
    return profile, spent, (30.0 - spent if spent is not None else None), apps


def check_target(t):
    prof, vol, prefix, runs = t
    done, inprog, details = [], [], []
    tmp_dir = Path(r"C:\Users\tam\AppData\Local\Temp\modal_mon")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for rn in runs:
        try:
            rl = _run_modal(prof, ["volume", "ls", vol, f"/{prefix}/{rn}"], 18)
            txt = rl.stdout
            has_sum = "summary.json" in txt
            has_ckpt = "last.pt" in txt
            has_log = "run.log" in txt
            if has_sum:
                done.append(rn)
                details.append(f"`{rn}`: **DONE**")
            elif has_log or has_ckpt:
                inprog.append(rn)
                ep_str = "running"
                err_flag = ""
                if has_log:
                    lp = tmp_dir / f"{prof}_{rn}.log"
                    rg = _run_modal(prof, ["volume", "get", vol, f"{prefix}/{rn}/run.log", str(lp), "--force"], 18)
                    if rg.returncode == 0 and lp.is_file():
                        lines = [x.strip() for x in lp.read_text(encoding="utf-8", errors="ignore").splitlines() if x.strip()]
                        ep_ls = [x for x in lines if re.search(r"\[EP \d+|^\s*ep \d+/\d+|\[DONE\]|Traceback|BUDGET STOP|Error:", x)]
                        if ep_ls:
                            ep_str = ep_ls[-1][:68]
                        if any("Traceback" in x or "BUDGET STOP" in x for x in lines[-15:]):
                            err_flag = " ⚠️ERR"
                details.append(f"`{rn}`: {ep_str}{' (ckpt✓)' if has_ckpt else ''}{err_flag}")
            else:
                details.append(f"`{rn}`: queued")
        except Exception as e:
            details.append(f"`{rn}`: check_err({str(e)[:25]})")
    return prof, vol, done, inprog, details


def main():
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    profs = sorted({t[0] for t in TARGETS})
    with ThreadPoolExecutor(max_workers=6) as ex:
        bal_res = dict((p, (sp, rem, apps)) for p, sp, rem, apps in ex.map(check_profile_balance, profs))
    with ThreadPoolExecutor(max_workers=5) as ex:
        tgt_res = list(ex.map(check_target, TARGETS))

    alerts = []
    md = [
        f"# Tiến độ chạy qua đêm — MNG Validation Campaign (`NCD_GCD (2).docx`)",
        f"- **Cập nhật lần cuối:** `{ts}` (GMT+7)",
        "",
        "## 1. Số dư & trạng thái các tài khoản Modal",
        "| Profile | Đã tiêu | Còn lại ($30) | Active apps | Cảnh báo |",
        "|---|---:|---:|---|---|",
    ]
    for p in profs:
        sp, rem, apps = bal_res[p]
        sp_s = f"${sp:.2f}" if sp is not None else "ERR"
        rm_s = f"${rem:.2f}" if rem is not None else "ERR"
        warn = ""
        if rem is not None and rem < 2.50 and apps:
            warn = "🔴 LOW CREDIT"
            alerts.append(f"LOW_CREDIT {p}: ${rem:.2f} left while running {apps}")
        elif rem is not None and rem < 4.00 and apps:
            warn = "🟡 Watch"
        md.append(f"| `{p}` | {sp_s} | **{rm_s}** | {', '.join(apps) if apps else '—'} | {warn} |")

    md += ["", "## 2. Chi tiết từng batch đang chạy trên Modal"]
    tot_done = tot_all = 0
    for prof, vol, done, inprog, details in tgt_res:
        tot_done += len(done)
        tot_all += len(details)
        md.append(f"\n### `{prof}` (`{vol}`) — {len(done)}/{len(details)} xong")
        for d in details:
            md.append(f"- {d}")
            if "⚠️ERR" in d:
                alerts.append(f"ERR {prof}: {d}")
    md.insert(2, f"- **Tổng tiến độ Modal:** **{tot_done}/{tot_all}** lượt đã xong")

    # Local campaign CSV inventory
    md += ["", "## 3. Kết quả kiểm chứng trên máy local (`mng_validation_campaign/data/`)"]
    dd = CAMP_DIR / "data"
    if dd.is_dir():
        for f in sorted(dd.iterdir()):
            if f.suffix in (".csv", ".json"):
                md.append(f"- `{f.name}` ({f.stat().st_size / 1024:.1f} KB)")
    ml = CAMP_DIR / "merge_logs"
    if ml.is_dir():
        md.append(f"- `merge_logs/`: {len(list(ml.glob('*.csv.gz')))} file nén")

    # Active alerts section
    md += ["", "## 4. Cảnh báo"]
    if alerts:
        for a in alerts:
            md.append(f"- {a}")
    else:
        md.append("- Không có cảnh báo lỗi hay sắp hết tiền.")

    text = "\n".join(md) + "\n"
    out_local = CAMP_DIR / "PROGRESS_LIVE.md"
    out_local.write_text(text, encoding="utf-8")
    if DRIVE_MNG.is_dir():
        shutil.copy2(out_local, DRIVE_MNG / "PROGRESS_LIVE.md")
    print(f"[MONITOR {ts}] Modal {tot_done}/{tot_all} done | Alerts={len(alerts)}")
    for a in alerts:
        print("  ALERT:", a)


if __name__ == "__main__":
    main()
