"""Generate manifest.json with SHA-256 checksums, sizes, row counts, and repo revision."""
import hashlib
import json
import subprocess
import time
from pathlib import Path

CAMP = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\mng_validation_campaign")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def nrows(p: Path):
    if p.suffix.lower() == ".csv":
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            return max(0, sum(1 for _ in f) - 1)
    return None


def main():
    git_rev = subprocess.check_output(
        ["git", "-C", r"D:\gcd-hosts\gcd-mng", "rev-parse", "--short", "HEAD"], text=True
    ).strip()
    files = []
    for sub in ("data", "figures"):
        for p in sorted((CAMP / sub).glob("*")):
            if p.is_file():
                files.append({
                    "path": str(p.relative_to(CAMP)).replace("\\", "/"),
                    "bytes": p.stat().st_size,
                    "rows": nrows(p),
                    "sha256": sha256(p),
                })
    for name in ("tables.md", "claim_evidence_matrix.md", "paper_revision_notes.md", "README.md"):
        p = CAMP / name
        if p.is_file():
            files.append({
                "path": name,
                "bytes": p.stat().st_size,
                "rows": None,
                "sha256": sha256(p),
            })
    e6b_dir = CAMP / "e6b_runs"
    e6b_dirs = sorted(
        d.name for d in e6b_dir.iterdir() if d.is_dir() and (d / "summary.json").is_file()
    ) if e6b_dir.is_dir() else []
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "gcd_mng_git_commit": git_rev,
        "merge_logs_count": len(list((CAMP / "merge_logs").glob("*.gz"))),
        "e6b_fetched_complete_runs": e6b_dirs,
        "e6b_fetched_count": len(e6b_dirs),
        "files": files,
    }
    out = CAMP / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out}: {len(files)} files, {len(e6b_dirs)} fetched E6B runs, git={git_rev}")


if __name__ == "__main__":
    main()
