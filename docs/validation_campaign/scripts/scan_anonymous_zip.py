"""Build & strictly scan anonymous IJCAI-27 supplementary zip (text + PDF metadata + decompressed PDF text).
Usage: python scan_anonymous_zip.py
"""
from __future__ import annotations

import re
import sys
import zipfile
import zlib
from pathlib import Path

PAPER = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ijcai27_mng_paper")
ZIP_OUT = PAPER / "ijcai27_supplementary_anonymous.zip"

SUPP_FILES = [
    "supplementary.pdf", "supplementary.tex", "ijcai27.sty",
    *[f"tables/{p.name}" for p in sorted((PAPER / "tables").glob("tabS*.tex"))],
    "figures/figS1_per_pool_ir_and_ratio.pdf",
    "figures/figS2_volume_mechanism.pdf",
    "figures/figS3_training_trajectories.pdf",
    "figures/fig1_rank_size_teaser.pdf",
    "figures/fig2_hyperparam_sensitivity.pdf",
    "figures/fig3_unknown_c.pdf",
    "figures/shapley_mng_main_D_U.pdf",
    "figures/fig6_qualitative_tsne.pdf",
    "figures/fig7_qualitative_cub_failure.pdf",
]

PATTERNS = [
    ("win_path", re.compile(r"[A-Za-z]:\\[A-Za-z0-9_.\-]", re.I)),
    ("users_dir", re.compile(r"Users[/\\][A-Za-z0-9_.\-]+", re.I)),
    ("github_id", re.compile(r"taamnguyeen|github\.com/taam", re.I)),
    ("drive_id", re.compile(r"shortcut-targets|1Dy-6j8JpH|google\.com/drive", re.I)),
    ("gcd_hosts", re.compile(r"gcd-hosts|Huong_2_ProtoTail|Tong_hop_3_huong", re.I)),
    ("author_tam", re.compile(r"\btam\b", re.I)),
]


def extract_pdf_readable_text(raw: bytes) -> str:
    """Extract ASCII metadata + decompressed FlateDecode streams from PDF bytes."""
    chunks = [raw.decode("latin-1", errors="ignore")]
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        try:
            dec = zlib.decompress(m.group(1))
            chunks.append(dec.decode("latin-1", errors="ignore"))
        except Exception:
            pass
    return "\n".join(chunks)


def main():
    with zipfile.ZipFile(ZIP_OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in SUPP_FILES:
            zf.write(PAPER / rel, arcname=rel)

    real_leaks = []
    placeholder_hits = 0
    with zipfile.ZipFile(ZIP_OUT, "r") as zf:
        for info in zf.infolist():
            raw = zf.read(info.filename)
            text = extract_pdf_readable_text(raw) if info.filename.endswith(".pdf") else raw.decode("utf-8", errors="ignore")
            for pname, rx in PATTERNS:
                for m in rx.finditer(text):
                    ctx = text[max(0, m.start() - 20):min(len(text), m.end() + 25)].replace("\n", " ")
                    if pname == "author_tam" and ("TAM VIET" in ctx or "TAM VI" in ctx):
                        placeholder_hits += 1
                        continue
                    if pname == "win_path" and info.filename.endswith(".pdf"):
                        # Skip non-printable binary noise outside ASCII printable range
                        if not all(32 <= ord(c) <= 126 for c in m.group(0)):
                            continue
                        # Skip standard PDF operator/compressed noise unless drive letter C/D/G
                        if m.group(0)[0].upper() not in ("C", "D", "G"):
                            continue
                    real_leaks.append((info.filename, pname, m.group(0), ctx))

    print(f"Built {ZIP_OUT} ({len(SUPP_FILES)} files, {ZIP_OUT.stat().st_size:,} bytes)")
    print(f"Real anonymity leaks (paths, GitHub, Drive, username, non-placeholder 'tam'): {len(real_leaks)}")
    for fn, pn, tok, ctx in real_leaks[:20]:
        print(f"  [LEAK] {fn} ({pn}): {tok!r} | {ctx!r}")
    print(f"Intentional [TAM VIET] / % TAM VIET placeholder hits (replace before Jan 12 final upload): {placeholder_hits}")
    if real_leaks:
        sys.exit(1)
    print("ANONYMITY SCAN CLEAN (0 real leaks).")


if __name__ == "__main__":
    main()
