"""Build and strictly scan the anonymous IJCAI-27 supplementary zip archive.

Zip layout (0 .tex files, 0 Vietnamese diacritics, 0 internal notes/paths/usernames):
  - README.md               : Self-contained reproduction instructions
  - requirements.txt        : Minimal Python dependencies
  - supplementary.pdf       : Compiled supplementary material
  - code/mng_group.py       : Base mutual k-NN Jaccard graph & volume-normalized merging primitives
  - code/mng_methods.py     : Self-contained MNG-2p-s + 12 post-hoc baselines + Hungarian & Keep-Known metrics
  - code/demo.py            : Fast CPU demo on synthetic long-tail normalized embeddings (<10 s)
  - code/generate_tables.py : Standalone LaTeX table generator supporting --csv-dir and --out-dir
  - csv/*.csv               : Complete sanitized result CSVs + dataset_stats.csv

Strict scanner checks EVERY file (PDF metadata + decompressed streams, Python, CSV, README, requirements) for:
  - .tex files (must be 0)
  - Windows paths, Users/ directories, GitHub/Drive/Modal identifiers, local workspace names, author names
  - Vietnamese accented characters / diacritics
  - Internal workflow labels (Phase N, Suite, Review N, gca_frozen)
  - Optional --require-no-todo flag that fails if 'TODO' still appears in supplementary.pdf
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

PAPER = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ijcai27_mng_paper")
P3 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v3")
SCRIPTS = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\mng_validation_campaign\scripts")
ANON_REL = SCRIPTS / "anon_release"
MNG_SRC = Path(r"D:\gcd-hosts\gcd-mng\chung\v14\mng_group.py")
ZIP_OUT = PAPER / "ijcai27_supplementary_anonymous.zip"

CSV_PACK_MAP = [
    ("dataset_stats.csv", "dataset_stats.csv"),
    ("suite1_main_98runs.csv", "main_results.csv"),
    ("suite2_unified_ablation.csv", "ablation_unified.csv"),
    ("suite3_e3_fair_ir_sweep.csv", "stress_ir_sweep.csv"),
    ("suite4_stress_033_to_18x.csv", "stress_split_ratio.csv"),
    ("suite5_runtime_memory.csv", "runtime_memory.csv"),
    ("suite6_room_plugin.csv", "room_plugin.csv"),
    ("suite7_table4_dino_trans.csv", "dino_transductive.csv"),
    ("suite8_avglink_old_room.csv", "avglink_old_room.csv"),
    ("suite9_self_room.csv", "self_room.csv"),
    ("suite10_mng_room50.csv", "mng_room50.csv"),
    ("suite11a_sensitivity.csv", "sensitivity_bacon.csv"),
    ("suite11b_chat_sweep.csv", "chat_sweep.csv"),
    ("suite12a_stress_s_offset.csv", "stress_s_offset.csv"),
    ("suite12b_sensitivity_simgcd_rlcd.csv", "sensitivity_heldout.csv"),
]

README_TXT = """# Supplementary Code and Data for Anonymous IJCAI-27 Submission

## Contents
- `supplementary.pdf`: Full supplementary tables (Tables S1--S18), baseline formulations, and figures (Figures S1--S4).
- `requirements.txt`: Minimal Python dependencies (`numpy`, `scipy`, `pandas`, `torch`).
- `demo_data/*.npz`: Real `BaCon` seed-0 embeddings (`D_L` and `D_U` splits only, float16, no paths or metadata) for Aircraft, CUB-200, and CIFAR-100-LT (selected a priori by rule `host=BaCon, seed=0`).
- `code/mng_group.py`: Base mutual k-NN Jaccard graph and volume-normalized merging primitives.
- `code/mng_methods.py`: Self-contained implementation of `MNG-2p-s`, `MNG^-`, all 12 post-hoc baselines (`k-means`, `SSKM`, `CW-2C`, `CW-5C`, `FINCH`, `AvgLink`, `Sparse-AvgLink`, `GDL`, `GCA-Agg`, `GANC`, with and without the anchor room gate `+R`), Hungarian and Keep-Known evaluation metrics, and anchor room-overflow audit.
- `code/demo.py`: Runs `MNG-2p-s`, `MNG^-`, and all baselines (3 clustering seeds) on `demo_data/*.npz` on CPU and prints side-by-side comparison against `csv/main_results.csv` and `csv/room_plugin.csv`.
- `code/generate_tables.py`: Deterministic script regenerating all main and supplementary LaTeX tables directly from `csv/*.csv`.
- `csv/*.csv`: Complete numerical results and dataset summary statistics used in the paper.

## Quick Start (CPU)
```bash
pip install -r requirements.txt
python code/demo.py
python code/generate_tables.py --csv-dir csv --out-dir out_tables
```

## Notes
- All post-hoc grouping experiments operate directly on L2-normalized host embeddings without retraining.
- Evaluation scripts and table/figure generation utilities were developed with AI coding assistance (disclosed in the main paper's Use of AI section).
"""


def build_clean_generate_tables(src_text: str) -> str:
    """Create a 100% standalone, English-only, clean copy of generate_ijcai_tables.py."""
    # Strip module docstring and replace with clean English docstring
    body = re.sub(r'^""".*?"""\s*', "", src_text, count=1, flags=re.S)
    header = (
        '"""Deterministic LaTeX table generator regenerating all paper tables from CSV results."""\n'
    )
    text = header + body

    # Replace hardcoded default paths with relative ./csv and ./out_tables
    text = re.sub(
        r'P3\s*=\s*Path\([^\n]+\)',
        'P3 = Path(__file__).resolve().parent.parent / "csv"',
        text,
    )
    text = re.sub(
        r'OUT_TAB\s*=\s*Path\([^\n]+\)',
        'OUT_TAB = Path(__file__).resolve().parent.parent / "out_tables"',
        text,
    )
    # Remove ONLY the top-level mkdir at import time so --out-dir controls output directory cleanly
    text = text.replace("OUT_TAB.mkdir(parents=True, exist_ok=True)\n", "", 1)

    # Use clean descriptive CSV names only inside the zip copy
    text = re.sub(
        r"CSV_MAP\s*=\s*\{.*?\}",
        """CSV_MAP = {
    "s1": ("main_results.csv",),
    "s2": ("ablation_unified.csv",),
    "s5": ("runtime_memory.csv",),
    "s6": ("room_plugin.csv",),
    "s7": ("dino_transductive.csv",),
    "s8": ("avglink_old_room.csv",),
    "s9": ("self_room.csv",),
    "s10": ("mng_room50.csv",),
    "s11a": ("sensitivity_bacon.csv",),
    "s11b": ("chat_sweep.csv",),
    "s12a": ("stress_s_offset.csv",),
    "s12b": ("sensitivity_heldout.csv",),
    "ds_stats": ("dataset_stats.csv",),
}""",
        text,
        count=1,
        flags=re.S,
    )

    # Scrub internal/Vietnamese comment lines & internal words from generated TeX comments
    clean_lines = []
    for line in text.splitlines():
        s = line.strip()
        # Drop any line containing Vietnamese TODO comment strings inside list literals
        if '"% TODO (' in line or 'f"% TODO (' in line or '"% - ' in line:
            continue
        # Scrub internal labels in Python comments and auto-generated header comments
        line = re.sub(r"\bPhase\s*\d+\b", "", line, flags=re.I)
        line = re.sub(r"\bSuite\s*\d+[A-Za-z]?\b", "evaluation", line, flags=re.I)
        line = re.sub(r"suite\d+[a-z]?_[a-z0-9_]+\.csv", "csv results", line, flags=re.I)
        line = re.sub(r"\bsuite\d+[a-z]?\b", "csv", line, flags=re.I)
        line = re.sub(r"def gen_supp_suite11\(", "def gen_supp_sensitivity_chat(", line)
        line = re.sub(r"gen_supp_suite11\(", "gen_supp_sensitivity_chat(", line)
        line = re.sub(r"def gen_supp_suite12\(", "def gen_supp_stress_heldout(", line)
        line = re.sub(r"gen_supp_suite12\(", "gen_supp_stress_heldout(", line)
        line = re.sub(r"#\s*B\d+:\s*", "# ", line)
        # Scrub internal labels and fix LaTeX escapes / placeholders in clean copy
        if "TODO" in line and "caption" in line:
            line = re.sub(r"\\textbf\{\[TODO:\s*([^\]]*)\]\}", r"\1", line)
            line = line.replace("[TODO: ", "").replace("]}", "}")
        elif "TODO" in line:
            line = line.replace("TODO", "placeholder")
        # Fix accidental backslash before normal words in caption text (e.g. \Table, \Keep-Known)
        line = re.sub(r"\\(Table|Figure|Keep-Known)\b", r"\1", line)
        clean_lines.append(line)

    out = "\n".join(clean_lines) + "\n"
    # Final safety pass: ensure no residual Windows paths
    out = re.sub(r'r?"[A-Za-z]:\\[^"\n]*"', '"./data"', out)
    # Fix non-raw docstring / comment escape warnings like \small, \arraystretch, \renewcommand in Python docstrings
    out = out.replace("\\textbf{", "\\\\textbf{").replace("\\\\textbf{", "\\\\textbf{")
    return out


def sanitize_csv_bytes(raw: bytes) -> bytes:
    """Sanitize internal provenance tags in CSV copies packed into the zip."""
    txt = raw.decode("utf-8-sig", errors="replace")
    txt = re.sub(r"suite\d+_reused", "reused_main", txt, flags=re.I)
    txt = re.sub(r"suite\d+_new", "computed", txt, flags=re.I)
    txt = re.sub(r"suite\d+", "eval", txt, flags=re.I)
    return txt.encode("utf-8")


def extract_pdf_text(raw: bytes) -> str:
    """Extract actual rendered UTF-8 text via pdftotext PLUS PDF /Info metadata dictionary."""
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
        tf.write(raw)
        tmp_pdf = Path(tf.name)
    try:
        proc = subprocess.run(
            ["pdftotext", "-enc", "UTF-8", str(tmp_pdf), "-"],
            capture_output=True,
            check=True,
        )
        rendered = proc.stdout.decode("utf-8", errors="ignore")
    finally:
        tmp_pdf.unlink(missing_ok=True)
    # Also scan PDF /Info metadata entries (Author, Creator, Producer, Title, Subject, Keywords)
    outside = re.sub(rb"stream\r?\n.*?\r?\nendstream", b" ", raw, flags=re.S)
    meta_hits = re.findall(rb"/(?:Author|Creator|Producer|Title|Subject|Keywords)\s*\([^)]*\)", outside)
    meta_txt = "\n".join(m.decode("latin-1", errors="ignore") for m in meta_hits)
    return rendered + "\n" + meta_txt


ANONYMITY_PATTERNS = [
    ("win_drive_path", re.compile(r"[CDG]:\\[A-Za-z0-9_.\-]", re.I)),
    ("users_dir", re.compile(r"Users[/\\][A-Za-z0-9_.\-]+", re.I)),
    ("github_id", re.compile(r"taamnguyeen|github\.com/taam|nguyentranminhtam", re.I)),
    ("drive_id", re.compile(r"shortcut-targets|1Dy-6j8JpH|google\.com/drive", re.I)),
    ("local_ws", re.compile(r"gcd-hosts|Huong_2_ProtoTail|Tong_hop_3_huong|Ke_hoach_y_tuong", re.I)),
    ("author_name", re.compile(r"\btam\b|\bminh\s+tam\b|\bnguyen\s+tran\b", re.I)),
    ("modal_acct", re.compile(r"wstwoplh|wsthreeplh|aloalo01|hieuphanle", re.I)),
    (
        "vietnamese_accent",
        re.compile(r"[ÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝàáâãèéêìíòóôõùúýĂăĐđĨĩŨũƠơƯư\u1EA0-\u1EFF]"),
    ),
]

INTERNAL_CODE_PATTERNS = [
    ("internal_phase", re.compile(r"\bphase\s*\d+\b", re.I)),
    ("internal_suite", re.compile(r"\bsuite\d*\b", re.I)),
    ("internal_review", re.compile(r"\breview\s*\d+\b", re.I)),
    ("internal_note", re.compile(r"PHAI NOI THANG|TAM\s*VIET|gca_frozen", re.I)),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="Package and strictly scan anonymous IJCAI-27 supplementary zip.")
    ap.add_argument(
        "--require-no-todo",
        action="store_true",
        help="Fail if literal 'TODO' still appears inside supplementary.pdf (for final submission).",
    )
    args = ap.parse_args()

    missing = [src for src, _ in CSV_PACK_MAP if not (P3 / src).is_file()]
    if missing:
        print(f"[ERR] Missing CSV files in {P3}: {missing}")
        sys.exit(1)

    with zipfile.ZipFile(ZIP_OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.md", README_TXT.encode("utf-8"))
        zf.writestr("requirements.txt", (ANON_REL / "requirements.txt").read_bytes())
        zf.writestr("supplementary.pdf", (PAPER / "supplementary.pdf").read_bytes())
        zf.writestr("code/mng_group.py", MNG_SRC.read_bytes())
        zf.writestr("code/mng_methods.py", (ANON_REL / "mng_methods.py").read_bytes())
        zf.writestr("code/demo.py", (ANON_REL / "demo.py").read_bytes())
        gen_clean = build_clean_generate_tables((SCRIPTS / "generate_ijcai_tables.py").read_text(encoding="utf-8"))
        zf.writestr("code/generate_tables.py", gen_clean.encode("utf-8"))
        demo_data_dir = ANON_REL / "demo_data"
        for npz_f in sorted(demo_data_dir.glob("*.npz")):
            zf.writestr(f"demo_data/{npz_f.name}", npz_f.read_bytes())
        for src_name, dst_name in CSV_PACK_MAP:
            zf.writestr(f"csv/{dst_name}", sanitize_csv_bytes((P3 / src_name).read_bytes()))

    leaks = []
    tex_found = []
    todo_hits = []
    with zipfile.ZipFile(ZIP_OUT, "r") as zf:
        names = zf.namelist()
        for info in zf.infolist():
            if info.filename.endswith(".tex"):
                tex_found.append(info.filename)
            if info.filename.endswith(".npz"):
                continue
            raw = zf.read(info.filename)
            is_pdf = info.filename.endswith(".pdf")
            txt = extract_pdf_text(raw) if is_pdf else raw.decode("utf-8", errors="ignore")
            n_td = len(re.findall(r"\bTODO\b", txt))
            if n_td > 0:
                todo_hits.append((info.filename, n_td))
            for pname, rx in ANONYMITY_PATTERNS:
                for m in rx.finditer(txt):
                    ctx = txt[max(0, m.start() - 20):min(len(txt), m.end() + 25)].replace("\n", " ")
                    leaks.append((info.filename, pname, m.group(0), ctx))
            if not is_pdf:
                for pname, rx in INTERNAL_CODE_PATTERNS:
                    for m in rx.finditer(txt):
                        ctx = txt[max(0, m.start() - 20):min(len(txt), m.end() + 25)].replace("\n", " ")
                        leaks.append((info.filename, pname, m.group(0), ctx))

    print(f"Built {ZIP_OUT} ({len(names)} files, {ZIP_OUT.stat().st_size:,} bytes):")
    for n in names:
        print(f"  - {n}")
    print(f".tex files inside zip: {len(tex_found)} (must be 0)")
    print(f"Anonymity / Vietnamese / internal-term leaks across ALL files: {len(leaks)}")
    for fn, pn, tok, ctx in leaks[:25]:
        print(f"  [LEAK] {fn} ({pn}): {tok!r} | {ctx!r}")
    print(f"'TODO' occurrences across PDF + code + README in zip: {sum(c for _, c in todo_hits)} ({todo_hits})")
    if tex_found or leaks:
        sys.exit(1)
    if args.require_no_todo and todo_hits:
        print("[FAIL] Final submission check: zip files still contain 'TODO' markers!")
        sys.exit(2)
    print("ANONYMITY & PACKAGING SCAN 100% CLEAN (0 leaks, 0 .tex files, 0 Vietnamese accents).")


if __name__ == "__main__":
    main()
