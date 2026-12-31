"""Automated numerical & IJCAI-27 compliance checker (Phase 5).

Checks:
  1. Independently re-generates ALL active main & supplementary tables from paper_pack_v3 CSVs
     and checks EVERY decimal cell (tolerance = 0.05).
  2. Verifies IJCAI-27 rules:
     - ZERO \scriptsize or \arraystretch < 1 in tables/*.tex
     - Captions strictly BELOW every tabular
     - ZERO float-spacing overrides (\textfloatsep, \floatsep, \intextsep)
     - ZERO PNG images
     - ZERO author name ("TAM VIET" / "TAM VIẾT") anywhere in active .tex files
     - \renewcommand{\thetable}{S\arabic{table}} and \thefigure in supplementary.tex
  3. Extracts ALL remaining % TODO / [TODO] blocks into TODO_CHECKLIST.md
     and ALL prose numbers into number_audit_prose.txt.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import generate_ijcai_tables as gen  # noqa: E402

PAPER = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ijcai27_mng_paper")
TABS = PAPER / "tables"
P3 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v3")
TOL = 0.051
NUM_RE = re.compile(r"(?<![A-Za-z0-9_\\])([+-]?\d+\.\d+)(?![A-Za-z0-9_])")


def extract_tabular_numbers(tex_text: str) -> list[tuple[int, str, float]]:
    in_tab = False
    out = []
    for ln, raw in enumerate(tex_text.splitlines(), 1):
        s = raw.strip()
        if s.startswith("%"):
            continue
        if "\\begin{tabular}" in s:
            in_tab = True
            continue
        if "\\end{tabular}" in s:
            in_tab = False
            continue
        if not in_tab:
            continue
        if "Published" in s or s.startswith(("\\toprule", "\\midrule", "\\bottomrule", "\\cmidrule")):
            continue
        clean = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
        clean = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}\{([^}]*)\}", r"\1", clean)
        clean = clean.replace("$^\\dagger$", "").replace("$\\times$", "x").replace("$-$", "-").replace("$\\pm$", " +- ")
        for m in NUM_RE.finditer(clean):
            if f"{m.group(1)}x" in clean or f"{m.group(1)}$C$" in clean:
                continue
            out.append((ln, s, float(m.group(1))))
    return out


def verify_tables() -> tuple[int, int, list[str]]:
    dfs = gen.load_csvs()
    orig_out = gen.OUT_TAB
    errors = []
    total_nums = 0
    n_tabs = 0
    with tempfile.TemporaryDirectory() as td:
        gen.OUT_TAB = Path(td)
        gen.main()
        gen.OUT_TAB = orig_out
        ref_files = sorted(Path(td).glob("tab*.tex"))
        n_tabs = len(ref_files)
        for rf in ref_files:
            cur = TABS / rf.name
            if not cur.is_file():
                errors.append(f"MISSING table: {rf.name}")
                continue
            r_nums = extract_tabular_numbers(rf.read_text(encoding="utf-8"))
            c_nums = extract_tabular_numbers(cur.read_text(encoding="utf-8"))
            if len(r_nums) != len(c_nums):
                errors.append(f"{rf.name}: count mismatch ({len(c_nums)} vs {len(r_nums)})")
                continue
            for (ln_c, _, vc), (_, _, vr) in zip(c_nums, r_nums):
                total_nums += 1
                if abs(vc - vr) > TOL:
                    errors.append(f"{rf.name}:{ln_c}: {vc} != {vr} (diff={abs(vc-vr):.4f})")
    return n_tabs, total_nums, errors


def check_rules() -> list[str]:
    issues = []
    active_tex = [PAPER / "main.tex", PAPER / "supplementary.tex", *sorted((PAPER / "sections").glob("*.tex")), *sorted(TABS.glob("tab*.tex"))]
    for p in active_tex:
        t = p.read_text(encoding="utf-8")
        if re.search(r"TAM\s*VI", t, re.I):
            issues.append(f"{p.relative_to(PAPER)}: still contains author name 'TAM VIET'")
        if ".png" in t.lower():
            issues.append(f"{p.relative_to(PAPER)}: references PNG image")
    for p in sorted(TABS.glob("tab*.tex")):
        t = p.read_text(encoding="utf-8")
        if "\\scriptsize" in t:
            issues.append(f"{p.name}: contains \\scriptsize")
        if re.search(r"\\arraystretch\}\{0\.", t):
            issues.append(f"{p.name}: contains \\arraystretch < 1")
        if t.find("\\caption") < t.find("\\end{tabular}"):
            issues.append(f"{p.name}: caption before \\end{{tabular}}")
        if "<.001" in t and "$<$.001" not in t:
            issues.append(f"{p.name}: unescaped <.001 (must be $<$.001)")
    for fn in ("main.tex", "supplementary.tex"):
        t = (PAPER / fn).read_text(encoding="utf-8")
        for bad in ("\\textfloatsep", "\\dbltextfloatsep", "\\floatsep", "\\intextsep"):
            if bad in t:
                issues.append(f"{fn}: overrides IJCAI spacing ({bad})")
        if "\\linenumbers" not in t:
            issues.append(f"{fn}: missing \\linenumbers")
    sup_t = (PAPER / "supplementary.tex").read_text(encoding="utf-8")
    if "\\renewcommand{\\thetable}{S\\arabic{table}}" not in sup_t or "\\renewcommand{\\thefigure}{S\\arabic{figure}}" not in sup_t:
        issues.append("supplementary.tex: missing S-prefix table/figure numbering")
    return issues


def dump_todos_and_prose_nums() -> int:
    files = [PAPER / "main.tex", *sorted((PAPER / "sections").glob("*.tex")), *sorted(TABS.glob("tab*.tex")), PAPER / "supplementary.tex"]
    prose_lines = ["# Numbers appearing outside tabular bodies (manual audit list)\n"]
    todo_lines = ["# Danh sach cac cho TODO con trong trong bo LaTeX IJCAI-27\n"]
    n_blocks = 0
    for p in files:
        rel = p.relative_to(PAPER).as_posix()
        lines = p.read_text(encoding="utf-8").splitlines()
        in_tab = False
        for i, line in enumerate(lines, 1):
            if "\\begin{tabular}" in line:
                in_tab = True
            if "\\end{tabular}" in line:
                in_tab = False
                continue
            if not in_tab and p.parent.name != "tables":
                nums = re.findall(r"[+-]?\d+(?:\.\d+)?%?", line)
                if nums and not line.strip().startswith("\\pdf"):
                    prose_lines.append(f"- `{rel}:{i}`: {nums}  |  `{line.strip()[:120]}`")
            if line.lstrip().startswith("% TODO"):
                n_blocks += 1
                todo_lines.append(f"\n### {n_blocks}. `{rel}:{i}`")
                todo_lines.append(f"- {line.strip().lstrip('%').strip()}")
                j = i
                while j < len(lines) and lines[j].lstrip().startswith("%"):
                    todo_lines.append(f"  {lines[j].lstrip().lstrip('%').strip()}")
                    j += 1
            elif "[TODO" in line:
                todo_lines.append(f"- **Visible marker** (`{rel}:{i}`): `{line.strip()[:140]}`")
    (PAPER / "number_audit_prose.txt").write_text("\n".join(prose_lines) + "\n", encoding="utf-8")
    (PAPER / "TODO_CHECKLIST.md").write_text("\n".join(todo_lines) + "\n", encoding="utf-8")
    return n_blocks


def count_pdf_todos(pdf_path: Path) -> int:
    """Count literal 'TODO' occurrences in rendered PDF text via pdftotext."""
    if not pdf_path.is_file():
        return -1
    proc = subprocess.run(
        ["pdftotext", "-enc", "UTF-8", str(pdf_path), "-"],
        capture_output=True,
        check=True,
    )
    txt = proc.stdout.decode("utf-8", errors="ignore")
    return len(re.findall(r"\bTODO\b", txt))


def main():
    ap = argparse.ArgumentParser(description="Verify paper table numbers, IJCAI-27 compliance, and TODO status.")
    ap.add_argument(
        "--require-no-todo",
        action="store_true",
        help="Fail with non-zero exit if literal 'TODO' appears in main.pdf or supplementary.pdf (run after author finishes writing).",
    )
    args = ap.parse_args()

    n_tabs, total_nums, tab_errs = verify_tables()
    rule_errs = check_rules()
    n_blocks = dump_todos_and_prose_nums()
    main_todos = count_pdf_todos(PAPER / "main.pdf")
    supp_todos = count_pdf_todos(PAPER / "supplementary.pdf")

    print(f"Verified {total_nums} decimal table cells across {n_tabs} LaTeX tables (tolerance={TOL:.3f}).")
    print(f"Table number mismatches: {len(tab_errs)}")
    for e in tab_errs:
        print("  [ERR]", e)
    print(f"IJCAI-27 formatting & anonymity rule violations: {len(rule_errs)}")
    for e in rule_errs:
        print("  [RULE]", e)
    print(f"Extracted {n_blocks} '% TODO' blocks -> {PAPER / 'TODO_CHECKLIST.md'}")
    print(f"Extracted prose numbers -> {PAPER / 'number_audit_prose.txt'}")
    print(f"Rendered PDF 'TODO' occurrences: main.pdf={main_todos}, supplementary.pdf={supp_todos}")
    if tab_errs or rule_errs:
        sys.exit(1)
    if args.require_no_todo and (main_todos != 0 or supp_todos != 0):
        print("[FAIL] Final submission check: rendered PDFs still contain 'TODO' markers!")
        sys.exit(2)
    print("ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
