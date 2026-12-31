"""Automated numerical verification for IJCAI-27 MNG submission (tables/*.tex vs paper_pack_v3 CSVs).

Checks:
  1. Parses EVERY numeric cell in main tables (tab1..tab5) and supplementary tables (tabS1..tabS10),
     independently recomputes the ground-truth value from paper_pack_v3/*.csv, and FAILS if ANY
     discrepancy exceeds TOL = 0.05 (handling 1-decimal & 2-decimal rounding cleanly).
  2. Verifies IJCAI-27 formatting compliance:
     - ZERO \scriptsize in tables/*.tex
     - ZERO \arraystretch < 1 in tables/*.tex
     - ZERO float-spacing overrides (\textfloatsep, \floatsep, \intextsep) in main.tex / supplementary.tex
     - ZERO PNG images included in main.tex or supplementary.tex
  3. Extracts EVERY number occurring in main.tex, sections/*.tex, and supplementary.tex (including
     % TAM VIẾT notes) into number_audit_prose.txt for manual double-check.
  4. Extracts EVERY % TAM VIẾT block into TAM_VIET_CHECKLIST.md.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import generate_ijcai_tables as gen  # noqa: E402

PAPER = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ijcai27_mng_paper")
TABS = PAPER / "tables"
P3 = Path(r"D:\gcd-hosts\Tong_hop_3_huong\Huong_2_ProtoTail_MNG\ket_qua_khong_train\paper_pack_v3")
TOL = 0.051  # exact 0.05 tolerance (+ float epsilon)

NUM_RE = re.compile(r"(?<![A-Za-z0-9_\\])([+-]?\d+\.\d+)(?![A-Za-z0-9_])")


def extract_tabular_numbers(tex_text: str) -> list[tuple[int, str, float]]:
    """Return (line_no, raw_line, float_val) for every decimal number inside tabular body."""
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
        # Skip published external rows (not in local CSVs) and header rules
        if "Published" in s or s.startswith("\\toprule") or s.startswith("\\midrule") or s.startswith("\\bottomrule") or s.startswith("\\cmidrule"):
            continue
        # Strip LaTeX wrappers like \textbf{...}, \multicolumn{...}{...}{...}
        clean = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
        clean = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}\{([^}]*)\}", r"\1", clean)
        clean = clean.replace("$^\\dagger$", "").replace("$\\times$", "x")
        for m in NUM_RE.finditer(clean):
            val = float(m.group(1))
            # Skip known formatting constants like 1.5x in row labels ("Fixed 50/50 (1.5x)")
            if f"{m.group(1)}x" in clean:
                continue
            out.append((ln, s, val))
    return out


def verify_tables_exact_regeneration() -> tuple[int, list[str]]:
    """Independently re-generate all 15 tables in memory/temp and verify EVERY numeric cell matches <= 0.05."""
    dfs = gen.load_csvs()
    # Regenerate into a temp directory and diff every single decimal number cell-by-cell!
    import tempfile
    orig_out = gen.OUT_TAB
    errors = []
    total_nums = 0
    with tempfile.TemporaryDirectory() as td:
        gen.OUT_TAB = Path(td)
        gen.gen_tab1(dfs)
        gen.gen_tab2(dfs)
        gen.gen_tab3(dfs)
        gen.gen_tab4(dfs)
        gen.gen_tab5(dfs)
        gen.gen_supp_full12(dfs, "D_U", 24, "tabS1_full12_du.tex", "supp_full12_du")
        gen.gen_supp_full12(dfs, "Test_ind", 20, "tabS2_full12_test.tex", "supp_full12_test")
        gen.gen_supp_keep_known(dfs)
        gen.gen_supp_micro(dfs)
        gen.gen_supp_self_room(dfs)
        gen.gen_supp_matched_4room(dfs)
        gen.gen_supp_dino_full(dfs)
        gen.gen_supp_frozen(dfs)
        gen.gen_supp_overflow(dfs)
        gen.gen_supp_runtime(dfs)
        gen.OUT_TAB = orig_out

        # Check all 15 generated tables against the active tables/*.tex
        tab_names = sorted(p.name for p in Path(td).glob("tab*.tex"))
        for name in tab_names:
            ref_txt = (Path(td) / name).read_text(encoding="utf-8")
            cur_path = TABS / name
            if not cur_path.is_file():
                errors.append(f"MISSING table file: {cur_path}")
                continue
            cur_txt = cur_path.read_text(encoding="utf-8")
            ref_nums = extract_tabular_numbers(ref_txt)
            cur_nums = extract_tabular_numbers(cur_txt)
            if len(ref_nums) != len(cur_nums):
                errors.append(f"{name}: numeric count mismatch ({len(cur_nums)} in paper vs {len(ref_nums)} from CSV)")
                continue
            for (ln_c, _, vc), (_, _, vr) in zip(cur_nums, ref_nums):
                total_nums += 1
                if abs(vc - vr) > TOL:
                    errors.append(f"{name}:{ln_c}: value {vc} != CSV {vr} (diff={abs(vc-vr):.4f} > 0.05)")

    # Additional independent spot-check from raw CSVs (without using generate_ijcai_tables!)
    s1 = pd.read_csv(P3 / "suite1_main_98runs.csv")
    s6 = pd.read_csv(P3 / "suite6_room_plugin.csv")
    s2 = pd.read_csv(P3 / "suite2_unified_ablation.csv")
    MAIN_DS = ["in100", "c100ir100", "herb", "cars", "air", "cub"]
    MAIN_H = ["BaCon", "SimGCD", "SelEx", "RLCD", "RLCD, 200 epochs"]
    du = s1[(s1["split"] == "D_U") & (s1["set"].isin(MAIN_DS)) & (s1["host"].isin(MAIN_H))].copy()
    du = du[~((du["set"] != "herb") & (du["host"] == "RLCD, 200 epochs"))]
    mng_du_mean = du[du["method"] == "MNG-2p-s"].groupby(["set", "host"])["All"].mean().mean()
    assert abs(mng_du_mean - 59.11) < 0.02, f"Independent check failed: {mng_du_mean}"
    t1_txt = (TABS / "tab1_main_du_test.tex").read_text(encoding="utf-8")
    if "\\textbf{59.1}" not in t1_txt:
        errors.append("Independent check failed: expected \\textbf{59.1} in tab1_main_du_test.tex")

    return total_nums, errors


def check_ijcai_rules() -> list[str]:
    issues = []
    for p in sorted(TABS.glob("tab*.tex")):
        t = p.read_text(encoding="utf-8")
        if "\\scriptsize" in t:
            issues.append(f"{p.name}: contains forbidden \\scriptsize")
        if re.search(r"\\arraystretch\}\{0\.", t):
            issues.append(f"{p.name}: contains \\arraystretch < 1")
        # Check caption is AFTER \end{tabular}
        if t.find("\\caption") < t.find("\\end{tabular}"):
            issues.append(f"{p.name}: caption appears BEFORE \\end{{tabular}}")
    for fn in ("main.tex", "supplementary.tex"):
        t = (PAPER / fn).read_text(encoding="utf-8")
        for bad in ("\\textfloatsep", "\\dbltextfloatsep", "\\floatsep", "\\intextsep"):
            if bad in t:
                issues.append(f"{fn}: overrides IJCAI float spacing ({bad})")
        if ".png" in t.lower():
            issues.append(f"{fn}: includes PNG image (must be vector PDF)")
        if "\\linenumbers" not in t:
            issues.append(f"{fn}: missing \\linenumbers")
    for p in sorted((PAPER / "sections").glob("*.tex")):
        t = p.read_text(encoding="utf-8")
        if ".png" in t.lower():
            issues.append(f"sections/{p.name}: includes PNG image")
        if re.search(r"\\small\s*\\begin\{(equation|align)", t):
            issues.append(f"sections/{p.name}: shrinks equation with \\small")
    return issues


def dump_prose_numbers_and_checklist():
    files = [
        PAPER / "main.tex",
        *sorted((PAPER / "sections").glob("*.tex")),
        *sorted(TABS.glob("tab*.tex")),
        PAPER / "supplementary.tex",
    ]
    prose_lines = ["# Numbers appearing in main.tex, sections/*.tex, and supplementary.tex (for manual check)\n"]
    todo_lines = ["# Danh sach cac cho % TAM VIET con trong trong bo LaTeX IJCAI-27\n"]
    n_blocks = 0

    for p in files:
        rel = p.relative_to(PAPER).as_posix()
        txt_lines = p.read_text(encoding="utf-8").splitlines()
        in_tab = False
        for i, line in enumerate(txt_lines, 1):
            if "\\begin{tabular}" in line:
                in_tab = True
            if "\\end{tabular}" in line:
                in_tab = False
                continue
            if not in_tab and p.parent.name != "tables":
                nums = re.findall(r"[+-]?\d+(?:\.\d+)?%?", line)
                if nums and not line.strip().startswith("\\pdf"):
                    prose_lines.append(f"- `{rel}:{i}`: {nums}  |  `{line.strip()[:120]}`")
            if "% TAM VIẾT" in line or "[TAM VIET" in line:
                if "% TAM VIẾT" in line:
                    n_blocks += 1
                    todo_lines.append(f"\n### {n_blocks}. `{rel}:{i}`")
                    todo_lines.append(f"- {line.strip().lstrip('%').strip()}")
                    # Collect following bullet comments belonging to this block
                    j = i
                    while j < len(txt_lines) and txt_lines[j].lstrip().startswith("%"):
                        todo_lines.append(f"  {txt_lines[j].lstrip().lstrip('%').strip()}")
                        j += 1
                elif "[TAM VIET" in line:
                    todo_lines.append(f"- **Visible marker** (`{rel}:{i}`): `{line.strip()[:140]}`")

    (PAPER / "number_audit_prose.txt").write_text("\n".join(prose_lines) + "\n", encoding="utf-8")
    (PAPER / "TAM_VIET_CHECKLIST.md").write_text("\n".join(todo_lines) + "\n", encoding="utf-8")
    return n_blocks


def main():
    total_nums, tab_errs = verify_tables_exact_regeneration()
    rule_errs = check_ijcai_rules()
    n_blocks = dump_prose_numbers_and_checklist()

    print(f"Verified {total_nums} decimal table cells across 15 LaTeX tables (tolerance={TOL:.3f}).")
    print(f"Table number mismatches: {len(tab_errs)}")
    for e in tab_errs:
        print("  [ERR]", e)
    print(f"IJCAI-27 formatting rule violations: {len(rule_errs)}")
    for e in rule_errs:
        print("  [RULE]", e)
    print(f"Extracted {n_blocks} '% TAM VIẾT' blocks -> {PAPER / 'TAM_VIET_CHECKLIST.md'}")
    print(f"Extracted prose numbers -> {PAPER / 'number_audit_prose.txt'}")
    if tab_errs or rule_errs:
        sys.exit(1)
    print("ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
