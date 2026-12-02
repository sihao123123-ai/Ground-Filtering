"""Find tables whose rows disagree with their declared column count.

A reviewer reported misaligned cells in several tables, which costs credibility at desk review. Counting ampersands per row catches the
mechanical cause -- a missing or extra cell -- without reading every table by eye.

Column counting is a plain count of l/c/r letters in the spec plus p{...} groups; an earlier version used lookarounds that excluded adjacent
letters and therefore counted "lrrr" as zero columns.
"""

import pathlib
import re
import pathlib as _pl, sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
from paths import DATASETS, WORKSPACE

tex = pathlib.Path(f"{WORKSPACE}/paper/main.tex").read_text(encoding="utf-8")

blocks = []
for m in re.finditer(r"\\begin\{tabular\}\{([^}]*)\}(.*?)\\end\{tabular\}", tex, re.S):
    spec, body = m.group(1), m.group(2)
    cols = len(re.findall(r"[lcr]", spec)) + len(re.findall(r"p\{[^}]*\}", spec))
    line = tex[:m.start()].count("\n") + 1
    blocks.append((cols, body, line))

bad = 0
for cols, body, line in blocks:
    rows = [r.strip() for r in re.split(r"\\\\", body) if r.strip()]
    mism = {}
    for r in rows:
        if "\\multicolumn" in r:
            continue
        cells = len(re.findall(r"(?<!\\)&", r)) + 1
        if cells != cols:
            mism.setdefault(cells, 0)
            mism[cells] += 1
    if mism:
        bad += 1
        detail = ", ".join(f"{c} cells x{n}" for c, n in sorted(mism.items()))
        print(f"line {line}: spec {cols} columns | {detail}")

print(f"\ntables: {len(blocks)}   with mismatched rows: {bad}")
