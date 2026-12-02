"""Multiple-comparison correction over the intervals the paper reports.

Every paired difference in this paper is quoted with a 95 % bootstrap interval, and there are more than twenty of them. At that count
roughly one interval is expected to exclude zero by chance alone, and a reviewer is entitled to ask which claims survive a correction.

The intervals are converted to two-sided p-values through their implied standard error -- the half-width divided by 1.96 -- and then
passed through Holm (controls the family-wise error rate, the conservative choice for confirmatory claims) and Benjamini-Hochberg
(controls the false-discovery rate, appropriate when many claims are exploratory). Both are reported because they answer different
questions: Holm says whether a claim survives the strictest reading, BH says whether it is likely to be a real effect among the set.

Extraction is automatic from the tex so that no interval is transcribed by hand; each row carries its surrounding text so the claim can
be identified.
"""

import pathlib
import re

import numpy as np
import pathlib as _pl, sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
from paths import DATASETS, WORKSPACE

tex = pathlib.Path(f"{WORKSPACE}/paper/main.tex").read_text(encoding="utf-8")

# paired intervals look like $[+0.0171, +0.0243]$ or $[-0.0094, -0.0044]$
PAT = re.compile(r"\$\[\s*([+-]?\d\.\d{4})\s*,\s*([+-]?\d\.\d{4})\s*\]\$")

rows = []
for m in PAT.finditer(tex):
    lo, hi = float(m.group(1)), float(m.group(2))
    if hi <= lo:
        continue
    est = 0.5 * (lo + hi)
    se = (hi - lo) / (2 * 1.959964)
    if se <= 0:
        continue
    z = est / se
    # two-sided normal p
    from math import erfc, sqrt
    p = erfc(abs(z) / sqrt(2))
    context = tex[max(0, m.start() - 110):m.start()].replace("\n", " ")
    context = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", context)[-80:].strip()
    rows.append(dict(lo=lo, hi=hi, est=est, se=se, z=z, p=p, ctx=context))

# drop exact duplicates (the same interval quoted in two places)
seen, uniq = set(), []
for r in rows:
    key = (round(r["lo"], 6), round(r["hi"], 6))
    if key not in seen:
        seen.add(key)
        uniq.append(r)

print(f"intervals found: {len(rows)}   distinct: {len(uniq)}\n")
uniq.sort(key=lambda r: r["p"])
n = len(uniq)

# Holm
for i, r in enumerate(uniq):
    r["holm_thr"] = 0.05 / (n - i)
# BH
for i, r in enumerate(uniq, start=1):
    r["bh_thr"] = 0.05 * i / n

# step-down for Holm: first failure stops rejection
holm_reject = []
stopped = False
for r in uniq:
    if not stopped and r["p"] <= r["holm_thr"]:
        holm_reject.append(True)
    else:
        stopped = True
        holm_reject.append(False)

# step-up for BH
bh_reject = [False] * n
for i in range(n - 1, -1, -1):
    if uniq[i]["p"] <= uniq[i]["bh_thr"]:
        for j in range(i + 1):
            bh_reject[j] = True
        break

print(f"{'estimate':>9} {'CI':>22} {'p':>9} {'Holm':>6} {'BH':>4}  claim")
for r, hr, br in zip(uniq, holm_reject, bh_reject):
    print(f"{r['est']:+.4f}  [{r['lo']:+.4f}, {r['hi']:+.4f}] {r['p']:9.2e} "
          f"{'yes' if hr else 'no':>6} {'yes' if br else 'no':>4}  {r['ctx'][-58:]}")

print(f"\nintervals excluding zero before correction: {sum(1 for r in uniq if r['p'] < 0.05)}/{n}")
print(f"survive Holm: {sum(holm_reject)}/{n}   survive BH: {sum(bh_reject)}/{n}")
