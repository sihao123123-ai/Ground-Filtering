"""Characterise the delta-Z arm once three seeds exist.

The question is not "what is the interaction" but "what kind of unstable is this cell". Two samples cannot tell a bimodal cell
(two modes with nothing between) from a noisy one (a continuous spread), and the difference changes the wording: a bimodal cell
means the configuration is a coin flip across initialisations, which is a property of the arm, while a continuous spread means it
is merely noisier than the others.

Reports the three scores, their spread, and whether the middle sample sits between the outer two (continuous) or near one of them
(bimodal-ish). With three points this is suggestive, not decisive, and the output says so.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pathlib as _pl, sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
from paths import DATASETS, WORKSPACE

EXP = f"{DATASETS.parent}/exp/opengf_pn2"
RUNS = {"s1": "01_dz_InstanceNorm", "s2": "01_dz_s2", "s3": "01_dz_s3"}
RECORDED = {"s1": 0.8425}
BASE = {"s1": 0.8476, "s2": 0.8461, "s3": 0.8461}   # s3 shares the rebuilt machine with s2

spec = importlib.util.spec_from_file_location("paired", Path("tools/paired_test_runs.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.DATA = "autodl-tmp/OpenGF_Processed/Test"


def score(tag):
    d = f"{EXP}/{RUNS[tag]}"
    if Path(d, "result").is_dir():
        rows, _ = mod.tile_metrics(d)
        if len(rows):
            return mod.pooled(rows)[0], "predictions"
    if tag in RECORDED:
        return RECORDED[tag], "recorded"
    return None, "missing"


vals = {}
print("delta-Z arm per seed")
for tag in RUNS:
    v, src = score(tag)
    vals[tag] = v
    if v is None:
        print(f"  {tag}: pending")
        continue
    print(f"  {tag}: {v:.4f}  ({src})   vs baseline {BASE[tag]:.4f} -> {v-BASE[tag]:+.4f}")

got = {k: v for k, v in vals.items() if v is not None}
if len(got) == 3:
    a = np.array([got["s1"], got["s2"], got["s3"]])
    print(f"\nmean {a.mean():.4f}  sd(ddof=1) {a.std(ddof=1):.4f}  range {a.max()-a.min():.4f}")
    lo, hi = sorted([got["s1"], got["s2"]])[0], max(got["s1"], got["s2"])
    mid = got["s3"]
    if lo + 0.25 * (hi - lo) < mid < hi - 0.25 * (hi - lo):
        print("s3 sits in the middle of the previous two: consistent with a continuous spread rather than two modes")
    else:
        print("s3 sits near one of the previous two: consistent with two modes, i.e. the cell flipping across initialisations")
    print("\nWith three points this is suggestive only; it changes the wording, not the numbers.")
else:
    print("\nthird seed still training; nothing to characterise yet")
