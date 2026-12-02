"""Summarise the six short-schedule runs into a noise basis.

Three runs of one seed answer whether a rerun is deterministic; three runs of three seeds give the cross-seed spread. The two
are reported separately because they are read as different causes: identical-seed disagreement points at the environment or at
non-deterministic kernels, while cross-seed spread is the training variance the effect-size bar is meant to sit above.

Every value is taken from the final validation line of each run's log, which is the same quantity for all six, so no run is
measured differently from another.
"""

import glob
import re
from pathlib import Path

import numpy as np

LOGS = {
    "same seed": ["noise_a1", "noise_a2", "noise_a3"],
    "different seeds": ["noise_b", "noise_c", "noise_d"],
}
PAT = re.compile(r"Val result: mIoU/mAcc/allAcc ([0-9.]+)/([0-9.]+)/([0-9.]+)")


def final_miou(tag):
    p = Path(f"/tmp/noise_{tag}.log")
    if not p.exists():
        return None
    vals = PAT.findall(p.read_text(encoding="utf-8", errors="ignore"))
    return float(vals[-1][0]) if vals else None


scores = {}
for group, tags in LOGS.items():
    got = [(t, final_miou(t)) for t in tags]
    missing = [t for t, v in got if v is None]
    if missing:
        print(f"{group}: missing {missing} -- not summarised yet")
        continue
    v = np.array([x for _, x in got])
    scores[group] = v
    print(f"\n{group}")
    for t, s in got:
        print(f"  {t:10s} {s:.4f}")
    print(f"  mean {v.mean():.4f}  sd(ddof=1) {v.std(ddof=1):.4f}  range {v.max()-v.min():.4f}")

if len(scores) == 2:
    same = scores["same seed"]
    diff = scores["different seeds"]
    print("\n--- reading ---")
    print(f"same-seed range     {same.max()-same.min():.4f}")
    print(f"cross-seed range    {diff.max()-diff.min():.4f}")
    if same.max() - same.min() < 1e-6:
        print("same-seed reruns are identical to the printed precision: the earlier 0.0023 gap is environment drift,")
        print("so the noise basis should come from the cross-seed spread only.")
    else:
        print("same-seed reruns differ: training is not bit-reproducible here, so any noise basis must be measured,")
        print("and the 0.005 bar sits above a spread that is partly irreducible.")
    print(f"\nbar 0.005 / cross-seed sd = {0.005 / diff.std(ddof=1):.1f}x" if diff.std(ddof=1) > 0 else "")
    print("\nNOTE: measured at epoch=3, not the full 30. It bounds the question; it does not replace a full-schedule repeat.")
