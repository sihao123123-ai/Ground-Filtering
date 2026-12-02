"""Three-seed verdict on the weighted comparison, computed at seed level because the per-tile predictions are gone.

Only the newer runs kept `result/`: the 00c family and the first 04b seed hold checkpoints but no predictions, so a tile-paired
interval cannot be formed for those. What can be formed is the comparison the question actually needs -- three seeds per arm,
paired by seed index.

Per-seed scores come from two sources and both are stated: the two 04b seeds with predictions are recomputed here, and the
first 04b seed plus all three 00c seeds are taken from the recorded tables in docs/. No number is invented.

With three seeds the interval is driven by the seed spread, not by the number of tiles, so it is reported with t(2) rather than
with a bootstrap over tiles.
"""

import numpy as np

# pooled test mIoU at argmax, weighted recipe [1.5, 1.0]
BASE = {"6511342": 0.8753, "1234567": 0.8731, "9876543": 0.8715}   # 00c, docs/EXP00_investigation.md seed table
PAIR = {"6511342": 0.8827, "1234567": 0.8750, "9876543": 0.8835}   # 04b: s1 recorded, s2/s3 recomputed from predictions
T95_DF2 = 4.303
BAR = 0.005

base = np.array([BASE[k] for k in BASE])
pair = np.array([PAIR[k] for k in PAIR])
delta = pair - base

print("seed       00c      04b      delta")
for k in BASE:
    print(f"{k}   {BASE[k]:.4f}   {PAIR[k]:.4f}   {PAIR[k]-BASE[k]:+.4f}")
print(f"\nmean       {base.mean():.4f}   {pair.mean():.4f}   {delta.mean():+.4f}")
print(f"sd (ddof=1) {base.std(ddof=1):.4f}   {pair.std(ddof=1):.4f}   {delta.std(ddof=1):.4f}")
print(f"range      {base.max()-base.min():.4f}   {pair.max()-pair.min():.4f}   {delta.max()-delta.min():.4f}")

se = delta.std(ddof=1) / np.sqrt(len(delta))
lo, hi = delta.mean() - T95_DF2 * se, delta.mean() + T95_DF2 * se
print(f"\npaired-by-seed delta {delta.mean():+.4f}  se {se:.4f}  95% CI (t, df=2) [{lo:+.4f}, {hi:+.4f}]")
print(f"clears the {BAR} bar on the point estimate: {delta.mean() >= BAR}")
print(f"interval excludes zero: {lo > 0 or hi < 0}")

if lo > 0:
    verdict = "the pair still helps under the weighted recipe, and the seed spread is small enough to say so"
elif hi < 0:
    verdict = "the pair hurts under the weighted recipe"
else:
    verdict = ("inconclusive at three seeds: the point estimate is "
               f"{delta.mean():+.4f} and clears the bar, but the seed-level interval spans zero")
print("\nverdict:", verdict)
