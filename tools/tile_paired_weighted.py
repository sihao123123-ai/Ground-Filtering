"""Tile-paired comparison of the weighted arms, using the prediction-complete reruns.

The earlier attempt had to work at seed level because only some runs kept per-tile predictions, and a seed-level interval with
three seeds is wide enough to span zero. With the baseline seeds rerun under fresh paths, each seed pair can be compared tile by
tile, which is the same statistic used everywhere else in this study.

Reports per-seed tile-paired deltas and the pooled-across-seeds interval, and keeps the seed level figures alongside so the two
sources of uncertainty stay visible: tiles dominate within a seed, seeds dominate between them.
"""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pathlib as _pl, sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
from paths import DATASETS, WORKSPACE

TEST = "autodl-tmp/OpenGF_Processed/Test"
EXP = f"{DATASETS.parent}/exp/opengf_pn2"
BASE = ["00c_w15_rerun_s1", "00c_w15_rerun_s2", "00c_w15_rerun_s3"]
PAIR = ["04b_w15_rerun_s1", "04b_dz_normal_w15_s2", "04b_dz_normal_w15_s3"]
BAR, N_BOOT, SEED = 0.005, 4000, 0

spec = importlib.util.spec_from_file_location("paired", Path("tools/paired_test_runs.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.DATA = TEST


def load(run):
    d = f"{EXP}/{run}"
    if not Path(d, "result").is_dir():
        return None
    rows, _ = mod.tile_metrics(d)
    return rows if len(rows) else None


pairs = []
for b, p in zip(BASE, PAIR):
    rb, rp = load(b), load(p)
    if rb is None or rp is None:
        print(f"skip {b} vs {p}: {'baseline' if rb is None else 'prior'} predictions missing")
        continue
    if len(rb) != len(rp):
        print(f"skip {b} vs {p}: {len(rb)} vs {len(rp)} tiles")
        continue
    pairs.append((b, p, rb, rp))

if not pairs:
    print("no usable pair yet")
    sys.exit(0)

print("per-seed, tile-paired:")
deltas = []
for b, p, rb, rp in pairs:
    d = mod.per_tile_miou(rp) - mod.per_tile_miou(rb)
    deltas.append(d)
    print(f"  {b} vs {p}: n={len(d)}  mean {d.mean():+.4f}  "
          f"pooled {mod.pooled(rp)[0]-mod.pooled(rb)[0]:+.4f}  better on {(d>0).mean()*100:.1f}%")

D = np.vstack(deltas)
per_tile = D.mean(axis=0)          # average over seeds, keeping tile identity
rng = np.random.default_rng(SEED)
idx = rng.integers(0, per_tile.size, size=(N_BOOT, per_tile.size))
boot = per_tile[idx].mean(axis=1)
lo, hi = np.percentile(boot, [2.5, 97.5])

seed_means = D.mean(axis=1)
print(f"\nacross {len(pairs)} seed pairs:")
print(f"  tile-paired mean {per_tile.mean():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
      f"better on {(per_tile>0).mean()*100:.1f}% of tiles")
print(f"  seed means {np.round(seed_means, 4)}  sd {seed_means.std(ddof=1) if len(seed_means)>1 else 0:.4f}")
print(f"  criteria: excludes zero {lo > 0} | >= {BAR} {per_tile.mean() >= BAR}")
