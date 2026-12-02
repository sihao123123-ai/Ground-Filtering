"""Compute the interaction per seed, with each seed's four cells drawn from one machine.

The interaction is a difference of four numbers, so it is more sensitive to machine drift than any single score: mixing an
old-machine arm with a new-machine baseline shifts it directly. My first version did exactly that, taking 00b from predictions
(0.8461, new machine) while the three arms were the recorded old-machine values, and it printed +0.0197 where the paper's
figure is +0.0212.

So the cells are now taken as a group per seed, and the machine is printed next to each group:

  seed 1: all four recorded on the original machine (the published factorial)
  seed 2: all four from predictions on the rebuilt machine

Each seed's interaction is then internally consistent. The two are not compared as if the difference were pure seed variance --
the machine differs between groups, and that is stated rather than netted out.
"""

import importlib.util
from pathlib import Path
import pathlib as _pl, sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
from paths import DATASETS, WORKSPACE

EXP = f"{DATASETS.parent}/exp/opengf_pn2"

# seed 1: published factorial, original machine
S1 = {"00b": 0.8476, "01": 0.8425, "02": 0.8520, "04": 0.8681}
# seed 2: rebuilt machine, recomputed from predictions
RUNS_S2 = {"00b": "00b_xyz_v2_inorm", "01": "01_dz_s2", "02": "02_normal_s2", "04": "04_dz_normal_s2"}

spec = importlib.util.spec_from_file_location("paired", Path("tools/paired_test_runs.py"))
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.DATA = "autodl-tmp/OpenGF_Processed/Test"


def from_preds(run):
    d = f"{EXP}/{run}"
    if not Path(d, "result").is_dir():
        return None
    rows, _ = mod.tile_metrics(d)
    return mod.pooled(rows)[0] if len(rows) else None


s2 = {k: from_preds(v) for k, v in RUNS_S2.items()}

print("seed 1 (original machine, recorded)")
for k, v in S1.items():
    print(f"  {k}: {v:.4f}")
i1 = S1["04"] - S1["01"] - S1["02"] + S1["00b"]
print(f"  interaction = {i1:+.4f}")

print("\nseed 2 (rebuilt machine, from predictions)")
for k, v in s2.items():
    print(f"  {k}: {'%.4f' % v if v is not None else 'waiting'}")
if all(v is not None for v in s2.values()):
    i2 = s2["04"] - s2["01"] - s2["02"] + s2["00b"]
    print(f"  interaction = {i2:+.4f}")
    print(f"\ntwo seeds: {i1:+.4f} (old machine) and {i2:+.4f} (new machine)")
    print(f"  difference {abs(i1-i2):.4f} -- read against a machine offset of 0.0015 to 0.004, not as pure seed variance")
else:
    print("\nseed 2 interaction not yet computable: the delta-Z arm is still training")
