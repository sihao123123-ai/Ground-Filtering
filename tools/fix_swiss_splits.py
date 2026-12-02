"""Move the finished blocks into their split directories.

The preprocessing wrote every block to the dataset root: the split directory was created but the save call used the parent
path. Moving is cheaper than re-tiling six tiles, and the tag in each filename carries the split.
"""

import shutil
from pathlib import Path
import pathlib as _pl, sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
from paths import DATASETS, WORKSPACE

ROOT = Path(f"{DATASETS}/Swiss3D_Processed")
SPLIT_OF_TAG = {
    "S2577_1130": "Train", "S2578_1157": "Train", "S2579_1156": "Train",
    "S2579_1157": "Val",
    "S2580_1158": "Test", "S2581_1158": "Test",
}

moved = {s: 0 for s in ("Train", "Val", "Test")}
for p in ROOT.glob("*.pth"):
    tag = p.name.split("_tile_")[0]
    split = SPLIT_OF_TAG.get(tag)
    if split is None:
        print("unmapped:", p.name)
        continue
    dst = ROOT / split / p.name
    shutil.move(str(p), str(dst))
    moved[split] += 1

for s, n in moved.items():
    print(f"{s}: {n} blocks")
total = sum(moved.values())
print("total:", total)
