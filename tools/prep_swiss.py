"""Turn the six swissSURFACE3D tiles into 50 m blocks in the same shape as the first dataset.

Shape is not guessed: a block of the first dataset was opened first, giving dict(coord, feat, label, grid_size) with coord in
absolute metres, label binarised, and three feature channels whose contents were then identified rather than assumed --
intensity/65535, return number, and height above the block's own floor (correlated 1.00 with z after a constant shift).

Class mapping follows the published swissSURFACE3D codes: 2 is ground; 3 vegetation, 6 buildings, 9 water and 17 bridge decks
are non-ground; 1 is dropped because "unclassified" is not a label. Bridges and water count as non-ground on purpose -- a
bridge deck is a structure and water is not terrain, which is the same convention the first dataset uses.

Splits are made by tile, never by block, so no two halves of the same hillside land on both sides of the split.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, f"{WORKSPACE}")
import laspy  # noqa: E402
import pathlib as _pl, sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
from paths import DATASETS, WORKSPACE

SRC = Path(f"{WORKSPACE}/data")
OUT = Path(f"{DATASETS}/Swiss3D_Processed")
TILE, MAX_PTS = 50.0, 60000
GROUND_CLASS, DROP_CLASSES = 2, {1}
SPLIT = {  # two tiles per split; scatter of the six is stated in the docs
    "Train": ["2577-1130", "2578-1157", "2579-1156"],
    "Val": ["2579-1157"],
    "Test": ["2580-1158", "2581-1158"],
}


def tile_one(path, tag):
    las = laspy.read(str(path))
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)
    cls = np.asarray(las.classification).astype(np.int16)
    inten = np.asarray(las.intensity, dtype=np.float64)
    rn = np.asarray(las.return_number).astype(np.float64)

    keep = ~np.isin(cls, list(DROP_CLASSES))
    x, y, z, cls, inten, rn = x[keep], y[keep], z[keep], cls[keep], inten[keep], rn[keep]

    x0, y0 = x.min(), y.min()
    ix = ((x - x0) // TILE).astype(np.int64)
    iy = ((y - y0) // TILE).astype(np.int64)
    cx, cy = x0 + (ix + 0.5) * TILE, y0 + (iy + 0.5) * TILE
    inside = ((cx - x0) >= TILE / 2) & ((x.max() - cx) >= TILE / 2) & \
             ((cy - y0) >= TILE / 2) & ((y.max() - cy) >= TILE / 2)
    tid = ix * 100000 + iy

    rng = np.random.default_rng(0)
    stats, n_out = [], 0
    for t in np.unique(tid[inside]):
        m = tid == t
        if m.sum() < 512:            # too few points to be a block rather than a corner clipping
            continue
        idx = np.flatnonzero(m)
        if len(idx) > MAX_PTS:
            idx = rng.choice(idx, MAX_PTS, replace=False)
        cx_, cy_, cz_ = x[idx], y[idx], z[idx]
        label = (cls[idx] == GROUND_CLASS).astype(np.int64)
        feat = np.stack([inten[idx] / 65535.0,
                         np.clip(rn[idx], 1, 5),
                         z[idx] - z[idx].min()], axis=1).astype(np.float32)
        rec = {"coord": np.stack([cx_, cy_, cz_], axis=1).astype(np.float32),
               "feat": feat, "label": label, "grid_size": 0.1}
        torch.save(rec, OUT / f"{tag}_tile_{int(t // 100000)}_{int(t % 100000)}.pth")
        n_out += 1
        stats.append((len(idx), float(label.mean())))
    return n_out, stats


report = {}
for split, tags in SPLIT.items():
    (OUT / split).mkdir(parents=True, exist_ok=True)
    for tag in tags:
        # each download is a directory named with a hyphen ("2577-1130") while the
        # file inside uses an underscore ("2577_1130.las"); match the underscored form
        want = tag.replace("-", "_")
        path = next(p for p in SRC.rglob("*.las") if p.is_file() and want in p.name)
        n, st = tile_one(path, f"S{tag.replace('-', '_')}")
        pts = np.array([s[0] for s in st])
        gnd = np.array([s[1] for s in st])
        report[tag] = dict(split=split, blocks=n, pts_med=float(np.median(pts)),
                           gnd_mean=float(gnd.mean()))
        print(f"{tag} -> {split}: {n} blocks, {np.median(pts):.0f} pts/block, "
              f"ground {gnd.mean()*100:.1f}%", flush=True)

Path(f"{WORKSPACE}/docs/开题/D3_瑞士数据预处理.md").write_text(
    "# D3 瑞士 swissSURFACE3D 预处理\n\n```json\n" + json.dumps(report, indent=2, ensure_ascii=False) + "\n```\n",
    encoding="utf-8")
print("done")
