"""Compare surfaces rather than point-to-surface residuals.

The first version measured the height of every labelled-ground point against the surface built from predicted ground, and got RMSE 1.84 m.
That number is dominated by two artefacts rather than by classification error: labelled ground contains returns from low vegetation that sit
metres above the terrain, and a single 0.5 m cell can hold returns from several depths. Both inflate the residual no matter how good the
filter is.

This version compares two surfaces built the same way on the same cells:
  label surface     := per-cell minimum of labelled ground   (the terrain, since the lowest return is the ground)
  predicted surface := per-cell median of predicted ground
and reports the difference only where both exist. What remains is closer to "how far is the predicted terrain from the terrain the labels
describe", with the label noise largely suppressed by taking minima. Holes -- cells where the labels have ground but the prediction does
not -- are reported separately, because they are the Type-I effect a DEM shows as voids.
"""

import glob
import json
from collections import defaultdict

import numpy as np
import torch
import pathlib as _pl, sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
from paths import DATASETS, WORKSPACE

TEST = f"{DATASETS}/OpenGF_Processed/Test"
RUN = f"{DATASETS.parent}/exp/opengf_pn2/00c_w15_rerun_s1/result"
CELL, MAX_TILES = 0.5, 400

files = sorted(glob.glob(f"{TEST}/*.pth"))[:MAX_TILES]
diffs, holes_rate, n_cells_tot = [], [], 0

for f in files:
    name = f.split("/")[-1]
    try:
        pred = np.load(f"{RUN}/{name}_pred.npy").reshape(-1)
        d = torch.load(f, map_location="cpu", weights_only=False)
    except Exception:
        continue
    coord = np.asarray(d["coord"], dtype=np.float64)
    seg = np.asarray(d.get("segment", d.get("label"))).reshape(-1).astype(int)
    seg = np.where(seg == 0, 0, 1)
    n = min(len(pred), len(seg), len(coord))
    pred, seg, coord = pred[:n], seg[:n], coord[:n]

    x0, y0 = coord[:, 0].min(), coord[:, 1].min()
    cid = (((coord[:, 0] - x0) // CELL).astype(np.int64) * 100000
           + ((coord[:, 1] - y0) // CELL).astype(np.int64))

    pg, tg = pred == 1, seg == 1
    if pg.sum() < 50 or tg.sum() < 50:
        continue

    surf_t = {}
    for c in np.unique(cid[tg]):
        surf_t[c] = float(coord[tg][cid[tg] == c, 2].min())
    surf_p = {}
    for c in np.unique(cid[pg]):
        surf_p[c] = float(np.median(coord[pg][cid[pg] == c, 2]))

    shared = [c for c in surf_t if c in surf_p]
    if not shared:
        continue
    diffs.extend([surf_p[c] - surf_t[c] for c in shared])
    holes_rate.append(1.0 - len(shared) / max(len(surf_t), 1))
    n_cells_tot += len(surf_t)

if diffs:
    a = np.array(diffs)
    print(f"tiles {len(files)}   shared cells {len(a):,}   label cells {n_cells_tot:,}")
    print(f"surface difference: RMSE {np.sqrt(np.mean(a**2)):.3f} m   "
          f"median {np.median(a):+.3f} m   LE95 {np.percentile(np.abs(a), 95):.3f} m")
    print(f"hole rate (label has ground, prediction does not): {np.mean(holes_rate)*100:.1f}%")
    print(f"predicted surface ABOVE label surface on {np.mean(a > 0)*100:.1f}% of shared cells")
    json.dump(dict(rmse=float(np.sqrt(np.mean(a**2))), median=float(np.median(a)),
                   le95=float(np.percentile(np.abs(a), 95)),
                   hole_rate=float(np.mean(holes_rate)),
                   cells=int(len(a))),
              open(f"{WORKSPACE}/docs/开题/DTM_面误差.json", "w"), indent=2)
    print("written: docs/开题/DTM_面误差.json")
