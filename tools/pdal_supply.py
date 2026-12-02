"""Extract points with PDAL's EPT reader and measure supply per complete 50 m block.

PDAL does the one thing four hand-rolled attempts could not: read an EPT dataset by bounding box, resolving the hierarchy and
the leaf spacing internally. Nothing here reconstructs keys or infers adjacency.

Two windows per project at fixed fractions of the extent, so the sampling is reproducible rather than hand-picked, and both
are reported: the spread between windows is itself the finding from the plain terrain run.
"""

import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import laspy
import numpy as np
import pathlib as _pl, sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
from paths import DATASETS, WORKSPACE

BUCKET = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"
PROJECTS = [("平原", "KS_Geary_2010"), ("山地", "CO_Denver_2008"), ("森林", "MT_HCW_1_2021")]
FRACTIONS = [(fx, fy) for fx in (0.1, 0.3, 0.5, 0.7, 0.9) for fy in (0.1, 0.3, 0.5, 0.7, 0.9)]
MIN_POINTS = 20000
WIN = 1000.0
TILE, VOXEL, N1, GROUND, DROP = 50.0, 0.5, 1024, 2, {7, 18}
PY = sys.executable


def complete_tile_M(x, y, z):
    x0, y0 = x.min(), y.min()
    ix = ((x - x0) // TILE).astype(np.int64)
    iy = ((y - y0) // TILE).astype(np.int64)
    cx, cy = x0 + (ix + 0.5) * TILE, y0 + (iy + 0.5) * TILE
    inside = ((cx - x0) >= TILE / 2) & ((x.max() - cx) >= TILE / 2) & \
             ((cy - y0) >= TILE / 2) & ((y.max() - cy) >= TILE / 2)
    tid = ix * 100000 + iy
    out = []
    for t in np.unique(tid[inside]):
        m = tid == t
        if m.sum() < 100:
            continue
        v = [np.round(a[m] / VOXEL).astype(np.int64) for a in (x, y, z)]
        out.append(len(np.unique(v[0] * 10_000_019 + v[1] * 10_007 + v[2])))
    return np.array(out)


rows = []
for tag, project in PROJECTS:
    try:
        meta = json.loads(urllib.request.urlopen(f"{BUCKET}/{project}/ept.json", timeout=45).read())
    except Exception as exc:
        rows.append((tag, project, "meta failed", str(exc)))
        continue
    b = meta["bounds"]
    good = 0
    for fx, fy in FRACTIONS:
        if good >= 2:
            break
        x0 = b[0] + fx * (b[3] - b[0])
        y0 = b[1] + fy * (b[4] - b[1])
        x1, y1 = x0 + WIN, y0 + WIN
        out_las = Path(f"/tmp/pdal_{project}_{int(fx*100)}.las")
        pipeline = [
            {"type": "readers.ept",
             "filename": f"{BUCKET}/{project}/ept.json",
             "bounds": f"([{x0:.2f},{x1:.2f}],[{y0:.2f},{y1:.2f}])"},
            {"type": "writers.las", "filename": str(out_las), "scale_x": 0.001,
             "scale_y": 0.001, "scale_z": 0.001, "offset_x": "auto", "offset_y": "auto", "offset_z": "auto"},
        ]
        pipe_file = Path(f"/tmp/pipe_{project}_{int(fx*100)}.json")
        pipe_file.write_text(json.dumps(pipeline), encoding="utf-8")
        try:
            subprocess.run(["pdal", "pipeline", str(pipe_file)], check=True,
                           capture_output=True, timeout=600)
        except Exception as exc:
            rows.append((tag, project, f"window {fx}", f"pdal failed: {type(exc).__name__}"))
            continue
        las = laspy.read(str(out_las))
        x = np.asarray(las.x); y = np.asarray(las.y); z = np.asarray(las.z)
        if len(x) < MIN_POINTS:
            continue
        good += 1
        c = np.asarray(las.classification).astype(int)
        M = complete_tile_M(x, y, z)
        if len(M) == 0:
            rows.append((tag, project, f"window {fx}", "no complete blocks"))
            continue
        keep = ~np.isin(c, list(DROP))
        rows.append((tag, project, f"window {fx}", dict(
            pts=len(x), dens=len(x) / (WIN * WIN * 1.0), gnd=float((c[keep] == GROUND).mean()),
            blocks=len(M), p10=float(np.percentile(M, 10)), p25=float(np.percentile(M, 25)),
            med=float(np.median(M)), p90=float(np.percentile(M, 90)),
            below=float((M < N1).mean()))))
        print(f"{project} window {fx}: {len(x):,} pts, {len(M)} blocks, M median {np.median(M):.0f}", flush=True)

lines = ["# D2 三地形供给测量（PDAL 提取）", "",
         "| 地形 | 项目 | 窗口 | 点数 | 密度 pts/m² | 地面% | 完整块 | M p10 | M p25 | M 中位 | M p90 | M<1024 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for tag, project, win, d in rows:
    if isinstance(d, dict):
        lines.append(f"| {tag} | {project} | {win} | {d['pts']:,} | {d['dens']:.2f} | {d['gnd']*100:.1f} | "
                     f"{d['blocks']} | {d['p10']:.0f} | {d['p25']:.0f} | {d['med']:.0f} | {d['p90']:.0f} | "
                     f"{d['below']*100:.1f}% |")
    else:
        lines.append(f"| {tag} | {project} | {win} | {d} | | | | | | | | |")
Path(f"{WORKSPACE}/docs/开题/D2_三地形供给_PDAL.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
