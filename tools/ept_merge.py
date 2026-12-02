"""Merge adjacent EPT cells by arithmetic on the grid, then measure supply inside the merged patch.

Every earlier attempt tried to infer which chunks are adjacent from key ordering, or hoped a window would clip the right ones.
Neither is needed: an EPT key is D-X-Y-Z, the grid at depth D has 2^D cells per axis, and the cell size follows from the
dataset bounds. So adjacency is arithmetic -- pick a depth whose cells are comfortably larger than a 50 m block, take the cell
that holds points plus its eight neighbours, and the union is contiguous by construction.

The cell size actually observed is reported alongside the size the arithmetic predicts; if the two disagree the key format is
not what this assumes and the numbers should not be used.
"""

import json
import sys
import urllib.request

import laspy
import numpy as np

BUCKET = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"
PROJECT = sys.argv[1]
TILE, VOXEL, N1, GROUND, DROP = 50.0, 0.5, 1024, 2, {7, 18}
MIN_CELL, MAX_CELL = 120.0, 400.0


def get(url, path=None):
    with urllib.request.urlopen(url, timeout=45) as r:
        data = r.read()
    if path:
        open(path, "wb").write(data)
        return len(data)
    return data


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


meta = json.loads(get(f"{BUCKET}/{PROJECT}/ept.json"))
b = meta["bounds"]
size_x, size_y = b[3] - b[0], b[4] - b[1]
hier = json.loads(get(f"{BUCKET}/{PROJECT}/ept-hierarchy/0-0-0-0.json"))

parsed = []
for k, v in hier.items():
    parts = k.split("-")
    if len(parts) == 4 and all(p.lstrip("-").isdigit() for p in parts) and isinstance(v, int) and v > 0:
        parsed.append((tuple(int(p) for p in parts), v))
if not parsed:
    print(f"{PROJECT}: no parseable keys")
    sys.exit(1)

# choose the depth whose cells land in the window we want
depths = sorted({p[0][0] for p in parsed})
best = None
for d in depths:
    cell = max(size_x, size_y) / (2 ** d)
    if MIN_CELL <= cell <= MAX_CELL:
        best = d
        break
if best is None:
    d = min(depths, key=lambda dd: abs(max(size_x, size_y) / (2 ** dd) - 250.0))
    best = d
cell = max(size_x, size_y) / (2 ** best)

have = {p[0] for p in parsed if p[0][0] == best}
if not have:
    print(f"{PROJECT}: no keys at chosen depth {best}")
    sys.exit(1)

xs = [k[1] for k in have]
ys = [k[2] for k in have]
cx, cy = int(np.median(xs)), int(np.median(ys))
want = [(cx + dx, cy + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]

print(f"{PROJECT}: depth {best}, predicted cell {cell:.1f} m, {len(have)} cells present, "
      f"taking up to 9 around ({cx},{cy})", flush=True)

Ms, dens, gnd, used = [], [], [], 0
for k in sorted(have):
    if (k[1], k[2]) not in want:
        continue
    key = f"{k[0]}-{k[1]}-{k[2]}-{k[3]}"
    try:
        get(f"{BUCKET}/{PROJECT}/ept-data/{key}.laz", "/tmp/ept_one.laz")
        las = laspy.read("/tmp/ept_one.laz")
    except Exception as exc:
        print(f"   {key}: FAILED {type(exc).__name__}", flush=True)
        continue
    x = np.asarray(las.x); y = np.asarray(las.y); z = np.asarray(las.z)
    c = np.asarray(las.classification).astype(int)
    span = max(x.max() - x.min(), y.max() - y.min())
    M = complete_tile_M(x, y, z)
    if len(M) == 0:
        print(f"   {key}: span {span:.0f} m, no complete block", flush=True)
        continue
    used += 1
    Ms.append(M)
    dens.append(len(x) / max((x.max() - x.min()) * (y.max() - y.min()), 1.0))
    gnd.append(float((c[~np.isin(c, list(DROP))] == GROUND).mean()))
    print(f"   {key}: span {span:.0f} m, {len(M):3d} blocks, M median {np.median(M):5.0f}", flush=True)

if Ms:
    M = np.concatenate(Ms)
    print(f"RESULT {PROJECT} cells={used} blocks={len(M)} dens={np.mean(dens):.2f} "
          f"gnd={np.mean(gnd)*100:.1f} p10={np.percentile(M,10):.0f} p25={np.percentile(M,25):.0f} "
          f"med={np.median(M):.0f} p90={np.percentile(M,90):.0f} below={(M<N1).mean()*100:.1f}", flush=True)
else:
    print(f"RESULT {PROJECT} NONE", flush=True)
