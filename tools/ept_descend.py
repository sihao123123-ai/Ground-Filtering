"""Walk the EPT hierarchy down to a dense depth, then measure supply in a 3x3 block of cells.

The root hierarchy page lists only the first few depths -- for the mountain project it stops at depth 5, where a cell is
2.9 km across and holds too few points to form a complete 50 m block. Deeper nodes live in their own hierarchy pages, one per
subtree, so the only way to reach dense cells is to follow the pages down, always into the child that holds the most points.

At the target depth the page that yielded our node also lists its siblings, which gives neighbours without any inference. The
cell size the arithmetic predicts is printed next to the span actually observed, so a wrong assumption about the key format
would be visible rather than silent.
"""

import json
import sys
import urllib.request

import laspy
import numpy as np

BUCKET = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public"
PROJECT = sys.argv[1]
TARGET_DEPTH = int(sys.argv[2]) if len(sys.argv) > 2 else 8
TILE, VOXEL, N1, GROUND, DROP = 50.0, 0.5, 1024, 2, {7, 18}


def page(key):
    with urllib.request.urlopen(f"{BUCKET}/{PROJECT}/ept-hierarchy/{key}.json", timeout=45) as r:
        return json.loads(r.read())


def children(pg, depth):
    out = []
    for k, v in pg.items():
        parts = k.split("-")
        if len(parts) == 4 and int(parts[0]) == depth and isinstance(v, int) and v > 0:
            out.append((tuple(int(p) for p in parts), v))
    return out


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


meta = json.loads(urllib.request.urlopen(f"{BUCKET}/{PROJECT}/ept.json", timeout=45).read())
size_x = meta["bounds"][3] - meta["bounds"][0]

node = "0-0-0-0"
depth = 0
pg = page(node)
while depth < TARGET_DEPTH:
    kids = children(pg, depth + 1)
    if not kids:
        break
    best, cnt = max(kids, key=lambda kv: kv[1])
    node = f"{best[0]}-{best[1]}-{best[2]}-{best[3]}"
    depth = best[0]
    pg = page(node)
    print(f"  descend to {node} ({cnt:,} points, cell {size_x / 2**depth:.0f} m)", flush=True)

cell = size_x / (2 ** depth)
print(f"reached depth {depth}, predicted cell {cell:.0f} m", flush=True)

sibs = children(pg, depth)
target = tuple(int(p) for p in node.split("-"))
want = {(target[1] + dx, target[2] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
sel = [k for k, _ in sibs if (k[1], k[2]) in want]

Ms, dens, gnd, used = [], [], [], 0
for k in sel:
    key = f"{k[0]}-{k[1]}-{k[2]}-{k[3]}"
    try:
        with urllib.request.urlopen(f"{BUCKET}/{PROJECT}/ept-data/{key}.laz", timeout=60) as r:
            open("/tmp/ep.laz", "wb").write(r.read())
        las = laspy.read("/tmp/ep.laz")
    except Exception as exc:
        print(f"   {key}: FAILED {type(exc).__name__}", flush=True)
        continue
    x = np.asarray(las.x); y = np.asarray(las.y); z = np.asarray(las.z)
    c = np.asarray(las.classification).astype(int)
    span = max(x.max() - x.min(), y.max() - y.min())
    M = complete_tile_M(x, y, z)
    print(f"   {key}: n={len(x):7d} span {span:4.0f} m, blocks {len(M):3d}"
          + (f", M median {np.median(M):5.0f}" if len(M) else ""), flush=True)
    if len(M) == 0:
        continue
    used += 1
    Ms.append(M)
    dens.append(len(x) / max((x.max() - x.min()) * (y.max() - y.min()), 1.0))
    gnd.append(float((c[~np.isin(c, list(DROP))] == GROUND).mean()))

if Ms:
    M = np.concatenate(Ms)
    print(f"RESULT {PROJECT} depth={depth} cells={used} blocks={len(M)} dens={np.mean(dens):.2f} "
          f"gnd={np.mean(gnd)*100:.1f} p10={np.percentile(M,10):.0f} p25={np.percentile(M,25):.0f} "
          f"med={np.median(M):.0f} p90={np.percentile(M,90):.0f} below={(M<N1).mean()*100:.1f}", flush=True)
else:
    print(f"RESULT {PROJECT} NONE", flush=True)
