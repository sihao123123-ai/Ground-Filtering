"""Judge the cross-dataset replication against the pre-registered criteria, and write the result section.

Reads the per-tile predictions of both arms, recomputes everything from them rather than parsing log text, and applies the
three criteria fixed before the runs: the paired interval must exclude zero, the pooled and per-tile aggregates must agree in
sign, and the effect must reach 0.005.

Deliberately reports the pooled and per-tile numbers side by side. On the first dataset these two have disagreed in sign for
some configurations, so a single pooled figure is not evidence on its own.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pathlib as _pl, sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
from paths import DATASETS, WORKSPACE

TOOLS = Path(f"{WORKSPACE}/tools")
SWISS_TEST = f"{DATASETS}/Swiss3D_Processed/Test"
REF = f"{WORKSPACE}/exp/swiss_pn2/70_baseline"
VAR = f"{WORKSPACE}/exp/swiss_pn2/71_dz_normal"
OUT = Path(f"{WORKSPACE}/docs/开题/D4_结果.md")
N_BOOT, SEED, BAR = 4000, 0, 0.005

spec = importlib.util.spec_from_file_location("paired", TOOLS / "paired_test_runs.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.DATA = SWISS_TEST

r0, n0 = mod.tile_metrics(REF)
r1, n1 = mod.tile_metrics(VAR)
if len(r0) != len(r1) or n0 != n1:
    print(f"cannot pair: {len(r0)} vs {len(r1)} tiles")
    sys.exit(1)

m0, m1 = mod.pooled(r0), mod.pooled(r1)
d_tile = mod.per_tile_miou(r1) - mod.per_tile_miou(r0)

rng = np.random.default_rng(SEED)
idx = rng.integers(0, len(d_tile), size=(N_BOOT, len(d_tile)))
boot = d_tile[idx].mean(axis=1)
lo, hi = np.percentile(boot, [2.5, 97.5])

pooled_delta = m1[0] - m0[0]
per_tile_delta = float(d_tile.mean())
win = float((d_tile > 0).mean())
same_sign = (pooled_delta > 0) == (per_tile_delta > 0)
c1, c2, c3 = lo > 0 or hi < 0, same_sign, abs(per_tile_delta) >= BAR
ok = c1 and c2 and c3

lines = [
    "# D4 跨数据集复现结果",
    "",
    f"检验集：Test 两瓦片，共 **{len(d_tile)}** 块（两臂在同一批块上评测）。",
    "",
    "| 指标 | EXP-70 基线 | EXP-71 先验配对 | 差 |",
    "|---|---|---|---|",
    f"| 池化 mIoU | {m0[0]:.4f} | {m1[0]:.4f} | {pooled_delta:+.4f} |",
    f"| 地面类 IoU | {m0[1]:.4f} | {m1[1]:.4f} | {m1[1]-m0[1]:+.4f} |",
    f"| 非地面类 IoU | {m0[2]:.4f} | {m1[2]:.4f} | {m1[2]-m0[2]:+.4f} |",
    f"| 地面召回率 | {m0[3]:.4f} | {m1[3]:.4f} | {m1[3]-m0[3]:+.4f} |",
    f"| 地面精确率 | {m0[4]:.4f} | {m1[4]:.4f} | {m1[4]-m0[4]:+.4f} |",
    f"| 总体精度 | {m0[5]:.4f} | {m1[5]:.4f} | {m1[5]-m0[5]:+.4f} |",
    f"| 逐切片均值 mIoU | {mod.per_tile_miou(r0).mean():.4f} | {mod.per_tile_miou(r1).mean():.4f} "
    f"| {per_tile_delta:+.4f} |",
    "",
    f"逐块配对：均值差 **{per_tile_delta:+.4f}**，95% 区间 **[{lo:+.4f}, {hi:+.4f}]**，"
    f"先验更优的块占比 **{win*100:.1f}%**。",
    "",
    "## 预注册判据",
    "",
    f"| 判据 | 要求 | 实测 | 结论 |",
    f"|---|---|---|---|",
    f"| 区间排除零 | 是 | [{lo:+.4f}, {hi:+.4f}] | {'满足' if c1 else '不满足'} |",
    f"| 两种聚合同号 | 是 | 池化 {pooled_delta:+.4f} / 逐块 {per_tile_delta:+.4f} | "
    f"{'满足' if c2 else '不满足'} |",
    f"| 效应量 ≥ {BAR} | 是 | {abs(per_tile_delta):.4f} | {'满足' if c3 else '不满足'} |",
    "",
    f"**总判定：{'通过' if ok else '未通过'}。**",
    "",
]
OUT.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
