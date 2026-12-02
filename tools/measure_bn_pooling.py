"""Measure what BatchNorm actually averages over, and how much that statistic varies between scenes.

A reviewer argued that BatchNorm1d on [B, C, N] pools over the point dimension, so batch size 1 is not a single-sample estimate. The
code confirms the layers see [B, C, centres, neighbours] and [B, C, N], which means the statistics pool over thousands of values per
block. That makes the mechanism in Finding 2 wrong as stated.

This measures the two quantities that replace it:

  1. how many elements each normalisation pools over with batch size 1, from the layer's own accounting, and
  2. how much the per-block mean and standard deviation of a skewed channel vary across blocks -- the per-scene variance that, rather
     than the element count, is the actual reason the running estimate is a poor fit at evaluation time.

Run against the processed dataset so the numbers describe the data the model saw.
"""

import glob
import os

import numpy as np
import torch
import pathlib as _pl, sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
from paths import DATASETS, WORKSPACE

DATA = f"{DATASETS}/OpenGF_Processed/Train"

# 1) element count: what does BN pool over for one block?
bn2d = torch.nn.BatchNorm2d(64)
x = torch.randn(1, 64, 1024, 16)          # one block, 1024 centres, 16 neighbours each
bn2d.train()
bn2d(x)
print("BatchNorm2d on [1, 64, 1024, 16]:")
print(f"  elements pooled per channel: {1024 * 16:,}  (batch size 1 contributes one scene, not one value)")

bn1d = torch.nn.BatchNorm1d(64)
y = torch.randn(1, 64, 50000)
bn1d.train()
bn1d(y)
print(f"BatchNorm1d on [1, 64, 50000]: elements pooled per channel: {50000:,}")

# 2) per-scene variance of a skewed channel
files = sorted(glob.glob(os.path.join(DATA, "*.pth")))[:60]
means, stds = [], []
for f in files:
    d = torch.load(f, map_location="cpu", weights_only=False)
    z = np.asarray(d["coord"])[:, 2]
    means.append(z.mean())
    stds.append(z.std())
means, stds = np.array(means), np.array(stds)
print(f"\nper-block height (z) over {len(files)} blocks:")
print(f"  block mean:   range {means.min():.2f} .. {means.max():.2f} m   sd across blocks {means.std():.2f}")
print(f"  block std:    range {stds.min():.2f} .. {stds.max():.2f} m   sd across blocks {stds.std():.2f}")
print(f"  ratio of max to min block spread: {stds.max() / max(stds.min(), 1e-6):.1f}x")
print("\nA running average over such blocks is a compromise between distributions that differ by this much,")
print("and evaluation applies that single compromise to every block individually.")
