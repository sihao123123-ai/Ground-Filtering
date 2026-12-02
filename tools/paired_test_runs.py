#!/usr/bin/env python3
"""Paired per-tile test between TWO arbitrary full-budget runs.

tools/paired_test_priors.py hardcodes the 00b-vs-01v2 pair and a specific set of
printed labels. This generalises it so any two completed runs can be compared,
because pooled and per-tile statistics DISAGREE IN SIGN on this dataset (delta_z:
pooled -0.0051 vs per-tile +0.0120), and a single pooled number is not a result.

Run:
    python tools/paired_test_runs.py \
        --ref exp/opengf_pn2/00c_xyz_v2_inorm_w15 \
        --var exp/opengf_pn2/07b_multiscale_dz_w15 \
        --ref-name 00c --var-name 07b
"""

import argparse
import os
import re
import sys

import numpy as np
import torch

DATA = "autodl-tmp/OpenGF_Processed/Test"
N_BOOT = 4000
SEED = 0


def tile_metrics(run_dir):
    """Per tile: inter/union/target for each class, plus correct and n.

    Columns: 0-2 ground (inter, union, target), 3-5 non-ground, 6-7 correct, n.
    """
    rdir = os.path.join(run_dir, "result")
    preds = sorted(p for p in os.listdir(rdir) if p.endswith("_pred.npy"))
    rows, names = [], []
    for p in preds:
        base = p.replace("_pred.npy", "")
        lbl = os.path.join(DATA, base)
        if not os.path.exists(lbl):
            lbl = os.path.join(DATA, base + ".pth")
        if not os.path.exists(lbl):
            continue
        pred = np.load(os.path.join(rdir, p)).reshape(-1).astype(np.int64)
        d = torch.load(lbl, map_location="cpu", weights_only=False)
        seg = np.asarray(d.get("segment", d.get("label"))).reshape(-1).astype(np.int64)
        seg = np.where(seg == 0, 0, 1)
        n = min(pred.size, seg.size)
        pr, gt = pred[:n], seg[:n]
        row = []
        for c in (0, 1):
            pm, tm = pr == c, gt == c
            row += [int((pm & tm).sum()), int((pm | tm).sum()), int(tm.sum())]
        row += [int((pr == gt).sum()), int(gt.size)]
        rows.append(row)
        names.append(base)
    return np.asarray(rows, dtype=np.int64), names


def pooled(rows, idx=None):
    a = rows if idx is None else rows[idx]
    tp0, un0, tg0 = a[:, 0].sum(), a[:, 1].sum(), a[:, 2].sum()
    iou0 = tp0 / max(un0, 1)
    iou1 = a[:, 3].sum() / max(a[:, 4].sum(), 1)
    rec0 = tp0 / max(tg0, 1)
    # precision = TP / (TP + FP).  FP for the ground class is the ground points the model
    # missed being predicted non-ground: union0 - target0.  The previous version used
    # union1 - target1, which is fn0 (class-1 false positives = ground points called
    # non-ground), so tp0 + fp0 collapsed to tg0 and "prec0" printed exactly rec0 --
    # visible as Prec_GR == Rec_GR on every run.  Found while verifying EXP-03; the
    # verdict statistics (mIoU / IoU_GR / recall) were unaffected, so no published number
    # changes, but the diagnostic column was useless.
    fp0 = a[:, 1].sum() - a[:, 2].sum()
    prec0 = tp0 / max(tp0 + fp0, 1)
    oa = a[:, 6].sum() / max(a[:, 7].sum(), 1)
    return 0.5 * (iou0 + iou1), iou0, iou1, rec0, prec0, oa


def per_tile_miou(rows):
    i0 = rows[:, 0] / np.maximum(rows[:, 1], 1)
    i1 = rows[:, 3] / np.maximum(rows[:, 4], 1)
    return 0.5 * (i0 + i1)


def main():
    global DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--var", required=True)
    ap.add_argument("--ref-name", default="ref")
    ap.add_argument("--var-name", default="var")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--data", default=DATA,
                    help="directory holding the label .pth files for these runs")
    args = ap.parse_args()
    DATA = args.data

    for d in (args.ref, args.var):
        if not os.path.isdir(os.path.join(d, "result")):
            print(f"missing {d}/result")
            return 1

    print("=" * 96)
    print(f"paired test: {args.var_name} - {args.ref_name}   (per tile, "
          f"{args.boot} bootstrap resamples)")
    print("=" * 96)
    r0, names0 = tile_metrics(args.ref)
    r1, names1 = tile_metrics(args.var)
    print(f"  {args.ref_name:<10} {len(r0)} tiles")
    print(f"  {args.var_name:<10} {len(r1)} tiles")
    if len(r0) != len(r1) or names0 != names1:
        print("  !! the two runs were not evaluated on the same tiles -> cannot pair")
        return 1
    for tag, rows in ((args.ref_name, r0), (args.var_name, r1)):
        m = pooled(rows)
        print(f"  {tag:<10} pooled mIoU {m[0]:.4f}  IoU_GR {m[1]:.4f}  "
              f"IoU_NG {m[2]:.4f}  Rec_GR {m[3]:.4f}  Prec_GR {m[4]:.4f}  "
              f"OA {m[5]:.4f}")

    d_tile = per_tile_miou(r1) - per_tile_miou(r0)
    print()
    print(f"1) per-tile sign check ({args.var_name} - {args.ref_name})")
    print(f"   {args.var_name} better : {int((d_tile > 0).sum())} "
          f"({(d_tile > 0).mean():.1%})")
    print(f"   {args.ref_name} better : {int((d_tile < 0).sum())} "
          f"({(d_tile < 0).mean():.1%})")
    print(f"   mean of per-tile mIoU difference : {d_tile.mean():+.5f}   "
          f"median {np.median(d_tile):+.5f}")

    rng = np.random.default_rng(SEED)
    N = len(r0)

    def stats(idx):
        a, b = pooled(r0, idx), pooled(r1, idx)
        return (b[0] - a[0], b[1] - a[1], b[3] - a[3],
                float((per_tile_miou(r1[idx]) - per_tile_miou(r0[idx])).mean()))

    boot = np.empty((args.boot, 4))
    for b in range(args.boot):
        boot[b] = stats(rng.integers(0, N, N))
    point = stats(np.arange(N))
    labels = ["pooled mIoU", "pooled IoU_GR", "pooled Recall_GR",
              "per-tile mean mIoU"]
    print()
    print("2) bootstrap over tiles")
    print(f"   {'statistic':>20} {'point':>10} {'95% CI low':>12} "
          f"{'95% CI high':>12} {'P(>0)':>8}  verdict")
    for j, lab in enumerate(labels):
        lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
        pgt = (boot[:, j] > 0).mean()
        if lo > 0:
            v = f"{args.var_name} better"
        elif hi < 0:
            v = f"{args.ref_name} better"
        else:
            v = "no reliable difference"
        print(f"   {lab:>20} {point[j]:>+10.5f} {lo:>+12.5f} {hi:>+12.5f} "
              f"{pgt:>7.1%}  {v}")

    print()
    print("3) effect-size check against the PRE-REGISTERED rule")
    # The CI verdict above answers "is the sign reliable", not "is this a finding we are
    # allowed to report".  The rule written before any result existed additionally requires
    # |pooled dmIoU| >= 0.005, because the full-Test seed s.d. is 0.0019 and an effect below
    # ~2.6x that cannot be told apart from a lucky seed.  EXP-02 is the case that matters:
    # its interval excludes zero and both aggregations agree in sign, yet +0.00446 is below
    # the bar, so it may be described as real but sub-threshold -- NOT as a validated win.
    THRESH = 0.005
    SEED_SD = 0.0019
    d = point[0]
    tile_d = point[3]
    agree = (d > 0) == (tile_d > 0)
    print(f"   pooled dmIoU        : {d:+.5f}")
    print(f"   |pooled dmIoU|      : {abs(d):.5f}   threshold {THRESH:.3f}   "
          f"{'PASSES' if abs(d) >= THRESH else 'BELOW THRESHOLD'}")
    print(f"   in units of seed s.d.: {abs(d)/SEED_SD:.1f}x  (s.d. {SEED_SD})")
    print(f"   pooled vs per-tile sign agree: {'yes' if agree else 'NO -- aggregations disagree'}")
    if abs(d) >= THRESH and agree:
        print(f"   -> reportable as a {args.var_name} gain")
    elif agree:
        print(f"   -> real but sub-threshold: report the number and say it is below the")
        print(f"      pre-registered effect size; do not promote it to a finding")
    else:
        print(f"   -> not reportable as a gain: the two aggregations disagree in sign")

    print()
    print("4) by scene prefix")
    pref = np.array([re.match(r"(T\d+)_", s).group(1)
                     if re.match(r"(T\d+)_", s) else "?" for s in names0])
    print(f"   {'scene':>6} {'tiles':>6} {args.ref_name:>10} {args.var_name:>10} "
          f"{'d mIoU':>9} {args.ref_name+' Rec':>10} {args.var_name+' Rec':>10}")
    signs = set()
    for sc in sorted(set(pref)):
        ix = np.where(pref == sc)[0]
        a, b = pooled(r0, ix), pooled(r1, ix)
        signs.add(np.sign(b[0] - a[0]))
        print(f"   {sc:>6} {len(ix):>6} {a[0]:>10.4f} {b[0]:>10.4f} "
              f"{b[0]-a[0]:>+9.4f} {a[3]:>10.4f} {b[3]:>10.4f}")
    if len(signs) > 1:
        print("   !! scene directions differ -> the difference is composition-"
              "dependent, report per scene")
    print("=" * 96)
    return 0


if __name__ == "__main__":
    sys.exit(main())
