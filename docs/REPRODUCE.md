# Reproducing the reported numbers

Each entry names the artefact, the command, and the value it should print. Run order matters only where an
entry consumes predictions from an earlier one.

## 0. Data

See [`data/README.md`](../data/README.md). Both datasets are public; nothing is redistributed.

## 1. The receptive-field rule (Section 4, Figure 1)

```bash
python tools/measure_bn_pooling.py          # sanity check on layer shapes, not a result
```

The radius sweep itself ran on 20 training tiles with 10 held out; its numbers are in the configs' comments
and in Table 1 of the paper. This is a *screening* stage: it establishes the sign of the effect, not its size.

## 2. The normalisation collapse (Section 5)

```bash
PYTHONPATH=. python tools/train.py --config-file configs/opengf/00_pointnet2_xyz_v2.py   # BatchNorm arm
PYTHONPATH=. python tools/train.py --config-file configs/opengf/00c_pointnet2_xyz_inorm_w15.py  # InstanceNorm
```

Expected: the BatchNorm arm shows `IoU_GR` exactly `0.0000` at three logged steps; the InstanceNorm arm does not.
Section 5.1 explains why the statistics are per-scene rather than per-observation, with the counts.

## 3. The threshold lever (Section 6)

```bash
PYTHONPATH=. python tools/paired_test_runs.py \
  --run-a exp/opengf_pn2/00c_w15_rerun_s1 --run-b exp/opengf_pn2/00b_xy_inorm_w20
```

Expected: pooled mIoU `0.8730` against `0.8476`-class baseline, paired gain about `+0.0257`, and the trained
frequency weight (`w0 = 1.392868`) scoring `0.8686`, i.e. `0.0067` *worse* than the swept weight.

## 4. The prior pair and the cross-dataset replication (Sections 7, 8.5)

```bash
# OpenGF: pair against baseline, per tile
PYTHONPATH=. python tools/paired_test_runs.py \
  --run-a exp/opengf_pn2/00c_w15_rerun_s1 --run-b <dz_normal_run>

# swissSURFACE3D
PYTHONPATH=. python tools/swiss_verdict.py
```

Expected: per-tile `+0.0205` on OpenGF and `+0.0318` `[+0.0299, +0.0337]` on the Swiss tiles, better on 92.1 %
of blocks. Two further Swiss mechanisms: BatchNorm costs `0.0277` pooled, weighting costs `0.0091` and reverses sign.

## 5. Multiplicity (Section 9.2)

```bash
python tools/multicomp_correction.py
```

Expected: 36 distinct intervals, 31 excluding zero uncorrected, 25 surviving Holm, 31 surviving Benjamini-Hochberg.

## 6. Capacity and budget (Section 8.4)

```bash
PYTHONPATH=. python tools/train.py --config-file configs/opengf/72_capacity_1p5m.py   # 1.694 M parameters
PYTHONPATH=. python tools/train.py --config-file configs/opengf/73_long_budget.py    # 3x schedule
python tools/three_arm_compare.py
```

Expected: T1 `IoU_GR` `0.8732` / `0.8756` / `0.8788` for the three arms. Note the schedule caveat: the framework
computes `total_steps` as `len(loader) * eval_epoch`, omitting the loop factor, so the cosine floor arrives
early. All runs share it, which is what keeps them comparable, but the budget arm spent most extra steps at the
minimum learning rate.

## 7. Classification error to elevation error (Section 8.6)

```bash
python tools/dtm_surface_compare.py
```

Expected: median difference `+0.025 m`, RMSE `1.99 m`, LE95 `3.96 m`, hole rate `5.9 %` over 400 tiles. Reference
surface comes from the same labels used for training and evaluation — a conversion, not an accuracy assessment.

## Two checks worth running first

`tools/paired_test_runs.py` on the prior pair and `tools/swiss_verdict.py` together exercise loading labels,
aligning tiles, computing confusion matrices and paired intervals. If those reproduce, the pipeline is sound and
the remaining entries are variations on it.
