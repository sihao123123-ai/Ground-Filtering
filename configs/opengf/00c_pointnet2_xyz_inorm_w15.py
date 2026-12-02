# =============================================================================
# EXP-00c  GROUND-RECALL TARGETED, on the NEW baseline
# =============================================================================
# This is the recall experiment, rebuilt on the corrected baseline.
#
# Why the baseline changed
# -----------------------
# 01g (same weighting idea) was built on EXP-01 v2 = XYZ + delta_z prior +
# InstanceNorm. That premise is now disproved: the single-variable control 00b
# showed the delta_z prior has NO reliable benefit and costs 3 points of Ground
# Recall (docs/EXP00_investigation.md 8.5.13). The new main baseline is therefore
#
#     00b = XYZ only + InstanceNorm     Test mIoU 0.8476 / IoU_GR 0.8065
#
# and this config is 00b + class weighting, changing exactly ONE thing.
#
# Why weighting is still the right lever
# --------------------------------------
# Ground Recall is the one metric that has never improved:
#     EXP-00  0.8458   ->   00b  0.8454   ->   EXP-01 v2  0.8154     (target 0.90+)
# 00b's confusion matrix says it is not confused, it is CONSERVATIVE:
#     Ground Precision 0.9460  vs  Recall 0.8454   (4,220,473 missed ground points)
# and it predicts ground for only 33.49% of points when 37.48% truly are ground.
# Class weighting moves exactly that decision threshold.
#
# THE MECHANISM, EXACTLY
# ----------------------
# Weighted argmax  argmax([w0*p0, p1])  is equivalent to thresholding p0 at
#
#     1 / (1 + w0)
#
#     w0 = 1.00 -> 0.500   unweighted, i.e. what 00b already does
#     w0 = 1.50 -> 0.400   <- this config
#     w0 = 2.00 -> 0.333
#
# A lower threshold calls more points ground: Recall up, Precision down.
#
# THE DEGENERATE-TRAP CHECK (mandatory for any weighted CE here)
# -------------------------------------------------------------
# An earlier attempt used frequency weights [1.1964, 0.8590], which made BOTH
# degenerate solutions score EXACTLY 0.5000, so the loss could not tell them
# apart. With [1.5, 1.0]:
#     always ground     : 0.4179 * 1.5 = 0.6269
#     always non-ground : 0.5821 * 1.0 = 0.5821
# They differ, so the loss still has a direction. Note the ordering FLIPS for
# w0 > 1.394 -- all-GROUND becomes the cheaper degenerate solution -- so watch the
# first validation point for collapse to all-ground (IoU_NG near 0, mIoU ~0.4).
#
# BEFORE RUNNING THIS, check tools/scan_weight_recall.py
# -----------------------------------------------------
# That script reuses ALREADY-COMPUTED test probabilities and sweeps w0 to report
# the whole Recall/Precision trade-off curve without training, plus a
# self-check that reproduces the published mIoU. If even the best threshold
# cannot reach 0.90 Recall, this run cannot either (post-hoc is an upper bound)
# and the 13 hours should go elsewhere. Run it first.
# =============================================================================
_base_ = './00_pointnet2_xyz_v2.py'

_exp_id = '00c'
exp_name = 'EXP-00c XYZ + InstanceNorm + class-weighted CE [1.5, 1.0] (recall)'
save_path = 'exp/opengf_pn2/00c_xyz_v2_inorm_w15'
exp_tag = 'exp00c_pn2_xyz_v2_inorm_w15'

# ---------------------------------------------------------------------------
# EXPLICIT, NOT INHERITED
# ---------------------------------------------------------------------------
# This must match 00b exactly apart from the criterion, and `norm_kind='in'` is
# NOT in the inherited 00_pointnet2_xyz_v2.py (that file is the BatchNorm
# baseline). Declaring it here rather than trusting inheritance is the lesson
# from the two `_base_` traps documented in docs/EXP00_investigation.md 8.5.11 --
# omitting it would silently fall back to BatchNorm and reproduce the very
# collapse that 00b fixed.
model = dict(
    backbone=dict(norm_kind='in'),
    criteria=[
        dict(
            type='CrossEntropyLoss',
            loss_weight=1.0,
            ignore_index=-1,
            # [ground, non-ground]; ground argmax threshold 1/(1+1.5) = 0.400
            weight=[1.5, 1.0],
        )
    ],
)

notes = (
    'EXP-00c = 00b (XYZ-only PointNet++ SSG + InstanceNorm; radii 2.50/5.00/8.00, '
    'grid 0.5 m, batch 1, epoch 30/10, seed 6511342) with class-weighted CE '
    '[1.5, 1.0] and NOTHING else. Moves the ground argmax threshold from 0.500 to '
    '0.400 to trade Precision for Recall. Motivation: Ground Recall has never '
    'improved (EXP-00 0.8458 / 00b 0.8454 / EXP-01 v2 0.8154 against a 0.90+ '
    'target) while 00b predicts ground for only 33.49% of points when 37.48% '
    'truly are. Weight pair chosen so the degenerate solutions do NOT tie '
    '(0.6269 vs 0.5821). Pair with tools/scan_weight_recall.py, which gives the '
    'whole threshold curve post-hoc from existing predictions and an upper bound '
    'on what any weighting can achieve.'
)
