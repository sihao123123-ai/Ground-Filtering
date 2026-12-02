# =============================================================================
# EXP-72  CAPACITY ARM -- the same recipe with a ~1.5 M backbone
# =============================================================================
# WHY THIS RUN EXISTS
#   The published OpenGF PointNet++ result reports IoU_GR 0.9468 on T1; this work
#   reports 0.8720 under its own protocol. Two candidate explanations have never been
#   separated: the capacity of the backbone, and the training budget. This run varies
#   capacity alone -- same data, same schedule, same seed, same criterion, wider
#   layers.
#
# WHAT IS HELD FIXED
#   Everything from 00c: weighted CE [1.5, 1.0], InstanceNorm, sa_radii (2.5, 5.0, 8.0),
#   sa_npoints (1024, 256, 64), sa_nsamples 32, grid 0.5 m, batch 1, 30 epochs over 10
#   cycles (425,730 steps), seed 6511342.
#
# WHAT CHANGES
#   sa_mlps and fp_mlps only, scaled by roughly 1.8x per layer, which multiplies the
#   parameter count by about 3.4x. The contract test reports the exact figure before
#   training; if it lands far from 1.5 M the widths are wrong and the run should not start.
# =============================================================================
_base_ = './00c_pointnet2_xyz_inorm_w15.py'

_exp_id = '72'
exp_name = 'EXP-72 capacity arm: 00c recipe with a ~1.5 M backbone'
save_path = 'exp/opengf_pn2/72_capacity_1p5m'
exp_tag = 'exp72_capacity_1p5m'

model = dict(
    backbone=dict(
        norm_kind='in',
        sa_mlps=((64, 64, 128), (128, 128, 256), (256, 256, 512)),
        fp_mlps=((512, 512), (512, 256), (256, 256, 256)),
    ),
    criteria=[
        dict(
            type='CrossEntropyLoss',
            loss_weight=1.0,
            ignore_index=-1,
            weight=[1.5, 1.0],
        )
    ],
)

notes = (
    'Capacity arm for the published-gap question. Identical to 00c except layer widths, '
    'which raise the parameter count from 0.435 M to approximately 1.5 M. Compared against '
    '00c it isolates capacity; compared against EXP-73 it isolates budget.'
)
