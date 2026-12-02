# =============================================================================
# EXP-71  CROSS-DATASET PRIOR PAIR -- swissSURFACE3D 2018
# =============================================================================
# Second dataset, prior arm. Inherits EXP-04 verbatim -- the pair that produced
# the +0.0205 / interaction +0.0212 result on the first dataset: relative height
# plus surface normal, injected as extra input channels, InstanceNorm backbone,
# same radii, grid, batch size, seed and loss.
#
# Only data_root, epoch and the bookkeeping keys differ, and they differ in exactly
# the same way as in EXP-70 so the two arms remain a one-variable comparison on the
# new source. The `data` override is needed for the same reason as in EXP-70: the
# parent config already substituted its own data_root into the `data` dict.
# =============================================================================
_base_ = './04_pointnet2_dz_normal.py'

_exp_id = '71'
exp_name = 'EXP-71 swissSURFACE3D + relative height + normal'
save_path = 'exp/swiss_pn2/71_dz_normal'
exp_tag = 'exp71_swiss_dz_normal'

epoch = 50
eval_epoch = 10

_SWISS_ROOT = '/root/pointcept_data/autodl-tmp/Swiss3D_Processed'
data = dict(
    num_classes=2,
    train=dict(data_root=_SWISS_ROOT),
    val=dict(data_root=_SWISS_ROOT),
    test=dict(data_root=_SWISS_ROOT),
)

notes = (
    'Cross-dataset arm 2/2. Identical to EXP-04 (relative height + surface '
    'normal) except data_root and schedule. Compared against EXP-70 on the same '
    'source and protocol, this answers whether the +0.0205 pair effect reproduces '
    'outside the dataset it was found on.'
)
