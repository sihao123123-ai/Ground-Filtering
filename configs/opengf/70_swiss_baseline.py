# =============================================================================
# EXP-70  CROSS-DATASET BASELINE -- swissSURFACE3D 2018
# =============================================================================
# Second dataset, fixed baseline arm. Inherits the whole controlled pipeline from
# EXP-00b (XYZ-only PointNet++ SSG, InstanceNorm, sa_radii 2.5/5.0/8.0, grid 0.5 m,
# batch 1, unweighted CE, seed 6511342) and changes only:
#
#   data_root   OpenGF_Processed  ->  Swiss3D_Processed
#   epoch       30                ->  45   (the second dataset is 13x smaller:
#                                          1,083 training blocks vs 14,191, so 30
#                                          epochs would be 32k steps against
#                                          425k -- too few to train either arm
#                                          fairly. 90 epochs gives ~97k steps.)
#   save_path / exp_tag / exp_name
#
# The nested `data` override is deliberate. `data_root` is a module-level variable
# that the parent already substituted into its own `data` dict at load time, so
# redefining the variable alone would leave the old path baked in.
#
# Data: 6 tiles of swissSURFACE3D 2018 (EPSG:2056), tiled to complete 50 m blocks,
# class 2 = ground, classes 3/6/9/17 = non-ground, class 1 dropped. Splits are by
# tile: Train 2577-1130 / 2578-1157 / 2579-1156, Val 2579-1157,
# Test 2580-1158 / 2581-1158.
# =============================================================================
_base_ = './00b_pointnet2_xyz_inorm.py'

_exp_id = '70'
exp_name = 'EXP-70 swissSURFACE3D baseline (XYZ + InstanceNorm)'
save_path = 'exp/swiss_pn2/70_baseline'
exp_tag = 'exp70_swiss_baseline'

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
    'Cross-dataset arm 1/2. Identical pipeline to EXP-00b except data_root and a '
    'longer schedule (90 epochs) because the second dataset is 13x smaller. '
    'Purpose: measure whether the prior pair reproduces on an independent '
    'source, swissSURFACE3D 2018 (Swiss airborne ALS, EPSG:2056, 1 km tiles).'
)
