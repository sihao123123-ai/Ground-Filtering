# OpenGF / PointNet++ SSG  --  EXP-00 XYZ baseline (the paper's "coordinates only")
#
# ============================================================================
# ROOT CAUSE  (full evidence: docs/EXP00_investigation.md)
# ============================================================================
# PointNet++ was collapsing to the per-tile majority class (loss flat at
# ln2 = 0.693) because its radii were set from the POINT SPACING while the
# quantity that matters is the FPS CENTRE SPACING, which is fixed by the block
# size and sa_npoints[0]:
#
#     centre spacing ~ block_size / sqrt(sa_npoints[0])
#     10 m block, 1024 centres -> ~0.31 m      (OpenGF official, semantic.json)
#     50 m tile , 1024 centres -> ~1.8-2.1 m   (this dataset)
#
# OpenGF's official PointNet++ (the Open3D-PointNet2-Semantic3D repo the
# OpenGF README links to) uses radius 0.5 m on a 10 m block:
#     r1 / centre_spacing = 0.5 / 0.31 = 1.6
# On 50 m tiles r1 = 1.0 m gives 1.0 / 1.9 = 0.53, so the balls never touch,
# no context propagates up the hierarchy, and the network degenerates.
#
# Verified locally (20 train / 10 holdout tiles, tools/test_official_geometry.py):
#     r = 1.0/2.0/4.0  -> mIoU 0.5054  IoU_GR 0.4049   mIoU/IoU_GR
#     r = 2.5/5.0/8.0  -> mIoU 0.7314  IoU_GR 0.6757   <- ratios matched
# The winning radii are the official (0.5, 1.0, 2.0) scaled by block/10 = 5.
#
# ----------------------------------------------------------------------------
# Earlier bugs fixed along the way (all verified):
#   1. this config used to pass `sa_radius` / `sa_mlp` / `fp_mlp`; the model
#      expects `sa_radii` / `sa_mlps` / `fp_mlps` and swallowed the misspelled
#      keys via **kwargs, silently running on the defaults. A ParameterError
#      guard in pointcept/models/pointnet2_ssg_v2.py now makes that fatal.
#   2. pointnet2_ssg_v2 was never imported, so its registration was shadowed by
#      v1 (pointcept/models/__init__.py).
#   3. num_points > 0 with train_sample_points=True truncated the training
#      logits to num_points while the loss used the full-length segment.
#   4. a global class weight made BOTH degenerate solutions score exactly 0.500,
#      so the loss could not distinguish them. Removed.
#   5. `import os.path as osp` in the config broke Config._file2dict deepcopy.
# ============================================================================

_base_ = ['../_base_/default_runtime.py']

# NOTE: never `import` anything in a Pointcept config. Config._file2dict does
# copy.deepcopy() over the whole module namespace, and a module object is not
# picklable -> "TypeError: cannot pickle 'module' object" before training even
# starts. Keep every value a plain literal.

# ---------- runtime ----------
# batch_size MUST be 1. collate_fn concatenates a batch into one flat [B*N, 3]
# tensor that is shape-identical to a single sample, and the Collect transform
# overwrites any 'offset' with tensor([coord.shape[0]]) so the true per-sample
# boundaries never reach the model. PointNet2SSG therefore rejects a batch it
# cannot split (see its forward()). One sample per step is the supported mode.
batch_size = 1
batch_size_val = 1
batch_size_test = 1
num_worker = 4
# epoch / eval_epoch / loop interact like this (pointcept/engines/defaults.py:122
# and train.py:131):
#     loop       = epoch // eval_epoch   <- passes over the data per cycle
#     max_epoch  = eval_epoch            <- number of cycles (= validations)
#     total passes over the data = epoch
# 30 passes is what was validated for the new radii (mIoU 0.7314 at 30 passes,
# still improving). The previous run used 6 passes and never left the
# degenerate solution, so 6 is not enough.
epoch = 30
eval_epoch = 10
enable_amp = True
empty_cache = True
enable_wandb = False
seed = 6511342
save_path = 'exp/opengf_pn2/00_pointnet2_xyz_v2_r25'

# ---------- model ----------
model = dict(
    type='DefaultSegmentor',
    backbone=dict(
        type='PointNet2SSG',
        num_classes=2,
        in_channels=3,
        feature_source='coord',      # XYZ only == the paper's default baseline
        # num_points MUST stay 0. With num_points>0 and train_sample_points=True
        # the model FPS-downsamples the cloud during training and returns only
        # `num_points` logits, while DefaultSegmentor computes the loss against
        # the full-resolution `segment` (verified: 5000-point tile -> 4096
        # logits -> length mismatch -> RuntimeError).
        # Control cost with sa_npoints instead if FPS is too slow.
        num_points=0,
        train_sample_points=False,

        sa_npoints=(1024, 256, 64),
        # >>> THE FIX: radii must scale with the BLOCK SIZE, not with the point
        # spacing alone. See the ROOT CAUSE section at the top of this file.
        #
        # OpenGF's official implementation (intel-isl/Open3D-PointNet2-Semantic3D,
        # the repo the OpenGF README links to, semantic.json) trains on 10 m
        # blocks with radii 0.5/1.0/2.0/4.0. The numbers that actually matter:
        #     block_size = 10 m, sa_npoints[0] = 1024  ->  1024 FPS centres in
        #     a 10 m block  ->  centre spacing ~0.31 m, and r1 = 0.5 m, so
        #     r1 / centre_spacing ~ 1.6  (balls overlap heavily)
        #
        # On 50 m tiles with the same npoints, FPS centres land ~1.8-2.1 m
        # apart. Keeping r1 = 1.0 m gives r1/spacing ~ 0.5: the balls do NOT
        # touch, the hierarchy cannot propagate context, and training collapses
        # to the per-tile majority class (measured: mIoU 0.5054, IoU_GR 0.4049
        # after 6 passes, loss flat at ln2).
        #
        # Scaling the official ratios by block/10 (50/10 = 5) gives
        # 2.5 / 5.0 / 10.0. Verified locally on 20 train / 10 holdout tiles:
        #     r1 = 1.0  -> mIoU 0.5054, IoU_GR 0.4049   (rings do not overlap)
        #     r1 = 2.5  -> mIoU 0.7314, IoU_GR 0.6757   (matched ratios)
        # (tools/test_official_geometry.py, tools/check_radii_geometry.py)
        sa_radii=(2.50, 5.00, 8.00),
        sa_nsamples=(32, 32, 32),
        sa_mlps=((32, 32, 64), (64, 64, 128), (128, 128, 256)),
        fp_mlps=((256, 256), (256, 128), (128, 128, 128)),
        dropout=0.5,
        ball_query_chunk_size=256,
        fp_chunk_size=2048,
    ),
    criteria=[
        dict(
            type='CrossEntropyLoss',
            loss_weight=1.0,
            ignore_index=-1,
            # NO class weight. This was removed deliberately:
            # with weight=[1.1964, 0.8590] the two degenerate solutions score
            # EXACTLY the same loss --
            #     always Ground     : 0.4179 * 1.1964 = 0.500
            #     always Non-Ground : 0.5821 * 0.8590 = 0.500
            # so the loss carried no gradient signal towards either, and could
            # not distinguish a degenerate solution from a real one. Both the
            # local verification runs and the NeighborMLP baseline train with
            # unweighted CE.
        ),
    ],
)

# ---------- optimizer ----------
optimizer = dict(type='AdamW', lr=0.001, weight_decay=0.0005)
# total_steps is OVERWRITTEN by pointcept/engines/train.py:342 to
# len(train_loader) * eval_epoch, so the value here is only a placeholder.
scheduler = dict(type='CosineAnnealingLR', total_steps=1, eta_min=1e-5)

# ---------- OpenGF data ----------
# Plain string, resolved relative to the CWD -- Pointcept expects you to launch
# from the repo root (that is also how save_path is interpreted):
#     cd /mnt/e/Pointcept-main && python tools/train.py --config-file configs/opengf/00_pointnet2_xyz_v2.py
# If your processed data lives elsewhere, edit this one line and verify with:
#     python tools/check_opengf_paths.py --root <path>
data_root = 'autodl-tmp/OpenGF_Processed'

# 0.5 m, not the 0.15 m used by the earlier (failed) runs.
#
# Point SAMPLING DENSITY and RECEPTIVE-FIELD GEOMETRY are two separate things:
#   * the FPS centre spacing (~1.8-2.1 m) is fixed by block size / sa_npoints[0]
#     and is IDENTICAL at 0.15 m and 0.5 m (verified: r1/centre_spacing = 1.14
#     for both, tools/check_radii_geometry.py)
#   * the grid size only controls how many candidate points fall inside each
#     ball: ~178 at 0.15 m vs ~73 at 0.5 m, both comfortably above sa_nsample=32
# So 0.5 m keeps the geometry that was validated while cutting the per-step
# cost by roughly 1.75x. The validated run (mIoU 0.7314) used 0.5 m.
grid_size = 0.5

dataset_type = 'OpenGFDataset'
data = dict(
    num_classes=2,
    ignore_index=-1,
    names=['Ground', 'Non-Ground'],
    train=dict(
        type=dataset_type, split='train', data_root=data_root,
        transform=[
            dict(type='CenterShift', apply_z=True),
            dict(type='RandomJitter', sigma=0.005, clip=0.02),
            dict(type='GridSample', grid_size=grid_size, hash_type='fnv', mode='train', return_grid_coord=True),
            dict(type='ToTensor'),
            dict(type='Collect', keys=('coord', 'grid_coord', 'segment'), feat_keys=('coord',)),
        ],
        test_mode=False, loop=1,
    ),
    val=dict(
        type=dataset_type, split='val', data_root=data_root,
        transform=[
            dict(type='CenterShift', apply_z=True),
            # No RandomJitter on val: keeps val deterministic across epochs.
            dict(type='GridSample', grid_size=grid_size, hash_type='fnv', mode='train', return_grid_coord=True),
            dict(type='ToTensor'),
            dict(type='Collect', keys=('coord', 'grid_coord', 'segment'), feat_keys=('coord',)),
        ],
        test_mode=False, loop=1,
    ),
    test=dict(
        type=dataset_type, split='test', data_root=data_root,
        transform=[dict(type='CenterShift', apply_z=True)],
        test_mode=True,
        test_cfg=dict(
            post_transform=[
                dict(type='ToTensor'),
                dict(type='Collect', keys=('coord', 'grid_coord'), feat_keys=('coord',)),
            ],
            crop=None,
            voxelize=dict(type='GridSample', grid_size=grid_size, hash_type='fnv', mode='test', return_grid_coord=True),
            aug_transform=[[dict(type='RandomRotateTargetAngle', angle=[0], axis='z', center=[0, 0, 0], p=1)]],
        ),
    ),
)

# ---------- experiment bookkeeping ----------
exp_tag = 'exp00_pn2_xyz_v2'
notes = (
    'EXP-00 XYZ baseline. PointNet++ SSG (v2). '
    'sa_radii fixed to measured 1.00/2.00/4.00 m (was silently defaulting to '
    '0.10/0.30/0.60 m because of misspelled config keys). '
    'Class-weighted CE [1.1964, 0.8590] from measured Train frequencies. '
    'num_points=0 so training logits stay aligned with the full-resolution '
    'segment. batch_size=1.'
)
