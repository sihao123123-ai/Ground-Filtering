# =============================================================================
# EXP-75  SWISS / WEIGHTED ARM -- does the threshold lever transfer
# =============================================================================
# On OpenGF, class weighting is the single largest lever: 0.8476 -> 0.8753. That result
# rests on the ground class being a minority whose share varies between blocks. The Swiss
# tiles vary far more (28 % to 95 % ground), so the same weight may help more, help less,
# or overshoot on the high-ground tiles.
#
# Everything except the criterion is inherited from EXP-70, so the comparison is
# single-variable against the unweighted baseline on the same split and seed.
# =============================================================================
_base_ = './70_swiss_baseline.py'

_exp_id = '75'
exp_name = 'EXP-75 swissSURFACE3D baseline with class-weighted CE'
save_path = 'exp/swiss_pn2/75_baseline_w15'
exp_tag = 'exp75_swiss_baseline_w15'

model = dict(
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
    'Class-weighted counterpart to EXP-70 on the second dataset. Purpose: test whether the '
    'threshold lever transfers, given that the ground fraction there spans 28-95 % rather '
    'than the narrower range of the first dataset.'
)
