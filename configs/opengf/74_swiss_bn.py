# =============================================================================
# EXP-74  SWISS / BATCHNORM ARM -- does the collapse transfer to the second dataset
# =============================================================================
# The batch-normalisation failure is the second finding on OpenGF: with a skewed input
# channel, eval-mode predictions collapse to a constant while training loss keeps falling,
# and InstanceNorm removes it. EXP-70 on swissSURFACE3D already runs InstanceNorm, so this
# arm supplies the BatchNorm counterpart. Three outcomes are possible and all are
# informative: the collapse reproduces (the failure is a property of the framework),
# it does not (the failure needs something specific to OpenGF), or it reproduces only
# partially (some scenes collapse).
#
# Everything except norm_kind is inherited from EXP-70, including the schedule, the seed
# and the split, so this is single-variable.
# =============================================================================
_base_ = './70_swiss_baseline.py'

_exp_id = '74'
exp_name = 'EXP-74 swissSURFACE3D baseline with BatchNorm'
save_path = 'exp/swiss_pn2/74_baseline_bn'
exp_tag = 'exp74_swiss_baseline_bn'

model = dict(backbone=dict(norm_kind='bn'))

notes = (
    'BatchNorm counterpart to EXP-70 on the second dataset. Purpose: test whether the '
    'channel-triggered eval-mode collapse transfers across datasets, or whether it needs '
    'something specific to OpenGF.'
)
