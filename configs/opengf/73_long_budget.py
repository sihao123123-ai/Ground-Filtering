# =============================================================================
# EXP-73  BUDGET ARM -- the same recipe with three times the schedule
# =============================================================================
# WHY THIS RUN EXISTS
#   Paired with EXP-72 (capacity) this separates the two candidate explanations for the
#   gap to the published OpenGF number: a wider network versus a longer one.
#
# WHAT CHANGES
#   epoch 30 -> 90, i.e. 1,277,190 steps instead of 425,730. Everything else is 00c,
#   including the seed, so the comparison against 00c is single-variable in budget.
#
# COST
#   About three times a normal run, roughly 43 GPU-hours. Chained after EXP-72 so the two
#   do not contend for the card.
# =============================================================================
_base_ = './00c_pointnet2_xyz_inorm_w15.py'

_exp_id = '73'
exp_name = 'EXP-73 budget arm: 00c recipe trained for 90 epochs'
save_path = 'exp/opengf_pn2/73_long_budget'
exp_tag = 'exp73_long_budget'

epoch = 90
eval_epoch = 10

notes = (
    'Budget arm for the published-gap question. Identical to 00c except the schedule, '
    'which triples from 425,730 to 1,277,190 steps. Compared against 00c it isolates '
    'budget; compared against EXP-72 it isolates capacity.'
)
