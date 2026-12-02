# =============================================================================
# EXP-04b s3: weighted pair, third seed
# =============================================================================
# Replicate with seed 9876543 instead of 6511342, and nothing else changed.
#
# WHY THIS RUN EXISTS
#   The weighted comparison (04b vs 00c) is the one place where the prior pair may
#   not survive: one seed gives +0.0074, two seeds give +0.0036, and the
#   pre-registered bar is 0.005. That leaves the claim in an unhelpful state --
#   "did not clear the bar" rather than "is zero" -- and the two possibilities mean
#   different things for the paper's practical recommendation. A third seed, giving
#   three seeds on BOTH arms (00c already has s1/s2/s3), makes the seed-level
#   spread measurable instead of assumed.
#
# Only `seed`, `save_path` and the identifying fields differ from 04b. The paired
# tile statistics are computed against 00c at the same seed multiplier, so a
# difference in seeds is never mistaken for a difference in the prior.
# =============================================================================
_base_ = './04b_pointnet2_dz_normal_w15.py'

_exp_id = '04b_s3'
exp_name = 'EXP-04b s3 weighted delta_z+normal, seed 9876543'
save_path = 'exp/opengf_pn2/04b_dz_normal_w15_s3'
exp_tag = 'exp04b_pn2_dz_normal_w15_s3'

# third seed, matching the seed already used for 00c_s3 and 13_s3
seed = 9876543

notes = (
    'EXP-04b replicated with seed 9876543. Together with the original and s2 this '
    'gives three seeds, matching 00c, so the weighted prior-vs-baseline difference '
    'can be stated with a seed-level spread rather than a single number that sits '
    'just under the 0.005 bar.'
)
