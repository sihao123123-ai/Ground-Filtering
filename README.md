# What Actually Limits PointNet++ Ground Filtering?

Code, configurations and derived metrics for a controlled diagnostic study of ALS ground filtering on
[OpenGF](https://opendatalab.com/OpenGF) and [swissSURFACE3D](https://www.swisstopo.admin.ch/).

This repository contains **no point-cloud data**. Both datasets are public and are downloaded from their
publishers by the scripts described in [`data/README.md`](data/README.md). What is here is everything needed
to turn those datasets into the numbers in the paper: the configurations, the preprocessing, and the analysis
tools that convert saved per-tile predictions into the reported tables.

## What the paper claims

Four findings, each from a single-variable control, plus six retracted claims recorded in an appendix:

1. **Ball-query radii must scale with block size**, not with point spacing. Transplanting the reference
   configuration to 50 m blocks degenerates the network to the per-tile majority class.
2. **Batch-size-1 normalisation fails conditionally.** Statistics come from one scene, and adding one skewed
   input channel collapses eval-mode predictions to the constant all-non-ground solution while the training
   loss keeps falling. InstanceNorm removes the collapse.
3. **The decision threshold is the largest single lever where ground is the minority class.** Weighting raises
   mIoU 0.8476 → 0.8753; the textbook frequency weight is loss-optimal only under calibrated posteriors, and
   the lever reverses sign where ground is the majority.
4. **Local terrain priors are super-additive in pairs**, the pair effect replicates on a second ALS source
   (+0.0318 mIoU on swissSURFACE3D), and the injection interface decides whether the gain is realised.

Plus: capacity and budget together explain about 12 % of the gap to the published OpenGF number, and a mapping
from classification error to elevation error.

```bash
git clone https://github.com/sihao123123-ai/Ground-Filtering.git
```

## Layout

```
configs/          configurations for every run cited, one per experiment ID
tools/            data preparation and analysis; each writes the numbers a table reports
results/          derived metrics (JSON) that back the elevation-error section
docs/REPRODUCE.md the order to run things in, and what each step should print
data/README.md    where the two datasets come from and how to point the configs at them
```

## Environment

The runs used Pointcept on Python 3.10 with PyTorch 2.5 and CUDA 12.4:

```bash
conda create -n pointcept python=3.10 -y
conda activate pointcept
pip install -r requirements.txt
```

Pointcept itself is a dependency, not vendored here: install it following
[its instructions](https://github.com/Pointcept/Pointcept) and make it importable (`PYTHONPATH`), because the
configurations inherit from its default runtime.

## Minimal example

```bash
# 1. point the config at your copy of OpenGF
export OPENGF_ROOT=/path/to/OpenGF_Processed

# 2. train the headline configuration (about 14 GPU-hours on one A100)
PYTHONPATH=. python tools/train.py --config-file configs/opengf/00c_pointnet2_xyz_inorm_w15.py

# 3. turn its per-tile predictions into the paper's paired numbers
PYTHONPATH=. python tools/paired_test_runs.py \
    --run-a exp/opengf_pn2/00c_w15_rerun_s1 \
    --run-b exp/opengf_pn2/00b_xy_inorm_w20
```

## Reproducing the tables

[`docs/REPRODUCE.md`](docs/REPRODUCE.md) lists, for each table and figure, the command that produces it and
the value it should print. Two of those checks (the paired prior effect and the Swiss replication) are the ones
worth running first, because they exercise the whole pipeline end to end.

## What is deliberately absent

- **Trained weights.** The dataset licences do not permit redistributing derived checkpoints. The four headline
  configurations can be retrained from the released configs; the paper reports their expected scores so a
  reader can confirm a run went correctly.
- **Predictions.** Large, and derivable: each is `n × 1` per tile from a released configuration.
- **Revision-history scripts.** The working tree contained roughly a hundred single-purpose patchers used while
  correcting the manuscript. They are history, not method, and were left out.

## Citing

If you use this code, please cite the paper (see [`CITATION.cff`](CITATION.cff)) and the two datasets.

## Licence

Code: MIT (see [`LICENSE`](LICENSE)). The datasets keep their own licences — OpenGF under its OpenDataLab terms,
swissSURFACE3D under swisstopo's open-data terms — and neither is redistributed here.
