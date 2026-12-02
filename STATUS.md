# Repository status

Skeleton assembled from the working tree on 2026-12-01. It is not yet publishable; these are the steps left.

## Blocking

- [ ] **Fill the authors** in `CITATION.cff`, `README.md` and the CRediT statement in the paper.
- [ ] **Create the repository** (an empty one, no README) on GitHub or Gitee, then paste the URL into the paper's code-availability section,
      which currently promises a location without naming one.
- [ ] **Replace absolute paths.** Twelve tools embed `/root/pointcept_data` and `/mnt/e/Pointcept-main`:

      check_table_columns.py  contract_closure_arms.py  dtm_surface_compare.py  dz_arm_three_seeds.py
      fix_swiss_splits.py     interaction_seeds.py      measure_bn_pooling.py   multicomp_correction.py
      pdal_supply.py          prep_swiss.py             swiss_verdict.py        tile_paired_weighted.py

      `tools/paths.py` provides the roots; each tool needs its literals swapped for imports from it. Left undone
      deliberately rather than done blind, because these scripts produced published numbers and a mechanical edit that
      changes behaviour would be worse than an obvious path error.

## Should decide

- [ ] Whether to ship the per-tile predictions that back Section 8.6. They are large (`n x 1` per tile, 4114 tiles) but
      they are what makes the elevation-error table recomputable without training.
- [ ] Whether `requirements.txt` should pin Pointcept by commit, since the configs inherit from its runtime and an
      unpinned dependency can change the effective learning-rate schedule.
- [ ] A smoke test: clone into a clean directory, set the two environment variables, run `python tools/paths.py`, then
      one analysis on a two-tile subset.
