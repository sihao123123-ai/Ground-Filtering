# Data

Neither dataset is redistributed here. Both are public; this file says where each comes from, what the
configurations expect on disk, and what the preprocessing does.

## OpenGF

The largest public ALS ground-filtering benchmark: 47.7 km² across nine terrain scenes, 542 M labelled points,
released through OpenDataLab.

- Publisher: <https://opendatalab.com/OpenGF>
- Original data paper: Qin et al., *OpenGF: An Ultra-Large-Scale Ground Filtering Dataset*, CVPRW 2021.

Expected layout, `OPENGF_ROOT` pointing at the processed directory:

```
OpenGF_Processed/
  Train/   14191 blocks, one .pth per block
  Val/       900 blocks
  Test/     4114 blocks
```

Each `.pth` is a dict with `coord` (absolute UTM, metres), `segment` (0 = ground, 1 = non-ground) and the
feature channels the configuration asks for. `tools/` assumes the filenames encode the scene as a prefix
(`T1_*` for Test I), which is what lets the paper report T1-restricted numbers.

Preprocessing, if starting from raw `.laz`: `tools/pdal_supply.py` reports the points-per-block supply, and
`tools/ept_*` handle Entwine Point Tile input. Voxelisation to 0.5 m and block extraction at 50 m with complete
coverage follow Pointcept's OpenGF transform; the parameters are in `configs/opengf/00_pointnet2_xyz_v2.py`,
whose comments document why each value was chosen.

## swissSURFACE3D 2018

Swiss airborne ALS, released by swisstopo as 1 km² tiles in EPSG:2056 with operational ground labels.

- Publisher: <https://www.swisstopo.admin.ch/en/geodata/height/surface3d.html>
- Six tiles were used, in two groups about 25 km apart. Roughly 29 M points and 29 points/m² per tile.

Expected layout:

```
Swiss3D_Processed/
  Train/  1083 blocks
  Val/     361 blocks
  Test/    722 blocks
```

Splits are **by tile**, never by block, so no hillside falls on both sides:

| split | tiles | blocks |
|---|---|---|
| train | 2577-1130, 2578-1157, 2579-1156 | 1,083 |
| val   | 2579-1157 | 361 |
| test  | 2580-1158, 2581-1158 | 722 |

Class mapping to the binary task: class 2 (**ground**) positive; classes 3 (low vegetation), 6 (buildings),
9 (water) and 17 (bridge decks) negative; class 1 (unclassified) dropped, because it is not a label. Water and
bridges are negative deliberately — a bridge deck is a structure and water is not terrain, the same convention
OpenGF uses.

Preparation: `tools/prep_swiss.py` converts the `.las` tiles into blocks; `tools/fix_swiss_splits.py` moves them
into the split directories named above. If your download has different tile names, edit the tile list at the top
of `prep_swiss.py` rather than the configs.

## Licences

Neither licence permits redistributing derived checkpoints, which is why trained weights are not in this
repository. The code here (MIT) carries no such restriction.
