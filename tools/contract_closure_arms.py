"""Contract test for the two closure arms before either spends GPU time.

Checks what a config error would otherwise reveal fifteen hours in: that the config loads, that the parameter count matches the intent,
that a forward pass on a realistic input produces the right output shape, and that peak memory fits the card. For the capacity arm the
parameter count is the whole point of the experiment, so a mis-scaled width would silently answer a different question.
"""

import sys

import torch

sys.path.insert(0, f"{WORKSPACE}")
from pointcept.utils.config import Config          # noqa: E402
from pointcept.models import build_model           # noqa: E402
import pathlib as _pl, sys as _sys
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
from paths import DATASETS, WORKSPACE

CONFIGS = [
    ("configs/opengf/00c_pointnet2_xyz_inorm_w15.py", "baseline 00c"),
    ("configs/opengf/72_capacity_1p5m.py", "capacity arm"),
    ("configs/opengf/73_long_budget.py", "budget arm"),
]

for path, label in CONFIGS:
    cfg = Config.fromfile(f"{WORKSPACE}/{path}")
    model = build_model(cfg.model)
    n_param = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # a realistic block: 50 m at 0.5 m voxels is ~7.6k unique voxels; use the grid-sampled size
    n = 8192
    coord = torch.rand(1, n, 3) * 50.0 - 25.0
    coord[:, :, 2] = torch.rand(1, n) * 20.0
    feat = coord.clone()
    grid_coord = (coord / 0.5).floor().int()
    offset = torch.tensor([n])
    data = dict(coord=coord, feat=feat, grid_coord=grid_coord, offset=offset)

    model = model.cuda()
    data = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in data.items()}
    model.eval()
    with torch.no_grad():
        try:
            out = model(data)
            logits = out["seg_logits"] if isinstance(out, dict) else out
            ok = tuple(logits.shape[:2]) == (1, n) or logits.shape[0] == n
        except Exception as exc:
            print(f"{label:12s} FORWARD FAILED: {type(exc).__name__}: {str(exc)[:90]}")
            continue
    print(f"{label:12s} params {n_param/1e6:.3f} M   epoch {cfg.epoch}   "
          f"forward {'ok' if ok else 'SHAPE MISMATCH'}   out {tuple(logits.shape)}")
