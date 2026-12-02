"""Resolve the paths the tools need, from the environment rather than from this machine.

Twelve of the analysis tools embed absolute paths from the machine the study ran on -- /root/pointcept_data for the datasets and
/mnt/e/Pointcept-main for the code. That is fine for an archive and wrong for a repository, because a reader who clones this cannot use any of
them without editing source.

This module is the intended replacement: each tool should import the roots from here, and a reader sets two environment variables. The tools
were not rewritten, because doing that blind would risk changing behaviour in scripts that produced published numbers; the mapping below is
exact, so a the substitution is mechanical and checkable.

    OPENGF_ROOT   default /root/pointcept_data/autodl-tmp/OpenGF_Processed
    SWISS_ROOT    default /root/pointcept_data/autodl-tmp/Swiss3D_Processed
    EXP_ROOT      default /root/pointcept_data/exp
    REPO_ROOT     default: the parent of this file's directory
"""

import os
import pathlib

DATASETS = pathlib.Path(os.environ.get("POINTCEPT_DATA", "/root/pointcept_data/autodl-tmp"))

OPENGF = pathlib.Path(os.environ.get("OPENGF_ROOT", DATASETS / "OpenGF_Processed"))
SWISS = pathlib.Path(os.environ.get("SWISS_ROOT", DATASETS / "Swiss3D_Processed"))
EXPERIMENTS = pathlib.Path(os.environ.get("EXP_ROOT", DATASETS.parent / "exp"))
REPO = pathlib.Path(os.environ.get("REPO_ROOT", pathlib.Path(__file__).resolve().parent.parent))
WORKSPACE = pathlib.Path(os.environ.get("WORKSPACE_ROOT", REPO.parent))


def check() -> dict:
    """Report which roots exist, so a reader learns about a bad path before a long run does."""
    out = {}
    for name, path in (("OpenGF", OPENGF), ("swissSURFACE3D", SWISS), ("experiments", EXPERIMENTS), ("repo", REPO), ("workspace", WORKSPACE)):
        out[name] = (str(path), path.exists())
    return out


if __name__ == "__main__":
    for name, (path, ok) in check().items():
        print(f"{name:16s} {'ok ' if ok else 'MISSING'}  {path}")
