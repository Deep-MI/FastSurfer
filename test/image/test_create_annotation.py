"""Tests for recon_surf/create_annotation.py, which combines surface labels into an annotation file."""

import subprocess
import sys
from pathlib import Path

import nibabel.freesurfer.io as fs
import numpy as np
import pytest

SCRIPT = Path(__file__).parents[2] / "recon_surf" / "create_annotation.py"


@pytest.mark.parametrize("append", [None, ".thresh"])
def test_create_annotation(tmp_path: Path, append: str | None):
    """The label files named in the color table are combined, --append is optional."""
    # an octahedron
    vertices = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
    faces = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    fs.write_geometry(tmp_path / "lh.white", vertices, faces)
    (tmp_path / "colortable.txt").write_text("0 unknown 25 5 25 0\n1 A 10 20 30 0\n2 B 40 50 60 0\n")
    for name, ids in (("A", [0, 1]), ("B", [2, 3])):
        lines = ["#!ascii label", str(len(ids)), *(f"{i} 0 0 0 0.5" for i in ids)]
        (tmp_path / f"lh.{name}{append or ''}.label").write_text("\n".join(lines) + "\n")

    cmd = [
        sys.executable, SCRIPT, "--hemi", "lh", "--colortab", tmp_path / "colortable.txt", "--labeldir", tmp_path,
        "--white", tmp_path / "lh.white", "--outannot", tmp_path / "lh.test.annot",
    ]
    if append is not None:
        cmd += ["--append", append]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

    labels, _, names = fs.read_annot(tmp_path / "lh.test.annot")
    np.testing.assert_array_equal(labels, [1, 1, 2, 2, 0, 0])
    assert names == [b"unknown", b"A", b"B"]
