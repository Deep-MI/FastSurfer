"""Tests for the bias corrected volume N4_bias_correct.py writes with --out.

run_fastsurfer.sh uses this output (with --uchar) as the T2 of the hypothalamus segmentation.
"""

import os
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

ROOT = Path(__file__).parents[2]
SIZE = 48


@pytest.fixture(scope="module")
def biased_image(tmp_path_factory):
    """A ball of two tissues under a smooth bias field: directory, image data and a mask of the outer tissue."""
    path = tmp_path_factory.mktemp("n4")
    grid = np.stack(np.meshgrid(*[np.linspace(-1, 1, SIZE)] * 3, indexing="ij"), axis=-1)
    radius = np.linalg.norm(grid, axis=-1)
    tissue = np.select([radius < 0.5, radius < 0.85], [60.0, 100.0], 0.0)
    data = (tissue * np.exp(0.45 * grid[..., 0])).astype(np.float32)
    affine = np.diag([4.0, 4.0, 4.0, 1.0])
    nib.save(nib.MGHImage(data, affine), path / "T2.mgz")
    nib.save(nib.MGHImage((radius < 0.85).astype(np.uint8), affine), path / "mask.mgz")
    return path, data, (radius > 0.55) & (radius < 0.8)


@pytest.mark.parametrize("args", [(), ("--uchar",), ("--mask", "mask.mgz")], ids=["keep", "uchar", "mask"])
def test_out_is_bias_corrected(biased_image, args):
    """The intensities of one tissue vary much less in the output than in the input."""
    path, data, one_tissue = biased_image
    subprocess.run(
        [sys.executable, ROOT / "recon_surf" / "N4_bias_correct.py", "--in", "T2.mgz", "--out", "T2_nu.mgz",
         "--shrink", "2", *args],
        cwd=path, env={**os.environ, "PYTHONPATH": str(ROOT)}, check=True,
    )
    corrected = np.asarray(nib.load(path / "T2_nu.mgz").dataobj, dtype=float)

    def variation(image):
        return image[one_tissue].std() / image[one_tissue].mean()

    assert variation(corrected) < 0.5 * variation(data)
