"""Tests for the minimum image size that ``img_size="auto"`` conforms to.

``--img_size auto`` makes the target a cube whose side is the largest of the per-dimension voxel
counts, and 256 is the floor, as the ``--img_size`` help text and FreeSurfer's ``MRIfindMinSize``
both state. An acquisition finer than 1 mm whose matrix is smaller than 256 in every direction has
voxel counts below the floor, so these tests cover the sizes that the floor is there to raise.
"""

import nibabel as nib
import numpy as np
import pytest

from FastSurferCNN.data_loader.conform import conform, conformed_vox_img_size

MIN_DIMENSION = 256
# the threshold run_fastsurfer.sh passes, so a voxel size above it conforms to 1 mm instead
THRESHOLD_1MM = 0.95


def make_image(shape, vox_size, file_type=nib.MGHImage):
    """An empty cube of `shape` voxels at `vox_size` mm, centred on the origin."""
    affine = np.diag([*vox_size, 1.0])
    affine[:3, 3] = [-0.5 * n * v for n, v in zip(shape, vox_size, strict=True)]
    return file_type(np.zeros(shape, dtype=np.uint8), affine)


def cube(side, vox_size):
    """An isotropic cube, as a (shape, zooms) pair."""
    return (side,) * 3, (vox_size,) * 3


@pytest.mark.parametrize(
    ("side", "vox_size"),
    [(224, 0.8), (192, 0.9), (160, 0.7), (128, 0.5)],
    ids=["224@0.8mm", "192@0.9mm", "160@0.7mm", "128@0.5mm"],
)
def test_img_size_auto_raises_small_matrix_to_minimum(side, vox_size):
    """A sub-millimetre matrix smaller than 256 in every direction conforms up to 256."""
    shape, zooms = cube(side, vox_size)
    _, target_img_size = conformed_vox_img_size(
        make_image(shape, zooms),
        vox_size="min",
        img_size="auto",
        threshold_1mm=THRESHOLD_1MM,
    )
    assert tuple(target_img_size) == (MIN_DIMENSION,) * 3


@pytest.mark.parametrize(
    ("side", "vox_size", "expected"),
    [(320, 0.8, 320), (256, 0.8, 256), (256, 1.0, 256)],
    ids=["320@0.8mm", "256@0.8mm", "256@1.0mm"],
)
def test_img_size_auto_keeps_matrix_at_or_above_minimum(side, vox_size, expected):
    """A matrix already at or above 256 keeps its own voxel count."""
    shape, zooms = cube(side, vox_size)
    _, target_img_size = conformed_vox_img_size(
        make_image(shape, zooms),
        vox_size="min",
        img_size="auto",
        threshold_1mm=THRESHOLD_1MM,
    )
    assert tuple(target_img_size) == (expected,) * 3


def test_conform_pads_small_matrix_to_minimum():
    """The conformed volume itself is 256 cubed, not only the computed target size."""
    shape, zooms = cube(224, 0.8)
    conformed = conform(
        make_image(shape, zooms),
        vox_size="min",
        img_size="auto",
        threshold_1mm=THRESHOLD_1MM,
        rescale=None,
    )
    assert conformed.shape == (MIN_DIMENSION,) * 3
    assert np.allclose(conformed.header.get_zooms()[:3], 0.8)
