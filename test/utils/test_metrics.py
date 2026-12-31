import numpy as np
import pytest

from FastSurferCNN.utils.metrics import volume_similarity


@pytest.mark.parametrize(
    "pred_voxels, gt_voxels, expected",
    [(4, 4, 1.0), (2, 6, 0.5), (6, 2, 0.5), (0, 4, 0.0)],
)
def test_volume_similarity(pred_voxels, gt_voxels, expected):
    """1 minus the volume difference relative to the summed volumes, wherever the voxels are."""
    pred, gt = np.zeros((2, 10), dtype=bool)
    pred[:pred_voxels] = True
    gt[-gt_voxels:] = True
    assert volume_similarity(pred, gt) == pytest.approx(expected)
