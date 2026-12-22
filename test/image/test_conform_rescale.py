"""Tests for the robust intensity range that conform rescales to uchar with (getscale)."""

import nibabel as nib
import numpy as np
import pytest

from FastSurferCNN.data_loader.conform import conform, getscale


@pytest.fixture
def head() -> np.ndarray:
    """A cube of intensities between 10 and 100 in a zero background."""
    data = np.zeros((48, 48, 48), dtype=np.float32)
    data[8:40, 8:40, 8:40] = np.random.default_rng(0).uniform(10, 100, (32, 32, 32))
    return data


def test_getscale_clips_the_brightest_voxels(head):
    data = head.copy()
    data[0, 0, :5] = 1000.
    src_min, scale = getscale(data, 0, 255)
    assert src_min == 0.
    # 1000 bins of width 1, the upper limit is two bins below the 99.9th percentile of the non-zero voxels
    assert 255 / scale == pytest.approx(98.)


@pytest.mark.parametrize("outlier", [6e4, 1e5, 1e6])
def test_getscale_outliers_far_above_the_head(head, outlier):
    # all non-zero voxels but the outliers fall into the lowest of the 1000 bins, so the upper limit falls to the
    # lowest bin edge, and the intensities are kept as they are
    data = head.copy()
    data[0, 0, :5] = outlier
    src_min, scale = getscale(data, 0, 255)
    assert (src_min, scale) == (0., 1.)

    conformed = np.asanyarray(conform(nib.Nifti1Image(data, np.eye(4)), img_size=48).dataobj)
    assert np.count_nonzero(conformed) >= np.count_nonzero(head)
