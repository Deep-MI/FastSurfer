"""Tests for the white matter normalization of N4_bias_correct.py without a segmentation (--rescale with --mask)."""

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

RECON_SURF = Path(__file__).parents[2] / "recon_surf"


@pytest.mark.parametrize("center", [(16, 24, 48), (48, 24, 16), (32, 32, 32)], ids=["low_x", "high_x", "centered"])
@pytest.mark.parametrize("spacing", [(4.0, 4.0, 4.0), (4.0, 4.0, 5.0)], ids=["isotropic", "anisotropic"])
def test_white_matter_is_found_around_the_mask_centroid(monkeypatch, center, spacing):
    """The brain gets the target intensity of 110 wherever it is in the image."""
    monkeypatch.syspath_prepend(RECON_SURF)  # the script imports its neighbour image_io by name
    from N4_bias_correct import get_brain_centroid, normalize_wm_mask_ball

    offsets = np.stack(np.meshgrid(*[np.arange(64)] * 3, indexing="ij"), axis=-1) - center
    brain = np.linalg.norm(offsets * spacing, axis=-1) < 45  # the ball has a radius of 50 mm

    def to_itk(data):
        image = sitk.GetImageFromArray(data.transpose())  # sitk arrays are in zyx order
        image.SetSpacing(spacing)
        return image

    image, mask = to_itk(np.where(brain, 400, 10).astype(np.float32)), to_itk(brain.astype(np.uint8))
    rescaled = normalize_wm_mask_ball(image, mask, centroid=get_brain_centroid(mask))

    np.testing.assert_allclose(sitk.GetArrayFromImage(rescaled).transpose()[brain], 110, atol=1e-2)
