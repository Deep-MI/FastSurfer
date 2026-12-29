"""Tests for the white matter normalization of N4_bias_correct.py without a segmentation (--rescale with --mask)."""

from pathlib import Path

import nibabel as nib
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


@pytest.mark.parametrize("suffix", [".mgz", ".nii.gz"])
def test_talairach_origin_is_found_in_the_image(monkeypatch, tmp_path, suffix):
    """The origin of an xfm file ends up in the voxel that the affine of the image assigns to it."""
    monkeypatch.syspath_prepend(RECON_SURF)  # the script imports its neighbour image_io by name
    from image_io import readITKimage
    from N4_bias_correct import get_tal_origin_voxel, read_talairach_xfm

    # LIA orientation with anisotropic voxels, the affine maps voxels to RAS coordinates
    affine = np.array([[-1.0, 0, 0, 30], [0, 0, 1.5, -50], [0, -1.0, 0, 40], [0, 0, 0, 1]])
    expected_voxel = (18, 25, 44)
    origin_ras = nib.affines.apply_affine(affine, expected_voxel)
    assert np.all(origin_ras != 0)

    image_file = tmp_path / f"image{suffix}"
    image_class = nib.MGHImage if suffix == ".mgz" else nib.Nifti1Image
    nib.save(image_class(np.zeros((64, 64, 64), dtype=np.float32), affine), image_file)

    # the xfm maps the image to Talairach space, so it moves the origin to 0
    xfm_file = tmp_path / "talairach.xfm"
    rows = [f"{' '.join(map(str, row))} {-shift}" for row, shift in zip(np.eye(3), origin_ras, strict=True)]
    header = ["MNI Transform File", "", "Transform_Type = Linear;", "Linear_Transform ="]
    xfm_file.write_text("\n".join([*header, *rows]) + ";\n")

    voxel = get_tal_origin_voxel(read_talairach_xfm(xfm_file), readITKimage(str(image_file)))

    assert tuple(voxel) == expected_voxel
