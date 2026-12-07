"""Corpus callosum pipeline on images that are not 1 mm isotropic (e.g. with --keepgeom)."""

import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

import CorpusCallosum.fastsurfer_cc as cc_pipeline
import CorpusCallosum.registration.midsagittal_plane_alignment as alignment
from CorpusCallosum.data.constants import FSAVERAGE_TARGET_PATH

# the fsaverage (conformed) target geometry: 256^3, 1 mm, LIA; MGH stores the direction cosines row-wise (one row
# per voxel axis)
FSAVERAGE_GEOMETRY = json.loads(Path(FSAVERAGE_TARGET_PATH).read_text())["geometry"]
FSAVERAGE_AXES_RAS = np.asarray(FSAVERAGE_GEOMETRY["Mdc"]).T  # columns: voxel axes L, I, A in RAS


@pytest.mark.parametrize("zooms_lia", [(1.0, 1.0, 1.0), (0.8, 0.6, 1.5), (0.958, 3.0, 0.958), (0.469, 0.469, 1.0)])
def test_fsaverage_grid_takes_the_voxel_size_of_each_axis(monkeypatch, zooms_lia):
    """Each fsaverage voxel axis gets the subject voxel size along that axis and keeps the 256 mm field of view."""
    registration = SimpleNamespace(r2r=np.eye(4), target_geometry=FSAVERAGE_GEOMETRY, labels=[10, 49])
    monkeypatch.setattr(alignment, "segreg", lambda *_args, **_kwargs: registration)
    affine = np.eye(4)
    affine[:3, :3] = FSAVERAGE_AXES_RAS * np.asarray(zooms_lia)
    affine[:3, 3] = [100.0, -110.0, 90.0]
    aseg = nib.MGHImage(np.zeros((8, 8, 8), dtype=np.int32), affine)

    aseg2fsavg_vox2vox, _, fsavg_hires_vox2ras, fsavg_header = alignment.register_centroids_to_fsavg(aseg)

    np.testing.assert_allclose(fsavg_header["delta"], zooms_lia)
    np.testing.assert_allclose(np.linalg.norm(fsavg_hires_vox2ras[:3, :3], axis=0), zooms_lia)
    np.testing.assert_allclose(fsavg_hires_vox2ras[:3, :3] / np.asarray(zooms_lia), FSAVERAGE_AXES_RAS, atol=1e-12)
    np.testing.assert_allclose(np.asarray(fsavg_header["dims"]) * np.asarray(zooms_lia), 256.0, atol=max(zooms_lia))
    # with an identity registration, the subject voxels land at the same RAS position in the fsaverage grid
    np.testing.assert_allclose(fsavg_hires_vox2ras @ aseg2fsavg_vox2vox, affine, atol=1e-9)


def test_localization_runs_at_the_model_resolution(monkeypatch):
    """The slab is resampled to the localization resolution and the points are mapped back to midslab voxels."""
    captured = {}

    def fake_affine_transform(_data, inverse_vox2vox, output_shape, **_kwargs):
        captured["loc2orig"], captured["shape"] = inverse_vox2vox, output_shape
        return np.zeros(output_shape)

    def fake_localization(_model, image, center):
        captured["center"] = center.copy()
        return np.array([[40.0, 60.0]]), np.array([[42.0, 30.0]])  # AC and PC in localization voxels

    monkeypatch.setattr(cc_pipeline, "thread_executor", lambda: SimpleNamespace(
        submit=lambda fn, *args, **kwargs: SimpleNamespace(result=lambda: fn(*args, **kwargs))))
    monkeypatch.setattr(cc_pipeline, "affine_transform", fake_affine_transform)
    monkeypatch.setattr(cc_pipeline.localization_inference, "run_inference_on_slice", fake_localization)
    aseg_data = np.zeros((5, 5, 5), dtype=np.int16)
    aseg_data[2, 2, 2] = cc_pipeline.THIRD_VENTRICLE_LABEL
    aseg = nib.Nifti1Image(aseg_data, np.eye(4))
    orig2midslab = np.eye(4)
    orig2midslab[:3, 3] = [1.0, 10.0, 20.0]

    ac, pc = cc_pipeline.localize_ac_pc(
        orig_data=np.zeros((5, 5, 5)),
        aseg_nib=aseg,
        orig2midslab_vox2vox=orig2midslab,
        model_localization=object(),
        resample_shape=(7, 300, 100),
        voxel_size=(0.5, 2.0),
    )

    # 300 voxels at 0.5 mm and 100 voxels at 2 mm are 150 and 200 voxels at 1 mm
    assert captured["shape"] == (9, 150, 200)
    np.testing.assert_allclose(np.linalg.inv(captured["loc2orig"]), np.diag([1.0, 0.5, 2.0, 1.0]) @ orig2midslab)
    np.testing.assert_allclose(captured["center"], [(2 + 10) * 0.5, (2 + 20) * 2.0])  # third ventricle at 1 mm
    np.testing.assert_allclose(ac, [[80.0, 30.0]])  # back in midslab voxels: I / 0.5, A / 2.0
    np.testing.assert_allclose(pc, [[84.0, 15.0]])
