"""Check subject-specific aseg writes without downloading inference weights."""

from collections import deque

import nibabel as nib
import numpy as np
import pytest

from FastSurferCNN import run_prediction


class SyntheticModel(run_prediction.RunModelOnData):
    def __init__(self, *, async_io, **kwargs):
        self._async_io = async_io
        self._threads = 1
        self._pending = deque()

    def pipeline_conform_and_save_orig(self, subjects):
        for subject in subjects:
            image = nib.load(subject.orig_name)
            yield subject, (image, np.asarray(image.dataobj))

    def get_prediction(self, orig_name, data_array, zooms, affine):
        return data_array


@pytest.mark.parametrize("async_io", [False, True])
def test_csv_aseg_per_subject(tmp_path, monkeypatch, async_io):
    monkeypatch.setattr(run_prediction, "get_module_checkpoints", lambda *args: None)
    monkeypatch.setattr(run_prediction, "RunModelOnData", SyntheticModel)
    monkeypatch.setattr(run_prediction.rta, "clean_segmentation", lambda data, volume: (data, data > 0))
    inputs = []
    labels = {"first": 2, "second": 10, "third": 17}
    for sid, label in labels.items():
        path = tmp_path / f"{sid}.mgz"
        nib.save(nib.MGHImage(np.full((4, 4, 4), label, dtype=np.int16), np.eye(4)), path)
        inputs.append(str(path))
    listing = tmp_path / "subjects.csv"
    listing.write_text("\n".join(inputs))
    result = run_prediction.main(
        orig_name="orig.mgz", out_dir=tmp_path, pred_name="mri/pred.mgz",
        csv_file=listing, remove_suffix=".mgz", aseg_name="mri/aseg.mgz", async_io=async_io,
        ckpt_ax=tmp_path, ckpt_cor=tmp_path, ckpt_sag=tmp_path,
        cfg_ax=tmp_path, cfg_cor=tmp_path, cfg_sag=tmp_path,
    )
    assert result == 0
    for sid, label in labels.items():
        image = nib.load(tmp_path / sid / "mri/aseg.mgz")
        np.testing.assert_array_equal(np.asarray(image.dataobj), label)
