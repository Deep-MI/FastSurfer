"""Unit tests for FastSurferCNN.generate_hdf5 validation, layout, logging, and parallelism."""

from __future__ import annotations

import logging
from concurrent.futures import wait as real_wait
from pathlib import Path
from unittest.mock import patch

import h5py
import nibabel as nib
import numpy as np
import pytest

from FastSurferCNN.generate_hdf5 import H5pyDataset, _check_same_grid
from FastSurferCNN.utils.parser_defaults import FASTSURFER_ROOT

LUT = FASTSURFER_ROOT / "FastSurferCNN/config/FastSurfer_ColorLUT.tsv"

# Identity affine with 1 mm voxels; orientation is not enforced by generate_hdf5.
AFFINE_1MM = np.eye(4)


def _save_mgz(path: Path, data: np.ndarray, affine: np.ndarray = AFFINE_1MM) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.MGHImage(data, affine), path)


def _make_subject(
    root: Path,
    name: str,
    shape: tuple[int, int, int] = (32, 32, 32),
    *,
    intensity_dtype=np.uint8,
    intensity_value: int | float = 100,
    label_dtype=np.int16,
    affine: np.ndarray = AFFINE_1MM,
    label_affine: np.ndarray | None = None,
    label_shape: tuple[int, int, int] | None = None,
) -> Path:
    """Create a FreeSurfer-like subject with orig and aparc volumes."""
    subject = root / name
    orig = np.full(shape, intensity_value, dtype=intensity_dtype)
    aseg_shape = label_shape or shape
    aseg = np.zeros(aseg_shape, dtype=label_dtype)
    # Use LUT IDs that map to contiguous class indices (0,1,2,3) so create_weight_mask
    # can index class-wise weights by mapped label value.
    aseg[2:-2, 2:-2, 2:-2] = 2
    aseg[4:-4, 4:-4, 4:-4] = 4
    aseg[6:-6, 6:-6, 6:-6] = 5
    _save_mgz(subject / "mri" / "orig.mgz", orig, affine)
    _save_mgz(subject / "mri" / "aparc.DKTatlas+aseg.mgz", aseg, label_affine if label_affine is not None else affine)
    return subject


def _dataset_params(hdf5_path: Path, data_dir: Path, pattern: str = "*") -> dict:
    return {
        "dataset_name": str(hdf5_path),
        "data_path": str(data_dir),
        "thickness": 1,
        "csv_file": None,
        "pattern": pattern,
        "image_name": "mri/orig.mgz",
        "gt_name": "mri/aparc.DKTatlas+aseg.mgz",
        "gt_nocc": None,
        "sizes": [32, 40],
        "max_weight": 5,
        "edge_weight": 5,
        "plane": "coronal",
        "lut": str(LUT),
        "combi": ["Left-", "Right-"],
        "sag_mask": ("Left-", "ctx-rh"),
        "hires_weight": None,
        "gm_mask": False,
        "gradient": True,
    }


def _read_hdf5_arrays(path: Path) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    with h5py.File(path, "r") as hf:
        for key in hf:
            group = hf[key]
            out[key] = {
                "orig_dataset": np.asarray(group["orig_dataset"]),
                "aseg_dataset": np.asarray(group["aseg_dataset"]),
                "weight_dataset": np.asarray(group["weight_dataset"]),
                "zoom_dataset": np.asarray(group["zoom_dataset"]),
                "subject": [
                    s.decode("ascii") if isinstance(s, bytes | np.bytes_) else str(s)
                    for s in group["subject"]
                ],
            }
    return out


def test_valid_multiresolution_cubic_volumes(tmp_path: Path):
    data_dir = tmp_path / "data"
    _make_subject(data_dir, "sub-a", shape=(32, 32, 32))
    _make_subject(data_dir, "sub-b", shape=(40, 40, 40))
    hdf5_path = tmp_path / "multi.hdf5"

    ds = H5pyDataset(_dataset_params(hdf5_path, data_dir), processing="none")
    ds.create_hdf5_dataset(blt=10, threads=1)

    arrays = _read_hdf5_arrays(hdf5_path)
    assert set(arrays) == {"32", "40"}
    assert arrays["32"]["orig_dataset"].ndim == 4
    assert arrays["32"]["orig_dataset"].shape[1:3] == (32, 32)
    assert arrays["40"]["orig_dataset"].shape[1:3] == (40, 40)
    assert arrays["32"]["zoom_dataset"].shape[1] == 2
    assert arrays["40"]["zoom_dataset"].shape[1] == 2
    assert arrays["32"]["subject"] == ["sub-a"]
    assert arrays["40"]["subject"] == ["sub-b"]


def test_reject_non_uint8_intensity(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    data_dir = tmp_path / "data"
    _make_subject(data_dir, "sub-float", intensity_dtype=np.float32, intensity_value=100.0)
    hdf5_path = tmp_path / "bad_dtype.hdf5"

    ds = H5pyDataset(_dataset_params(hdf5_path, data_dir), processing="none")
    with caplog.at_level(logging.ERROR, logger="FastSurferCNN.generate_hdf5"):
        with pytest.raises(RuntimeError, match="No subjects were written"):
            ds.create_hdf5_dataset(blt=10, threads=1)

    assert any("failed and was skipped" in r.getMessage() for r in caplog.records)
    assert any("Skipped 1 of 1 subjects" in r.getMessage() for r in caplog.records)
    assert not hdf5_path.exists()


def test_reject_out_of_range_intensity_as_int16(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    data_dir = tmp_path / "data"
    _make_subject(data_dir, "sub-hi", intensity_dtype=np.int16, intensity_value=1000)
    hdf5_path = tmp_path / "bad_range.hdf5"

    ds = H5pyDataset(_dataset_params(hdf5_path, data_dir), processing="none")
    with caplog.at_level(logging.ERROR, logger="FastSurferCNN.generate_hdf5"):
        with pytest.raises(RuntimeError, match="No subjects were written"):
            ds.create_hdf5_dataset(blt=10, threads=1)

    assert any("uint8" in r.getMessage() for r in caplog.records)
    assert not hdf5_path.exists()


def test_reject_mismatched_shape(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    data_dir = tmp_path / "data"
    _make_subject(data_dir, "sub-shape", shape=(32, 32, 32), label_shape=(30, 30, 30))
    hdf5_path = tmp_path / "bad_shape.hdf5"

    ds = H5pyDataset(_dataset_params(hdf5_path, data_dir), processing="none")
    with caplog.at_level(logging.ERROR, logger="FastSurferCNN.generate_hdf5"):
        with pytest.raises(RuntimeError, match="No subjects were written"):
            ds.create_hdf5_dataset(blt=10, threads=1)

    assert any("same shape and affine" in r.getMessage() for r in caplog.records)


def test_reject_mismatched_affine(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    data_dir = tmp_path / "data"
    other = AFFINE_1MM.copy()
    other[0, 3] = 5.0
    _make_subject(data_dir, "sub-aff", affine=AFFINE_1MM, label_affine=other)
    hdf5_path = tmp_path / "bad_affine.hdf5"

    ds = H5pyDataset(_dataset_params(hdf5_path, data_dir), processing="none")
    with caplog.at_level(logging.ERROR, logger="FastSurferCNN.generate_hdf5"):
        with pytest.raises(RuntimeError, match="No subjects were written"):
            ds.create_hdf5_dataset(blt=10, threads=1)

    assert any("same shape and affine" in r.getMessage() for r in caplog.records)
    assert any("affines" in r.getMessage() for r in caplog.records)


def test_check_same_grid_includes_affines_when_shapes_match():
    img = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.uint8), AFFINE_1MM)
    other_affine = AFFINE_1MM.copy()
    other_affine[1, 3] = -3.0
    other = nib.Nifti1Image(np.zeros((4, 4, 4), dtype=np.uint8), other_affine)

    with pytest.raises(ValueError, match=r"affines") as exc_info:
        _check_same_grid(img, other, "intensity image", "ground truth segmentation")

    msg = str(exc_info.value)
    assert "(4, 4, 4)" in msg
    assert "affines" in msg
    assert "-3" in msg


def test_non_cubic_volume_is_padded(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    data_dir = tmp_path / "data"
    shape = (32, 28, 30)
    intensity_value = 77
    _make_subject(data_dir, "sub-rect", shape=shape, intensity_value=intensity_value)
    hdf5_path = tmp_path / "padded.hdf5"

    ds = H5pyDataset(_dataset_params(hdf5_path, data_dir), processing="none")
    with caplog.at_level(logging.WARNING, logger="FastSurferCNN.generate_hdf5"):
        ds.create_hdf5_dataset(blt=10, threads=1)

    assert any("Non-cubic volume" in r.getMessage() for r in caplog.records)
    arrays = _read_hdf5_arrays(hdf5_path)
    assert "32" in arrays
    # After plane transform, in-plane size is the padded cube edge.
    orig = arrays["32"]["orig_dataset"]
    aseg = arrays["32"]["aseg_dataset"]
    assert orig.shape[1] == orig.shape[2] == 32
    assert aseg.shape[1] == aseg.shape[2] == 32

    # Content check: unpadded region keeps the filled intensity; zero-pad fills the rest.
    # Coronal plane leaves axes as (x, y) in-plane with z as the slice axis after transform.
    # Verify via _pad_image semantics on the raw volume before slicing.
    padded = ds._pad_image(
        np.full(shape, intensity_value, dtype=np.uint8), max(shape)
    )
    assert padded.shape == (32, 32, 32)
    assert np.array_equal(padded[:32, :28, :30], np.full(shape, intensity_value, dtype=np.uint8))
    assert padded[:, 28:, :].sum() == 0
    assert padded[:, :, 30:].sum() == 0
    # Exported slices retain the subject intensity and include zero-filled pad.
    assert np.any(orig == intensity_value)
    assert np.any(orig == 0)


def test_failed_subject_logged_loudly_with_summary(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    data_dir = tmp_path / "data"
    _make_subject(data_dir, "sub-ok", shape=(32, 32, 32))
    _make_subject(data_dir, "sub-bad", intensity_dtype=np.float32)
    hdf5_path = tmp_path / "mixed.hdf5"

    # Deterministic subject order via csv.
    csv_file = tmp_path / "subjects.csv"
    csv_file.write_text(f"{data_dir / 'sub-ok'}\n{data_dir / 'sub-bad'}\n")
    params = _dataset_params(hdf5_path, data_dir)
    params["csv_file"] = str(csv_file)
    params["pattern"] = None

    ds = H5pyDataset(params, processing="none")
    with caplog.at_level(logging.WARNING, logger="FastSurferCNN.generate_hdf5"):
        ds.create_hdf5_dataset(blt=10, threads=1)

    error_msgs = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert any("sub-bad" in m and "failed and was skipped" in m for m in error_msgs)
    assert any("Skipped 1 of 2 subjects" in m for m in error_msgs)
    arrays = _read_hdf5_arrays(hdf5_path)
    assert arrays["32"]["subject"] == ["sub-ok"]


def test_all_subjects_fail_exits_nonzero_and_removes_empty_hdf5(tmp_path: Path):
    data_dir = tmp_path / "data"
    _make_subject(data_dir, "sub-a", intensity_dtype=np.float32)
    _make_subject(data_dir, "sub-b", intensity_dtype=np.float32)
    hdf5_path = tmp_path / "empty.hdf5"

    ds = H5pyDataset(_dataset_params(hdf5_path, data_dir), processing="none")
    with pytest.raises(RuntimeError, match="No subjects were written"):
        ds.create_hdf5_dataset(blt=10, threads=1)
    assert not hdf5_path.exists()


def test_parallel_matches_serial_deterministically(tmp_path: Path):
    data_dir = tmp_path / "data"
    # Distinct intensities so a slice-order bug cannot hide behind identical subjects.
    intensities = [40, 80, 120, 200]
    names = [f"sub-{i}" for i in range(len(intensities))]
    for name, value in zip(names, intensities, strict=True):
        _make_subject(data_dir, name, shape=(32, 32, 32), intensity_value=value)

    csv_file = tmp_path / "subjects.csv"
    csv_file.write_text("\n".join(str(data_dir / n) for n in names) + "\n")

    serial_path = tmp_path / "serial.hdf5"
    parallel_path = tmp_path / "parallel.hdf5"

    def _run(path: Path, threads: int) -> None:
        params = _dataset_params(path, data_dir)
        params["csv_file"] = str(csv_file)
        params["pattern"] = None
        H5pyDataset(params, processing="none").create_hdf5_dataset(blt=10, threads=threads)

    _run(serial_path, 1)
    _run(parallel_path, 2)

    serial = _read_hdf5_arrays(serial_path)
    parallel = _read_hdf5_arrays(parallel_path)
    assert set(serial) == {"32"}
    assert set(serial) == set(parallel)
    assert serial["32"]["orig_dataset"].shape[0] > 0
    assert serial["32"]["subject"] == names
    for key in serial:
        np.testing.assert_array_equal(serial[key]["orig_dataset"], parallel[key]["orig_dataset"])
        np.testing.assert_array_equal(serial[key]["aseg_dataset"], parallel[key]["aseg_dataset"])
        np.testing.assert_allclose(serial[key]["weight_dataset"], parallel[key]["weight_dataset"])
        np.testing.assert_allclose(serial[key]["zoom_dataset"], parallel[key]["zoom_dataset"])
        assert serial[key]["subject"] == parallel[key]["subject"]

    # Distinct fill values must appear in subject order; a shuffle would break mean ordering.
    orig = serial["32"]["orig_dataset"]
    n_slices = orig.shape[0]
    assert n_slices % len(names) == 0
    per = n_slices // len(names)
    means = [float(orig[i * per : (i + 1) * per].mean()) for i in range(len(names))]
    assert means == sorted(means)
    assert means[0] < means[-1]


def test_parallel_bounds_in_flight_futures(tmp_path: Path):
    """Parallel mode keeps at most ``threads`` futures in flight (finished ones are dropped)."""
    data_dir = tmp_path / "data"
    names = [f"sub-{i}" for i in range(6)]
    for i, name in enumerate(names):
        _make_subject(data_dir, name, shape=(32, 32, 32), intensity_value=50 + 10 * i)

    csv_file = tmp_path / "subjects.csv"
    csv_file.write_text("\n".join(str(data_dir / n) for n in names) + "\n")
    hdf5_path = tmp_path / "bounded.hdf5"
    params = _dataset_params(hdf5_path, data_dir)
    params["csv_file"] = str(csv_file)
    params["pattern"] = None
    ds = H5pyDataset(params, processing="none")

    threads = 2
    observed_future_counts: list[int] = []

    def tracking_wait(fs, **kwargs):
        observed_future_counts.append(len(fs))
        return real_wait(fs, **kwargs)

    with patch("FastSurferCNN.generate_hdf5.wait", side_effect=tracking_wait):
        ds.create_hdf5_dataset(blt=10, threads=threads)

    assert observed_future_counts
    assert max(observed_future_counts) <= threads
    arrays = _read_hdf5_arrays(hdf5_path)
    assert arrays["32"]["subject"] == names
