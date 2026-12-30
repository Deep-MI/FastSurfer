"""Tests for the registered T2 image that hypvinn_preproc writes to a subject directory used before."""

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")

from HypVINN.utils import preproc  # noqa: E402


def _write_image(path, value):
    nib.save(nib.MGHImage(np.full((4, 4, 4), value, dtype=np.uint8), np.eye(4)), path)
    return path


def _value(path):
    return np.asarray(nib.load(path).dataobj).max()


@pytest.fixture
def subject_dir(tmp_path):
    """A subject directory after a run with reg_mode none: T2_nu_reg.mgz links to T2_nu.mgz."""
    (tmp_path / "mri").mkdir()
    _write_image(tmp_path / "mri/T1.mgz", 1)
    _write_image(tmp_path / "mri/T2_nu.mgz", 2)
    _preproc(tmp_path, "none", "T2_nu.mgz")
    if not (tmp_path / "mri/T2_nu_reg.mgz").is_symlink():
        pytest.skip("the file system does not support symbolic links")
    return tmp_path


def _preproc(subject_dir, reg_mode, t2_name):
    mri = subject_dir / "mri"
    return preproc.hypvinn_preproc("t1t2", reg_mode, t1_path=mri / "T1.mgz", t2_path=mri / t2_name,
                                   subject_dir=subject_dir, threads=1)


@pytest.mark.parametrize("t2_name, expected", [("T2_nu.mgz", 2), ("T2_other.mgz", 3), ("T2_nu_reg.mgz", 2)])
def test_second_run_without_registration(subject_dir, t2_name, expected):
    """The second run uses its own T2 image and leaves the one of the first run alone."""
    _write_image(subject_dir / "mri/T2_other.mgz", 3)
    registered = _preproc(subject_dir, "none", t2_name)
    assert _value(registered) == expected
    assert _value(subject_dir / "mri/T2_nu.mgz") == 2


def test_registered_image_as_input(subject_dir):
    """A registered image of an earlier run can be the T2 input and is kept."""
    registered_path = subject_dir / "mri/T2_nu_reg.mgz"
    registered_path.unlink()
    _write_image(registered_path, 4)
    registered = _preproc(subject_dir, "none", "T2_nu_reg.mgz")
    assert not registered.is_symlink()
    assert _value(registered) == 4


@pytest.mark.parametrize("t2_name", ["T2_nu.mgz", "T2_nu_reg.mgz"])
def test_second_run_in_linked_subject_dir(subject_dir, tmp_path_factory, t2_name):
    """The link to the T2 image is also valid if the path of the subject directory contains a link."""
    linked_dir = tmp_path_factory.mktemp("links") / "subject"
    linked_dir.symlink_to(subject_dir, target_is_directory=True)
    assert _value(_preproc(linked_dir, "none", t2_name)) == 2
