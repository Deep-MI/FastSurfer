from pathlib import Path

import pytest

from recon_surf.long_compat_segmentHA import softlink_or_copy


@pytest.fixture
def no_symlinks(monkeypatch):
    """A file system without symlinks."""

    def symlink_to(self, target, target_is_directory=False):
        raise OSError("symlinks are not supported")

    monkeypatch.setattr(Path, "symlink_to", symlink_to)


def test_link_is_relative(tmp_path):
    (tmp_path / "seg.mgz").write_text("seg")
    softlink_or_copy("seg.mgz", tmp_path / "alias.mgz")
    assert (tmp_path / "alias.mgz").readlink() == Path("seg.mgz")


def test_replaces_broken_link(tmp_path):
    (tmp_path / "seg.mgz").write_text("seg")
    (tmp_path / "alias.mgz").symlink_to("missing.mgz")
    softlink_or_copy("seg.mgz", tmp_path / "alias.mgz")
    assert (tmp_path / "alias.mgz").read_text() == "seg"


@pytest.mark.parametrize("absolute", [False, True])
def test_copies_file(tmp_path, no_symlinks, absolute):
    """A relative source is relative to the directory of the target, as for a link."""
    (tmp_path / "seg.mgz").write_text("seg")
    (tmp_path / "alias.mgz").write_text("old")
    softlink_or_copy(tmp_path / "seg.mgz" if absolute else "seg.mgz", tmp_path / "alias.mgz")
    assert (tmp_path / "alias.mgz").read_text() == "seg"


def test_copies_directory(tmp_path, no_symlinks):
    """The time points are directories."""
    (tmp_path / "tp1" / "mri").mkdir(parents=True)
    (tmp_path / "tp1" / "mri" / "aseg.mgz").write_text("aseg")
    softlink_or_copy("tp1", tmp_path / "tp1.long.base")
    assert (tmp_path / "tp1.long.base" / "mri" / "aseg.mgz").read_text() == "aseg"
