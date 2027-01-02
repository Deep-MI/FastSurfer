"""Tests for smooth_aparc: label smoothing on surfaces."""

from pathlib import Path

import numpy as np
import pytest

RECON_SURF = Path(__file__).parents[2] / "recon_surf"


@pytest.fixture
def smooth_aparc(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(RECON_SURF))
    from smooth_aparc import smooth_aparc

    return smooth_aparc


@pytest.fixture
def smooth_aparc_main(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(RECON_SURF))
    from smooth_aparc import main

    return main


def _make_icosahedron():
    """Build an icosahedron with 12 vertices and 20 triangles."""
    phi = (1 + np.sqrt(5)) / 2
    verts = np.array([
        [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
        [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
        [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
    ], dtype=np.float64)
    faces = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int32)
    return verts, faces


def test_smooth_aparc_no_cortex(smooth_aparc):
    """Without a cortex mask, all vertices are smoothed and none are set to -1."""
    verts, faces = _make_icosahedron()
    labels = np.array([1, 1, 2, 2, 1, 1, 2, 2, 2, 1, 2, 1], dtype=np.int32)

    result = smooth_aparc((verts, faces), labels, cortex=None)

    assert result.shape == labels.shape
    assert np.all(result != -1), "no vertex should be masked out without a cortex label"
    assert set(np.unique(result)).issubset({1, 2})


def test_smooth_aparc_with_cortex(smooth_aparc):
    """Vertices outside the cortex mask are set to -1."""
    verts, faces = _make_icosahedron()
    labels = np.array([1, 1, 2, 2, 1, 1, 2, 2, 2, 1, 2, 1], dtype=np.int32)
    cortex = np.array([0, 1, 4, 5, 9, 11])

    result = smooth_aparc((verts, faces), labels, cortex=cortex)

    assert result.shape == labels.shape
    for i in range(len(result)):
        if i in cortex:
            assert result[i] != -1
        else:
            assert result[i] == -1


def test_main_without_incort(smooth_aparc_main, tmp_path):
    """main() does not crash when incortexname is None."""
    import nibabel.freesurfer.io as fs

    verts, faces = _make_icosahedron()
    labels = np.array([1, 1, 2, 2, 1, 1, 2, 2, 2, 1, 2, 1], dtype=np.int32)
    n = len(labels)
    ctab = np.zeros((max(labels) + 1, 5), dtype=np.int32)
    ctab[1] = [255, 0, 0, 0, 255]
    ctab[2] = [0, 255, 0, 0, 65280]
    names = [b"unknown", b"region1", b"region2"]

    surf_path = str(tmp_path / "test.white")
    annot_path = str(tmp_path / "test.annot")
    out_path = str(tmp_path / "test.smoothed.annot")

    fs.write_geometry(surf_path, verts, faces)
    fs.write_annot(annot_path, labels, ctab, names)

    smooth_aparc_main(surf_path, annot_path, None, out_path)

    result_labels, _, _ = fs.read_annot(out_path)
    assert result_labels.shape == (n,)
    assert np.all(result_labels != -1)
