"""Tests for the mapping of the segmentation labels to the labels of the surface annotation in sample_parc."""

from pathlib import Path

import numpy as np
import pytest

RECON_SURF = Path(__file__).parents[2] / "recon_surf"


@pytest.fixture
def replace_labels(monkeypatch: pytest.MonkeyPatch):
    # sample_parc is run as a script and imports smooth_aparc from its own directory
    monkeypatch.syspath_prepend(str(RECON_SURF))
    from sample_parc import replace_labels

    return replace_labels


@pytest.mark.parametrize("hemi,offset", [("lh", 1000), ("rh", 2000)])
@pytest.mark.parametrize("last_label", [30, 34, 35])
def test_replace_labels(replace_labels, hemi: str, offset: int, last_label: int):
    """The labels of the hemisphere are mapped and all others are 0, also if the image has no insula (35)."""
    seg = np.array([[[0, 2, 41, offset + 2, offset + last_label]]], dtype=np.int16)

    labels, ctab, names = replace_labels(
        seg, str(RECON_SURF / f"{hemi}.DKTatlaslookup.txt"), str(RECON_SURF / "DKTatlaslookup.txt"),
    )

    np.testing.assert_array_equal(labels, [[[0, 0, 0, 2, last_label]]])
    assert len(ctab) == len(names)
