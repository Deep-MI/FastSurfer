"""Runs mri_brainvol_stats.py and mri_segstats.py on a subject directory, like recon-surf.sh --segstats_legacy."""

from pathlib import Path

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
import pytest

from FastSurferCNN import mri_brainvol_stats, mri_segstats
from FastSurferCNN.utils.brainvolstats import read_measure_file
from FastSurferCNN.utils.parallel import set_num_threads

VOX_VOL = 0.8 ** 3


@pytest.fixture
def subject_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A subject with left white matter (2), cortex (3) and ventricle (4), a brain mask and octahedra as surfaces."""
    subject = tmp_path / "subject"
    for directory in ("mri", "surf", "stats"):
        (subject / directory).mkdir(parents=True)

    seg = np.zeros((24, 24, 24), dtype=np.int32)
    seg[3:21, 3:21, 3:21] = 3
    seg[6:18, 6:18, 6:18] = 2
    seg[9:15, 9:15, 9:15] = 4
    norm = np.select([seg == 2, seg == 3, seg == 4], [110, 70, 30], 0)
    norm = norm + np.random.default_rng(0).normal(0, 1, seg.shape)
    affine = np.diag([0.8, 0.8, 0.8, 1.0])
    nib.save(nib.MGHImage(seg, affine), subject / "mri/aseg.mgz")
    nib.save(nib.MGHImage(norm.astype(np.float32), affine), subject / "mri/norm.mgz")
    nib.save(nib.MGHImage((seg > 0).astype(np.uint8), affine), subject / "mri/brainmask.mgz")
    nib.save(nib.MGHImage((seg == 4).astype(np.uint8), affine), subject / "mri/small_mask.mgz")

    vertices = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
    faces = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])
    for hemi in ("lh", "rh"):
        fs.write_geometry(subject / f"surf/{hemi}.white", 6 * vertices, faces)
        fs.write_geometry(subject / f"surf/{hemi}.pial", 9 * vertices, faces)

    monkeypatch.setenv("SUBJECTS_DIR", str(tmp_path))
    monkeypatch.delenv("FREESURFER_HOME", raising=False)
    yield subject
    set_num_threads(0)


def run_brainvol_stats() -> None:
    """Write stats/brainvol.stats."""
    args = mri_brainvol_stats.make_arguments().parse_args(["--subject", "subject"])
    assert mri_brainvol_stats.main(args) == 0


def volumes(stats_file: Path) -> dict[str, float]:
    """The value of each measure in the header of a stats file."""
    return {name: measure[2] for name, measure in read_measure_file(stats_file).items()}


def test_mri_brainvol_stats_counts_voxels(subject_dir: Path):
    """Without a partial volume image, the volumes are numbers of voxels times the voxel volume."""
    run_brainvol_stats()
    measures = volumes(subject_dir / "stats/brainvol.stats")
    assert measures["BrainSeg"] == pytest.approx(18 ** 3 * VOX_VOL)
    assert measures["VentricleChoroidVol"] == pytest.approx(6 ** 3 * VOX_VOL)
    assert measures["BrainSegNotVent"] == pytest.approx((18 ** 3 - 6 ** 3) * VOX_VOL)
    assert measures["lhCerebralWhiteMatter"] == pytest.approx((12 ** 3 - 6 ** 3) * VOX_VOL)
    assert measures["Mask"] == pytest.approx(18 ** 3 * VOX_VOL)


def test_mri_segstats_after_mri_brainvol_stats(subject_dir: Path):
    """mri_segstats.py takes --threads, imports from brainvol.stats, but computes the volume of --brainmask."""
    run_brainvol_stats()
    stats_file = subject_dir / "stats/aseg.stats"
    args = mri_segstats.parse_arguments([
        "--seed", "1234", "--seg", str(subject_dir / "mri/aseg.mgz"), "--sum", str(stats_file),
        "--pv", str(subject_dir / "mri/norm.mgz"), "--in", str(subject_dir / "mri/norm.mgz"), "--subject", "subject",
        "--excludeid", "0", "--surf-wm-vol", "--brain-vol-from-seg",
        "--brainmask", str(subject_dir / "mri/small_mask.mgz"), "--threads", "2",
    ])
    assert mri_segstats.main(args) == 0
    measures = volumes(stats_file)
    assert measures["BrainSeg"] == pytest.approx(18 ** 3 * VOX_VOL)
    assert measures["Mask"] == pytest.approx(6 ** 3 * VOX_VOL)
