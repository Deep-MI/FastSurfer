"""Tests for mri_segstats.py --print, which prints the equivalent segstats.py command, and for the intensity names."""

import shlex
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from FastSurferCNN import mri_segstats, segstats


@pytest.fixture
def images(tmp_path: Path) -> dict[str, str]:
    """The files of a cube (label 2) with a smaller cube (label 4) inside, their intensities and a brain mask."""
    seg = np.zeros((16, 16, 16), dtype=np.int32)
    seg[2:14, 2:14, 2:14] = 2
    seg[5:11, 5:11, 5:11] = 4
    norm = np.select([seg == 2, seg == 4], [110, 30], 0) + np.random.default_rng(0).normal(0, 2, seg.shape)
    data = {"seg": seg, "norm": norm.astype(np.float32), "brain mask": (seg > 0).astype(np.uint8)}
    for name, array in data.items():
        nib.save(nib.MGHImage(array, np.eye(4)), tmp_path / f"{name}.mgz")
    (tmp_path / "lut.txt").write_text("0 Unknown 0 0 0 0\n2 A 1 2 3 0\n4 B 4 5 6 0\n7 C 7 8 9 0\n")
    return {name: str(tmp_path / f"{name}.mgz") for name in data} | {"lut": str(tmp_path / "lut.txt")}


def read_results(stats_file: Path) -> list[str]:
    """The lines of a stats file that hold the measures, the description of the columns and the table."""
    skip = ("# cmdline", "# generating_program")
    return [line for line in stats_file.read_text().splitlines() if not line.startswith(skip)]


@pytest.mark.parametrize("options", [
    [],
    ["--excludeid", "0", "2", "--in-intensity-name", "T2", "--in-intensity-units", "a u"],
    ["--id", "2", "4", "--robust", "10", "--no_legacy"],
    ["--ctab", "{lut}", "--empty", "--sd", "{sd}", "--subject", "subject", "--brainmask", "{brain mask}"],
])
def test_print_is_equivalent(images: dict[str, str], tmp_path: Path, capsys, monkeypatch, options: list[str]):
    """The printed segstats.py command gives the same result as mri_segstats.py."""
    monkeypatch.delenv("SUBJECTS_DIR", raising=False)
    (tmp_path / "subject").mkdir()
    stats_file = tmp_path / "out.stats"
    argv = ["--seg", images["seg"], "--i", images["norm"], "--o", str(stats_file)]
    argv += [option.format(sd=tmp_path, **images) for option in options]

    assert mri_segstats.main(mri_segstats.parse_arguments(argv)) == 0
    expected = read_results(stats_file)
    stats_file.unlink()

    capsys.readouterr()
    with pytest.raises(SystemExit) as exit_info:
        mri_segstats.parse_arguments([*argv, "--print"])
    assert exit_info.value.code == 0
    python, script, *segstats_argv = shlex.split(capsys.readouterr().out)
    assert (python, Path(script).name) == ("python", "segstats.py")

    assert segstats.main(segstats.make_arguments().parse_args(segstats_argv)) == 0
    assert read_results(stats_file) == expected


def test_print_warns_about_options_without_equivalent(images: dict[str, str], tmp_path: Path, capsys):
    """segstats.py cannot modify the partial volume image, so --print warns about --mul."""
    with pytest.raises(SystemExit):
        mri_segstats.parse_arguments(["--seg", images["seg"], "--o", str(tmp_path / "o"), "--mul", "2", "--print"])
    assert "mul=2.0" in capsys.readouterr().err


@pytest.mark.parametrize(("options", "column", "unit"), [
    ([], "normMean", "MR"),
    (["--norm_name", "T2", "--norm_unit", "au"], "T2Mean", "au"),
])
def test_segstats_intensity_name(images: dict[str, str], tmp_path: Path, options: list[str], column: str, unit: str):
    """--norm_name and --norm_unit of segstats.py end up in the stats file."""
    stats_file = tmp_path / "out.stats"
    args = segstats.make_arguments().parse_args([
        "--segfile", images["seg"], "--normfile", images["norm"], "--segstatsfile", str(stats_file), *options,
    ])
    assert segstats.main(args) == 0
    header = [line.split() for line in stats_file.read_text().splitlines() if line.startswith("# TableCol")]
    index = next(words[2] for words in header if words[3:] == ["ColHeader", column])
    assert ["#", "TableCol", index, "Units", unit] in header


def test_mri_segstats_intensity_name_defaults(images: dict[str, str], tmp_path: Path):
    """Like mri_segstats, the columns have no prefix and an unknown unit unless they are passed."""
    stats_file = tmp_path / "out.stats"
    args = mri_segstats.parse_arguments(["--seg", images["seg"], "--i", images["norm"], "--o", str(stats_file)])
    assert mri_segstats.main(args) == 0
    text = stats_file.read_text()
    assert " Mean StdDev Min Max Range" in text
    assert "Units     unknown" in text
