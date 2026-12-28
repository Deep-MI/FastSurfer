# Copyright 2026 DeepMI Lab, German Center for Neurodegenerative Diseases (DZNE), Bonn
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Test the comparison of stats files in tools/compare_subjects.py."""

import pytest

from tools.compare_subjects import compare_stats

STATS = """# Measure Cortex, NumVert, Number of Vertices, {num_vert}, unitless
# Measure Cortex, WhiteSurfArea, White Surface Total Area, {area}, mm^2
# Measure Cortex, MeanThickness, Mean Thickness, {thickness}, mm
bankssts  1400  950  2400  2.600 0.500  0.110  0.020  12  1.2
"""
REFERENCE = {"num_vert": 140000, "area": 91000.5, "thickness": 2.5}


def _write(path, **changes):
    path.write_text(STATS.format(**(REFERENCE | changes)))
    return path


@pytest.mark.parametrize("changes", [{"num_vert": 150000}, {"area": 70000.5}, {"thickness": 2.4}])
def test_each_measure_of_a_structure_is_compared(tmp_path, changes):
    """A stats file can have several measures of one structure, a difference in any of them is reported."""
    note = compare_stats(_write(tmp_path / "a.stats"), _write(tmp_path / "b.stats", **changes))
    assert note.startswith("1 values differ")


def test_identical_stats(tmp_path):
    """Files with the same numbers are not reported."""
    assert compare_stats(_write(tmp_path / "a.stats"), _write(tmp_path / "b.stats")) == ""
