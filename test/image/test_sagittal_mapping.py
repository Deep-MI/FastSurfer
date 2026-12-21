"""Tests for the mapping of the sagittal prediction to the full label space, which the sagittal view needs because it
does not distinguish the hemispheres."""

from pathlib import Path

import numpy as np
import torch

from FastSurferCNN.data_loader.data_utils import (
    get_labels_from_lut,
    infer_mapping_from_lut,
    map_prediction_sagittal2full,
    read_classes_from_lut,
)

LUT_FILE = Path(__file__).parents[2] / "FastSurferCNN/config/FastSurfer_ColorLUT.tsv"


def _sagittal_label_per_class(lut, num_classes: int, use_lut: bool) -> np.ndarray:
    """Map a prediction whose channel i holds the value i and return the sagittal label each full class reads."""
    _, labels_sag = get_labels_from_lut(lut)
    prediction = torch.arange(num_classes, dtype=torch.float32).reshape(1, num_classes, 1, 1)
    mapped = map_prediction_sagittal2full(prediction, num_classes=num_classes, lut=lut if use_lut else None)
    return labels_sag[mapped[0, :, 0, 0].numpy().astype(int)]


def test_lut_mapping_equals_builtin_mapping():
    lut = read_classes_from_lut(LUT_FILE)
    labels, labels_sag = get_labels_from_lut(lut)
    assert len(labels_sag) == 51
    # with 51 classes, map_prediction_sagittal2full uses its built-in mapping and not the lookup table
    builtin = _sagittal_label_per_class(lut, 51, use_lut=False)
    from_lut = labels_sag[infer_mapping_from_lut(51, lut)]
    assert len(from_lut) == len(labels)
    np.testing.assert_array_equal(from_lut, builtin)


def test_lut_mapping_custom_lut():
    lut = read_classes_from_lut(LUT_FILE)
    # a lookup table with fewer classes, for which there is no built-in mapping
    names = lut["LabelName"]
    custom = lut[~names.str.endswith(("-Vessel", "-choroid-plexus", "insula"))].reset_index(drop=True)
    labels, labels_sag = get_labels_from_lut(custom)
    assert len(labels_sag) not in (96, 51, 21)

    sagittal_label = _sagittal_label_per_class(custom, len(labels_sag), use_lut=True)

    id_of = dict(zip(custom["LabelName"], custom["ID"], strict=True))
    for name, label, sag in zip(custom["LabelName"], labels, sagittal_label, strict=True):
        if name.startswith("Left-"):
            assert sag == id_of["Right-" + name.removeprefix("Left-")], name
        elif name.startswith("ctx-rh-"):
            assert sag == id_of["ctx-lh-" + name.removeprefix("ctx-rh-")], name
        else:
            assert sag == label, name
