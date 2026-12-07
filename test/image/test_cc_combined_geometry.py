"""Integration coverage for CC geometry, probability padding and template metadata."""

import json

import numpy as np
import pytest
import torch

from CorpusCallosum.data.read_write import convert_numpy_to_json_serializable
from CorpusCallosum.segmentation.inference import run_inference
from CorpusCallosum.shape.contour import CCContour, calculate_volume, contours_for_analysis_width
from CorpusCallosum.shape.mesh import CCMesh


@pytest.mark.parametrize("reverse", [False, True])
def test_mesh_upsampling_keeps_outward_normals_and_analysis_width(reverse):
    """Unequal contour sampling yields outward faces for either slab direction."""
    square = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    dense = np.insert(square, 1, [0., -1.], axis=0)
    contours = [
        CCContour(points.copy(), np.ones(len(points)), lr_position=position)
        for points, position in [(square, 1.), (dense, 0.), (square, -1.)]
    ]
    if reverse:
        contours.reverse()
    mesh = CCMesh.from_contours(contours)
    centers = mesh.v[mesh.t].mean(axis=1)
    normals = np.cross(mesh.v[mesh.t[:, 1]] - mesh.v[mesh.t[:, 0]],
                       mesh.v[mesh.t[:, 2]] - mesh.v[mesh.t[:, 0]])
    assert np.all(np.sum(centers[:, 1:] * normals[:, 1:], axis=1) > 0)
    np.testing.assert_allclose(mesh.mesh_vertex_colors, 1.)
    display_contours = contours_for_analysis_width(contours)
    np.testing.assert_allclose([c.lr_position for c in display_contours], [2.5, 0., -2.5])
    np.testing.assert_allclose([c.lr_position for c in contours], [-1., 0., 1.] if reverse else [1., 0., -1.])


@pytest.mark.parametrize("reverse", [False, True])
def test_contour_volume_uses_physical_slice_positions(reverse):
    """The five millimeter slab integrates the same area in either slice order."""
    points = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    positions = np.arange(-2., 3.)
    if reverse:
        positions = positions[::-1]
    contours = [CCContour(points.copy(), None, lr_position=position) for position in positions]
    assert calculate_volume(contours) == pytest.approx(20.)


def test_padded_softlabels_are_background_probabilities():
    """The cropped model output retains a normalized background outside its field of view."""
    class UniformModel(torch.nn.Module):
        def forward(self, inputs, scale_factor):
            return torch.zeros((len(inputs), 3, *inputs.shape[-2:]), device=inputs.device)

    labels, probabilities, crop_box = run_inference(
        UniformModel(), np.ones((9, 128, 128), dtype=np.float32),
        np.array([0., 64., 45.]), np.array([0., 64., 80.]), (1., 1.), device=torch.device("cpu"),
    )
    inside = np.zeros(probabilities.shape[:-1], dtype=bool)
    (i_start, i_stop), (a_start, a_stop) = crop_box
    inside[:, i_start:i_stop, a_start:a_stop] = True
    assert np.any(inside) and np.any(~inside)
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1.)
    np.testing.assert_allclose(probabilities[~inside], np.broadcast_to([1., 0., 0.], probabilities[~inside].shape))
    np.testing.assert_array_equal(labels[~inside], probabilities[~inside])


class _UniformModel(torch.nn.Module):
    def forward(self, inputs, scale_factor):
        return torch.zeros((len(inputs), 3, *inputs.shape[-2:]), device=inputs.device)


@pytest.mark.parametrize("ac, pc", [
    ([0., 10., 120.], [0., 12., 100.]),   # crop box beyond the anterior edge and above the superior edge
    ([0., 120., 15.], [0., 122., 5.]),    # crop box beyond the posterior and inferior edges (negative start)
])
def test_crop_box_at_the_image_border_is_clamped(ac, pc):
    """AC/PC close to the border must neither wrap around nor produce negative padding."""
    image = np.ones((9, 128, 128), dtype=np.float32)
    labels, probabilities, crop_box = run_inference(
        _UniformModel(), image, np.array(ac), np.array(pc), (1., 1.), device=torch.device("cpu"),
    )
    assert labels.shape[1:3] == probabilities.shape[1:3] == image.shape[1:]
    (i_start, i_stop), (a_start, a_stop) = crop_box
    assert 0 <= i_start < i_stop <= image.shape[1] and 0 <= a_start < a_stop <= image.shape[2]
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1.)


def test_crop_box_outside_the_image_is_an_error():
    """AC/PC far outside the image means the localization failed; this is reported instead of segmenting nothing."""
    with pytest.raises(ValueError, match="does not overlap the image"):
        run_inference(
            _UniformModel(), np.ones((9, 128, 128), dtype=np.float32),
            np.array([0., 400., 400.]), np.array([0., 400., 380.]), (1., 1.), device=torch.device("cpu"),
        )


def test_partial_metrics_produce_strict_json():
    """Failed or undefined measurements serialize as null throughout nested metrics."""
    metrics = {"slices": [None, {"curvature": np.array([np.nan, np.inf, -np.inf, 2.])}],
               "selected": np.int64(2), "complete": np.bool_(False)}
    encoded = json.dumps(convert_numpy_to_json_serializable(metrics), allow_nan=False)
    assert json.loads(encoded) == {"slices": [None, {"curvature": [None, None, None, 2.]}],
                                   "selected": 2, "complete": False}
