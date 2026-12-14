"""Shared colormap helpers for corpus callosum visualizations."""

from collections.abc import Sequence

import matplotlib
import numpy as np
from matplotlib.colors import Colormap, LinearSegmentedColormap, ListedColormap, to_hex, to_rgba

_PREDEFINED_COLORS: dict[str, Sequence[tuple[float, str]]] = {
    "red_to_blue": (
        (0.0, "#ff0000"),
        (0.25, "#ffa500"),
        (0.5, "#969696"),
        (0.75, "#add8e6"),
        (1.0, "#0000ff"),
    ),
    "blue_to_red": (
        (0.0, "#0000ff"),
        (0.25, "#add8e6"),
        (0.5, "#969696"),
        (0.75, "#ffa500"),
        (1.0, "#ff0000"),
    ),
    "red_to_yellow": (
        (0.0, "#ff0000"),
        (0.33, "#ff5500"),
        (0.66, "#ffaa00"),
        (1.0, "#ffff00"),
    ),
    "yellow_to_red": (
        (0.0, "#ffff00"),
        (0.33, "#ffaa00"),
        (0.66, "#ff5500"),
        (1.0, "#ff0000"),
    ),
}

PREDEFINED_COLORMAPS = (*_PREDEFINED_COLORS, "diverging")

NEUTRAL_COLOR = "#969696"

# Exact normalized color anchors from WhipperSnapPy's ``heat_color`` overlay
# mapping, expressed on Matplotlib's [0, 1] colormap domain.
_WHIPPERSNAPPY_HEAT_COLORS: Sequence[tuple[float, tuple[float, float, float]]] = (
    (0.0, (0.0, 1.0, 1.0)),
    (1.0 / 3.0, (0.0, 0.0, 1.0)),
    (0.5, (0.0, 0.0, 0.5625)),
    (0.5, (0.5625, 0.0, 0.0)),
    (2.0 / 3.0, (1.0, 0.0, 0.0)),
    (1.0, (1.0, 1.0, 0.0)),
)


def get_colormap(name: str) -> Colormap:
    """Return a predefined or Matplotlib colormap.

    ``diverging`` matches WhipperSnapPy's FreeSurfer-style heat colors:
    negative values run cyan to dark blue and positive values run dark red to
    yellow. Any registered Matplotlib colormap name is also accepted.
    """
    if name.endswith("_r") and name[:-2] in PREDEFINED_COLORMAPS:
        return get_colormap(name[:-2]).reversed(name)
    if name == "diverging":
        return LinearSegmentedColormap.from_list(name, _WHIPPERSNAPPY_HEAT_COLORS)
    if name in _PREDEFINED_COLORS:
        return LinearSegmentedColormap.from_list(name, _PREDEFINED_COLORS[name])
    try:
        return matplotlib.colormaps[name]
    except KeyError as error:
        presets = ", ".join(PREDEFINED_COLORMAPS)
        raise ValueError(
            f"Unknown colormap '{name}'. Use a predefined colormap ({presets}) "
            "or a registered Matplotlib colormap name."
        ) from error


def as_plotly_colorscale(
    colormap: str | Colormap,
    samples: int = 256,
    neutral_range: tuple[float, float] | None = None,
    neutral_color: str = NEUTRAL_COLOR,
) -> list[list[float | str]]:
    """Convert a Matplotlib colormap into a Plotly colorscale.

    ``neutral_range`` is an interval of the colormap domain [0, 1] shown in ``neutral_color``; Plotly accepts repeated
    positions, so its edges are exact.

    The colorscale has at most ``samples`` entries, including the neutral interval's edges: the WebGL colormap of
    Plotly's Mesh3d accepts at most 256 entries and draws nothing for a trace with more.
    """
    cmap = get_colormap(colormap) if isinstance(colormap, str) else colormap
    lower = upper = 0.0
    num_edge_entries = 0
    if neutral_range is not None:
        lower, upper = max(0.0, neutral_range[0]), min(1.0, neutral_range[1])
        if lower > upper:
            neutral_range = None
        else:
            num_edge_entries = 2 * (0.0 < lower < 1.0) + 2 * (0.0 < upper < 1.0)
    num_samples = samples - num_edge_entries
    if num_samples < 2:
        raise ValueError("A Plotly colorscale requires at least two samples.")
    scale = [
        [float(position), to_hex(cmap(position), keep_alpha=False)] for position in np.linspace(0.0, 1.0, num_samples)
    ]
    if neutral_range is None:
        return scale
    neutral = to_hex(neutral_color, keep_alpha=False)
    scale = [[position, neutral if lower <= position <= upper else color] for position, color in scale]
    if 0.0 < lower < 1.0:
        scale += [[lower, to_hex(cmap(lower), keep_alpha=False)], [lower, neutral]]
    if 0.0 < upper < 1.0:
        scale += [[upper, neutral], [upper, to_hex(cmap(upper), keep_alpha=False)]]
    return sorted(scale, key=lambda entry: entry[0])


def resolve_color_range(
    values: np.ndarray,
    color_range: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Return finite, non-degenerate color limits for an overlay."""
    if color_range is not None:
        data_min, data_max = map(float, color_range)
        if not np.isfinite((data_min, data_max)).all():
            raise ValueError("Color range values must be finite.")
        if data_min >= data_max:
            raise ValueError("Color range minimum must be smaller than its maximum.")
        return data_min, data_max

    finite_values = np.asarray(values)[np.isfinite(values)]
    if finite_values.size == 0:
        raise ValueError("Cannot determine a color range without finite overlay values.")

    data_min = float(np.min(finite_values))
    data_max = float(np.max(finite_values))
    if data_min == data_max:
        half_width = max(abs(data_min), 1.0) * 1e-6
        data_min -= half_width
        data_max += half_width
    return data_min, data_max


def neutral_range_fraction(
    color_range: tuple[float, float],
    neutral_range: tuple[float, float],
) -> tuple[float, float] | None:
    """Return the neutral interval (data coordinates) in the colormap domain [0, 1], or None if it is empty."""
    data_min, data_max = color_range
    neutral_min, neutral_max = neutral_range
    if data_min >= data_max:
        raise ValueError("Color range minimum must be smaller than its maximum.")
    if neutral_min > neutral_max:
        raise ValueError("Neutral range minimum must not exceed its maximum.")
    if neutral_min == neutral_max:
        return None
    return (neutral_min - data_min) / (data_max - data_min), (neutral_max - data_min) / (data_max - data_min)


def neutral_mask(values: np.ndarray, neutral_range: tuple[float, float]) -> np.ndarray:
    """Return which (finite) values lie in ``neutral_range``, edges included; none if the interval is empty.

    Neutrality is decided on the data values, so values outside the color range are neutral exactly when they lie in
    ``neutral_range``.
    """
    values = np.asarray(values, dtype=float)
    neutral_min, neutral_max = neutral_range
    if neutral_min > neutral_max:
        raise ValueError("Neutral range minimum must not exceed its maximum.")
    if neutral_min == neutral_max:
        return np.zeros(values.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        return (values >= neutral_min) & (values <= neutral_max)


def with_neutral_range(
    colormap: str | Colormap,
    color_range: tuple[float, float],
    neutral_range: tuple[float, float],
    neutral_color: str = NEUTRAL_COLOR,
    samples: int = 1024,
) -> Colormap:
    """Return a colormap that shows the values in ``neutral_range`` (data coordinates) in ``neutral_color``.

    The colormap is resampled to about ``samples`` colors (a multiple of its own number of colors, so the other colors
    stay the same) and the colors in the neutral interval are replaced. A neutral interval narrower than one color
    still gets one.

    Only values inside ``color_range`` are covered: values outside it keep the colormap's under and over colors,
    because one color cannot be right for all of them when ``neutral_range`` extends beyond ``color_range``. Use
    :func:`neutral_mask` on the data values to show those in ``neutral_color``.
    """
    cmap = get_colormap(colormap) if isinstance(colormap, str) else colormap
    fraction = neutral_range_fraction(color_range, neutral_range)
    if fraction is None:
        return cmap
    num_colors = cmap.N * max(1, round(samples / cmap.N))
    centers = (np.arange(num_colors) + 0.5) / num_colors
    colors = cmap(centers)
    in_band = (centers >= fraction[0]) & (centers <= fraction[1])
    if not in_band.any() and fraction[0] <= 1.0 and fraction[1] >= 0.0:
        in_band[min(int(np.mean(np.clip(fraction, 0.0, 1.0)) * num_colors), num_colors - 1)] = True
    neutral = to_rgba(neutral_color)
    colors[in_band] = neutral
    return ListedColormap(colors, name=f"{cmap.name}_thresholded").with_extremes(
        bad=cmap.get_bad(), under=cmap.get_under(), over=cmap.get_over(),
    )
