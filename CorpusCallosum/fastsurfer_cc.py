#!/usr/bin/env python3
# Copyright 2025 DeepMI Lab, German Center for Neurodegenerative Diseases(DZNE), Bonn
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

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from time import perf_counter_ns
from typing import Literal, cast, get_args

import nibabel as nib
import numpy as np
import torch
from monai.networks.nets import DenseNet
from neuroreg import LTA
from nibabel.freesurfer.mghformat import MGHHeader
from scipy.ndimage import affine_transform

from CorpusCallosum.data.constants import (
    CC_ANALYSIS_WIDTH_MM,
    CC_LABEL,
    DEFAULT_INPUT_PATHS,
    DEFAULT_OUTPUT_PATHS,
    FORNIX_LABEL,
    LOCALIZATION_RESOLUTION_MM,
    THIRD_VENTRICLE_LABEL,
)
from CorpusCallosum.data.read_write import convert_numpy_to_json_serializable, init_mgh_header
from CorpusCallosum.localization import inference as localization_inference
from CorpusCallosum.registration.midsagittal_plane_alignment import find_midplane_transform
from CorpusCallosum.segmentation import inference as segmentation_inference
from CorpusCallosum.segmentation import segmentation_postprocessing
from CorpusCallosum.shape.contour import CCContour
from CorpusCallosum.shape.contour import calculate_volume as calculate_cc_volume_contour
from CorpusCallosum.shape.postprocessing import (
    check_area_changes,
    make_subdivision_mask,
    offset_affine,
    recon_cc_surf_measures_multi,
)
from CorpusCallosum.utils.editing import add_file_suffix, load_manual_upright_segmentation, validate_landmarks_in_image
from CorpusCallosum.utils.mapping_helpers import (
    apply_transform_to_pt,
    apply_transform_to_volume,
    calc_mapping_to_standard_space,
    map_hard_segmentation_to_orig,
    map_softlabels_to_orig,
)
from CorpusCallosum.utils.types import CCMeasuresDict, SliceSelection, SubdivisionMethod
from FastSurferCNN.data_loader.conform import conform, is_conform
from FastSurferCNN.data_loader.data_utils import as_mgh_image
from FastSurferCNN.host_info import log_torch_info
from FastSurferCNN.segstats import HelpFormatter
from FastSurferCNN.utils import (
    AffineMatrix4x4,
    Image3d,
    Image4d,
    Mask3d,
    Shape3d,
    Vector2d,
    logging,
    nibabelImage,
)
from FastSurferCNN.utils.arg_types import path_or_none
from FastSurferCNN.utils.common import SubjectDirectory, find_device
from FastSurferCNN.utils.parallel import get_num_threads, serial_executor, shutdown_executors, thread_executor
from FastSurferCNN.utils.parser_defaults import modify_argument

logger = logging.get_logger(__name__)

CCMeasures = Literal[
    "areas",
    "thickness",
    "curvature",
    "midline_length",
    "circularity",
    "cc_index",
    "total_area",
    "total_perimeter",
    "thickness_profile",
    "curvature_subsegments",
    "curvature_body",
]


class ArgumentDefaultsHelpFormatter(HelpFormatter):
    """Help message formatter which adds default values to argument help."""

    def _get_help_string(self, action):
        """
        Add the default value to the option help message.
        """
        help = action.help
        if help is None:
            help = ""

        if "%(default)" not in help and not getattr(action, "required", False):
            if action.default is not argparse.SUPPRESS and not getattr(action.default, "DO_NOT_PRINT_DEFAULT", False):
                defaulting_nargs = [argparse.OPTIONAL, argparse.ZERO_OR_MORE]
                if action.option_strings or action.nargs in defaulting_nargs:
                    help += " (not used by default)" if action.default is None else " (default: %(default)s)"
        return help


class _FixFloatFormattingList(list):
    def __init__(self, items: Iterable, item_format_spec: str):
        self._format_spec = item_format_spec
        super().__init__(items)

    def __str__(self):
        return "[" + ", ".join(map(lambda x: format(x, self._format_spec), self)) + "]"


def _do_not_print(value):
    class _DoNotPrintGeneric(type(value)):
        DO_NOT_PRINT_DEFAULT = True

    return _DoNotPrintGeneric(value)


def make_parser() -> argparse.ArgumentParser:
    """Create the argument parse object for the pipeline."""
    from FastSurferCNN.utils.parser_defaults import add_arguments

    parser = argparse.ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)

    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        default=_do_not_print(0),  # bool cannot be subclassed, and 0 is falsy
        help="Log debug output as well.",
    )
    # Specify subject directory + subject ID, OR specify individual MRI and segmentation files + output paths
    add_arguments(parser, ["sd", "sid", "conformed_name", "aseg_name", "device"])

    def _set_help_sid(action):
        action.help = "The subject id to use."

    modify_argument(parser, "--sid", _set_help_sid)

    parser.add_argument(
        "--num_thickness_points", type=int, default=100, help="Number of points for thickness estimation."
    )
    parser.add_argument(
        "--subdivisions",
        type=float,
        nargs="*",
        metavar="FRAC",
        default=_FixFloatFormattingList([1 / 6, 1 / 2, 2 / 3, 3 / 4], ".3f"),
        help="List of subdivision fractions for the corpus callosum subsegmentation."
             "The method allows for an arbitrary number of fractions."
             "By default it uses following Hofer-Frahms convention.",
    )
    parser.add_argument(
        "--subdivision_method",
        default=_do_not_print("shape"),
        help="Method for contour subdivision. Options: <br>"
             "- shape (default): Intercallosal subdivision perpendicular to intercallosal line, <br>"
             "- vertical: orthogonal to the most anterior and posterior points in the AC/PC standardized CC contour, "
             "<br>"
             "- angular: subdivision based on equally spaced angles, as proposed by Hampel and colleagues, <br>"
             "- eigenvector: primary direction, same as FreeSurfers mri_cc.",
        choices=["shape", "vertical", "angular", "eigenvector"],
        metavar="SUBDIVISION_METHOD",
    )
    parser.add_argument(
        "--contour_smoothing",
        type=int,
        default=5,
        help="Number of Laplace smoothing iterations for the CC contour. Higher values mean a smoother CC outline, at "
             "the cost of precision.",
    )

    def _slice_selection(a: str) -> SliceSelection:
        if (b := a.lower()) in ("middle", "all"):
            return b
        try:
            slice_idx = int(a)
        except ValueError as e:
            raise argparse.ArgumentTypeError(f"must be 'middle', 'all' or a slice index, but got '{a}'") from e
        if slice_idx < 0:
            raise argparse.ArgumentTypeError(f"slice index must not be negative, but got {slice_idx}")
        return slice_idx

    parser.add_argument(
        "--slice_selection",
        type=_slice_selection,
        default=_do_not_print("all"),
        help="Which slices to process. Options: 'middle', 'all' (default), or a specific slice number.",
    )

    ######## OUTPUT PATHS #########
    # 4. Options for advanced, technical parameters
    advanced = parser.add_argument_group(
        title="Advanced options",
        description="Custom output paths, useful if no standard case directory is used. Relative paths are always "
                    "relative to <subject_dir> defined via --sd and --sid!",
    )
    add_arguments(advanced, ["threads", "seg_log"])
    advanced.add_argument(
        "--segmentation",
        "--seg",
        type=path_or_none,
        help="Output path for corpus callosum and fornix segmentation output.",
        default=Path(DEFAULT_OUTPUT_PATHS["segmentation"]),
    )
    advanced.add_argument(
        "--segmentation_manedit",
        type=path_or_none,
        help="Edited upright CC segmentation. If it contains fornix label 250, it is self-contained; otherwise the "
             "fornix is retained from the automatic segmentation output of a previous run.",
        default=None,
    )
    advanced.add_argument(
        "--segmentation_in_orig",
        type=path_or_none,
        help="Output path for corpus callosum and fornix segmentation output in the input MRI space.",
        default=DEFAULT_OUTPUT_PATHS["segmentation_in_orig"],
    )
    advanced.add_argument(
        "--cc_measures",
        type=path_or_none,
        help="Output path for surface-based corpus callosum measures describing shape and volume for each image slice.",
        default=Path(DEFAULT_OUTPUT_PATHS["cc_measures"]),
    )
    advanced.add_argument(
        "--cc_mid_measures",
        type=path_or_none,
        help="Output path for surface-based corpus callosum measures of the midslice describing CC shape and volume.",
        default=DEFAULT_OUTPUT_PATHS["cc_markers"],
    )
    advanced.add_argument(
        "--upright_lta",
        type=path_or_none,
        help="Output path for upright LTA transform. This makes sure the midplane is at 128 in LR direction, "
             "but no nodding correction is applied.",
        default=DEFAULT_OUTPUT_PATHS["upright_lta"],
    )
    advanced.add_argument(
        "--upright_volume",
        type=path_or_none,
        help="Output path for upright volume (input image with cc_up.lta applied).",
        default=None,
    )
    advanced.add_argument(
        "--orient_volume_lta",
        type=path_or_none,
        help="Output path for orientation volume LTA transform. This makes sure the midplane is the volume center, "
             "the anterior and posterior commissures are on the coordinate line, and the posterior commissure is "
             "at the origin - standardizing the head position.",
        default=DEFAULT_OUTPUT_PATHS["orient_volume_lta"],
    )
    advanced.add_argument(
        "--midplane_method",
        choices=["center", "fsaverage", "fsaverage_symmetry", "fsaverage_distance_map"],
        metavar="MIDPLANE_METHOD",
        default="fsaverage_symmetry",
        help="Midsagittal plane finding method. "
             "'center': center slice of the input volume, no alignment; "
             "'fsaverage': centroid-based alignment to fsaverage template; "
             "'fsaverage_symmetry': fsaverage alignment + LR label-symmetry shift refinement (default); "
             "'fsaverage_distance_map': fsaverage alignment + distance-map plane-fitting refinement.",
    )
    advanced.add_argument(
        "--ac_coords",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="Optional AC point as three floating-point coordinates in orig.mgz voxel space. Requires --pc_coords.",
        default=None,
    )
    advanced.add_argument(
        "--pc_coords",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="Optional PC point as three floating-point coordinates in orig.mgz voxel space. Requires --ac_coords.",
        default=None,
    )
    advanced.add_argument(
        "--qc_image",
        type=path_or_none,
        help="Output path for QC visualization image.",
        default=DEFAULT_OUTPUT_PATHS["qc_image"],
    )
    advanced.add_argument(
        "--save_template_dir",
        type=path_or_none,
        help="Directory path where to save contours.txt and thickness_values.txt files. These files can be used to "
             "visualize the CC shape and volume with the cc_visualization.py script.",
        default=None,
    )
    advanced.add_argument(
        "--thickness_image",
        type=path_or_none,
        help="Output path for thickness image.",
        default=DEFAULT_OUTPUT_PATHS["thickness_image"],
    )
    advanced.add_argument(
        "--surf",
        dest="cc_surf",
        type=path_or_none,
        help="Output path for surf file for visualization in freeview, use --save_template_dir and contours.txt to "
             "obtain source CC contours.",
        default=DEFAULT_OUTPUT_PATHS["cc_surf"],
    )
    advanced.add_argument(
        "--thickness_overlay",
        type=path_or_none,
        help="Output path for corpus callosum thickness overlay file for visualization in freeview, use "
             "--save_template_dir and thickness_values.txt to obtain source CC thickness values.",
        default=DEFAULT_OUTPUT_PATHS["cc_thickness_overlay"],
    )
    advanced.add_argument(
        "--cc_interactive_html",
        "--cc_html",
        dest="cc_html",
        type=path_or_none,
        help="Output path to the corpus callosum interactive 3D visualization HTML file.",
        default=DEFAULT_OUTPUT_PATHS["cc_html"],
    )
    advanced.add_argument(
        "--cc_surf_vtk",
        type=path_or_none,
        help=f"Output path for vtk file, showing the CC 3D mesh for visualization, use --save_template_dir and "
             f"contours.txt to obtain source CC contours. Example: {DEFAULT_OUTPUT_PATHS['cc_surf_vtk']}.",
        default=None,
    )
    advanced.add_argument(
        "--softlabels_cc",
        type=path_or_none,
        help=f"Output path for corpus callosum softlabels, which contains the soft labels of each voxel. "
             f"Example: {DEFAULT_OUTPUT_PATHS['softlabels_cc']}.",
        default=None,
    )
    advanced.add_argument(
        "--softlabels_fn",
        type=path_or_none,
        help=f"Output path for fornix softlabels, which contains the soft labels of each voxel. "
             f"Example: {DEFAULT_OUTPUT_PATHS['softlabels_fn']}.",
        default=None,
    )
    advanced.add_argument(
        "--softlabels_background",
        type=path_or_none,
        help=f"Output path for background softlabels, which contains the probability of each voxel. "
             f"Example: {DEFAULT_OUTPUT_PATHS['softlabels_background']}.",
        default=None,
    )
    ############ END OF OUTPUT PATHS ############
    return parser


def options_parse() -> argparse.Namespace:
    """Parse command line arguments for the pipeline."""
    parser = make_parser()
    args = parser.parse_args()

    if (args.ac_coords is None) != (args.pc_coords is None):
        parser.error("--ac_coords and --pc_coords must be supplied together.")

    # Reconstruct subject_dir from sd and sid (but sd might be stored as out_dir by parser_defaults)
    sd_value = getattr(args, "out_dir", None)
    if sd_value and hasattr(args, "sid") and args.sid:
        args.subject_dir = Path(sd_value) / args.sid
    else:
        args.subject_dir = None

    # Validation logic: must use either directory approach (--sd + --sid) OR file approach (--conf_name + --aseg_name)
    if sd_value:
        # Using directory approach - make sure sid was also provided
        if not (hasattr(args, "sid") and args.sid):
            parser.error("When using --sd, you must also provide --sid.")
    elif hasattr(args, "sid") and args.sid:
        # If sid is provided without sd, that's an error
        parser.error("When using --sid, you must also provide --sd.")
    elif hasattr(args, "conf_name") and args.conf_name:
        # Using file approach - make sure aseg_name was also provided
        if not (hasattr(args, "aseg_name") and args.aseg_name):
            parser.error("When using --conf_name, you must also provide --aseg_name.")
    elif hasattr(args, "aseg_name") and args.aseg_name:
        # If aseg_name is provided without conf_name, that's an error
        parser.error("When using --aseg_name, you must also provide --conf_name.")
    else:
        parser.error("You must specify either --sd and --sid OR both --conf_name and --aseg_name.")

    # If subject_dir is provided, set default paths for missing arguments
    if args.subject_dir:
        # Create standard FreeSurfer subdirectories
        if not args.conf_name:
            args.conf_name = args.subject_dir / DEFAULT_INPUT_PATHS["conf_name"]

        if not args.aseg_name:
            args.aseg_name = args.subject_dir / DEFAULT_INPUT_PATHS["aseg_name"]
    else:
        logger.warning("Not providing subject_dir leads to discarding of files with relative paths!")
        args.subject_dir = None
        for arg, path in (("--aseg_name", args.aseg_name), ("--conformed_name", args.conf_name)):
            if path is None or not Path(path).is_absolute():
                parser.error(
                    f"When not passing --sd <path>, arguments of --aseg_name and --conformed_name must be "
                    f"absolute! But the argument passed to {arg} was {path}, i.e. not absolute."
                )

        all_paths = (
            "segmentation",
            "segmentation_manedit",
            "segmentation_in_orig",
            "cc_measures",
            "upright_lta",
            "upright_volume",
            "orient_volume_lta",
            "cc_surf",
            "cc_surf_vtk",
            "softlabels_cc",
            "softlabels_fn",
            "softlabels_background",
            "cc_mid_measures",
            "thickness_overlay",
            "qc_image",
            "thickness_image",
            "cc_html",
        )

        warnings_paths = []
        # Create parent directories for all output paths
        for path_name in all_paths:
            path: Path | None = getattr(args, path_name, None)
            if isinstance(path, Path) and not args.subject_dir and not path.is_absolute():
                # set path to none in arguments
                warnings_paths.append(path_name)
                setattr(args, path_name, None)
        if warnings_paths:
            _warnings_paths = "' '".join(warnings_paths)
            logger.warning(
                f"Not writing '{_warnings_paths}', because --sd and --sid are not specified and "
                f"its paths are relative."
            )
    return args


def localize_ac_pc(
        orig_data: Image3d,
        aseg_nib: nibabelImage,
        orig2midslab_vox2vox: AffineMatrix4x4,
        model_localization: DenseNet,
        resample_shape: Shape3d,
        voxel_size: tuple[float, float] = (1., 1.),
) -> tuple[Vector2d, Vector2d]:
    """Localize anterior and posterior commissure points in the brain.

    Uses a trained model to detect AC and PC points in mid-sagittal slices,
    using the third ventricle as an anatomical reference. The localization model works on a fixed-size patch at the
    resolution it was trained at (LOCALIZATION_RESOLUTION_MM), so the slab is resampled to that resolution in the
    I and A axes for the localization and the detected points are mapped back to the midslab voxels.

    Parameters
    ----------
    orig_data : np.ndarray
        Array of intensity data.
    aseg_nib : nibabelImage
        Subject's segmentation image in native subject space.
    orig2midslab_vox2vox : np.ndarray
        Transformation matrix from subject/native voxels to the voxels of the midslab (the upright fsaverage-aligned
        slab around the midplane including one additional context slice on each side, LIA).
    model_localization : DenseNet
        Trained model for AC-PC detection.
    resample_shape : 3-tuple of ints
        Shape of the analysis slab (number of slices, I, A); two context slices are added for the localization.
    voxel_size : pair of floats, default=(1., 1.)
        Voxel size of the midslab in the I and A axes in mm.

    Returns
    -------
    ac_coords : np.ndarray
        AC voxel coordinates with shape (2,) containing its [I, A] (LIA axes 1 and 2) positions.
    pc_coords : np.ndarray
        PC voxel coordinates with shape (2,) containing its [I, A] (LIA axes 1 and 2) positions.
    """
    num_slices_to_analyze = resample_shape[0]
    # midslab voxels -> localization voxels: same slices, I and A at the resolution of the localization model
    # (midslab voxel i is at i * voxel_size mm from voxel 0, the localization grid shares voxel 0)
    midslab2loc_scale = np.asarray(voxel_size, dtype=float) / LOCALIZATION_RESOLUTION_MM
    orig2loc_vox2vox = np.diagflat([1., *midslab2loc_scale, 1.]) @ orig2midslab_vox2vox
    loc_in_plane_shape = np.ceil(np.asarray(resample_shape[1:]) * midslab2loc_scale).astype(int)
    resample_shape = (num_slices_to_analyze + 2, *map(int, loc_in_plane_shape))  # 2 for context slices
    _midslices_fut = thread_executor().submit(
        affine_transform,
        orig_data,
        np.linalg.inv(orig2loc_vox2vox),  # inverse is required for affine_transform
        output_shape=resample_shape,
        order=2,  # quadratic spline interpolation
        mode="constant",
        cval=0,
        # interpolating spline (passes through the voxel values, no smoothing), may overshoot at sharp edges, the
        # output keeps the input dtype, so for integer images (e.g. uint8), overshoots are clipped to the dtype range
        prefilter=True,
    )

    # get center of third ventricle from aseg and map to fsaverage space (voxel coordinates)
    third_ventricle_mask = np.asarray(aseg_nib.dataobj) == THIRD_VENTRICLE_LABEL
    if np.any(third_ventricle_mask):
        third_ventricle_center = np.argwhere(third_ventricle_mask).mean(axis=0)
        third_ventricle_center_vox = apply_transform_to_pt(
            third_ventricle_center, orig2loc_vox2vox, inv=False,
        )[1:]
    else:
        logger.warning(
            f"Input segmentation does not contain third-ventricle label {THIRD_VENTRICLE_LABEL}; "
            "using the center of the aligned localization field of view as the AC/PC crop anchor."
        )
        third_ventricle_center_vox = (np.asarray(resample_shape[1:], dtype=float) - 1) / 2

    # Get the analysis-width slab with 3 slices per inference
    # (cropping num_slices_to_analyze + 2 slices around the center).
    ac_coords, pc_coords = localization_inference.run_inference_on_slice(
        model_localization,
        _midslices_fut.result(),
        third_ventricle_center_vox,
    )

    # localization voxels -> midslab voxels
    return ac_coords / midslab2loc_scale, pc_coords / midslab2loc_scale


def select_requested_slice_results(
    slice_results: list[CCMeasuresDict | None],
    segmentation_depth: int,
    slice_selection: SliceSelection,
) -> tuple[list[CCMeasuresDict | None], int | None, bool]:
    """Align successful results to requested slices and select the target slice.

    Returns the results in the order of the requested slices (None for failed slices), the position of the selected
    result in that list, and whether it is a fallback: if the target slice failed, the nearest successful slice.
    """
    results_by_slice = {result["slice_index"]: result for result in slice_results if result is not None}
    if slice_selection == "all":
        requested_slice_indices = list(range(segmentation_depth))
        selected_slice_idx = segmentation_depth // 2
    elif slice_selection == "middle":
        selected_slice_idx = segmentation_depth // 2
        requested_slice_indices = [selected_slice_idx]
    else:
        selected_slice_idx = int(slice_selection)
        requested_slice_indices = [selected_slice_idx]

    requested_results = [results_by_slice.get(idx) for idx in requested_slice_indices]
    target_position = requested_slice_indices.index(selected_slice_idx)
    valid_positions = [i for i, result in enumerate(requested_results) if result is not None]
    if not valid_positions:
        return requested_results, None, False
    selected_position = min(valid_positions, key=lambda i: (abs(i - target_position), i))
    is_fallback = selected_position != target_position
    if is_fallback:
        logger.warning(
            f"Morphometry of the middle CC slice {selected_slice_idx} failed; using the nearest successful slice "
            f"{requested_results[selected_position]['slice_index']} instead."
        )
    return requested_results, selected_position, is_fallback


def calculate_complete_contour_volume(
    contours: list[CCContour],
    num_failed_slices: int,
) -> float | None:
    """Calculate contour volume only when the requested slab is complete."""
    if num_failed_slices > 0 or len(contours) <= 1:
        return None
    return calculate_cc_volume_contour(contours, width=CC_ANALYSIS_WIDTH_MM)


def segment_cc(
        midslices: Image3d,
        ac_coords: Vector2d,
        pc_coords: Vector2d,
        aseg_nib: nibabelImage,
        model_segmentation: "torch.nn.Module",
) -> tuple[Mask3d, Image4d]:
    """Segment the corpus callosum using a trained model.

    Performs corpus callosum segmentation on mid-sagittal slices using a trained model, with AC-PC points as anatomical
    references. Includes post-processing to clean the segmentation.

    Parameters
    ----------
    midslices : np.ndarray
        Array of mid-sagittal slices in upright space and LIA-orientation.
    ac_coords : np.ndarray
        AC voxel coordinates with shape (2,) containing its [I, A] (LIA axes 1 and 2) positions.
    pc_coords : np.ndarray
        PC voxel coordinates with shape (2,) containing its [I, A] (LIA axes 1 and 2) positions.
    aseg_nib : nibabelImage
        Subject's segmentation image (used for the voxel size).
    model_segmentation : torch.nn.Module
        Trained model for CC segmentation.

    Returns
    -------
    cc_seg_labels : np.ndarray
        Label map of the corpus callosum (CC_LABEL) and fornix (FORNIX_LABEL), 0 elsewhere, in upright space and
        LIA-orientation.
    cc_softlabels : np.ndarray
        Soft label probabilities in upright space and LIA-orientation of shape (L, I, A, C=3), channels are
        background, CC, and fornix.
    """
    pre_clean_segmentation, cc_softlabels, crop_box = segmentation_inference.run_inference_on_slice(
        model_segmentation,
        midslices,
        ac_center=ac_coords,
        pc_center=pc_coords,
        voxel_size=nib.as_closest_canonical(aseg_nib).header.get_zooms()[2:0:-1],  # convert from RAS to LIA
    )

    cc_seg_labels, cc_volume_mask = segmentation_postprocessing.clean_cc_segmentation(pre_clean_segmentation)

    # print a warning if the cc_volume_mask touches the edge of the region segmented by the model (the crop box around
    # AC and PC, outside the segmentation is padded as background), the crop box may also coincide with the image edge
    truncated_sides = []
    # LIA: the index increases towards inferior (axis 1) and anterior (axis 2)
    for axis, sides, (start, stop) in zip((1, 2), (("superior", "inferior"), ("posterior", "anterior")), crop_box,
                                          strict=True):
        for side, idx in zip(sides, (start, stop - 1), strict=True):
            if 0 <= idx < cc_volume_mask.shape[axis] and np.any(np.take(cc_volume_mask, idx, axis=axis)):
                truncated_sides.append(side)
    if truncated_sides:
        logger.warning(
            f"QC flag: The CC segmentation touches the {', '.join(truncated_sides)} edge of the segmented "
            f"field-of-view (crop box around AC/PC), the CC might be truncated!"
        )

    # Make the softlabels consistent with the cleaned segmentation: voxels removed during cleaning become background,
    # voxels added during cleaning (connections between CC components) become CC
    changed_mask = pre_clean_segmentation != cc_seg_labels
    for channel, label_id in enumerate((0, CC_LABEL, FORNIX_LABEL)):
        cc_softlabels[changed_mask, channel] = np.equal(cc_seg_labels[changed_mask], label_id)

    return cc_seg_labels, cc_softlabels


def main(
        conf_name: str | Path,
        aseg_name: str | Path,
        subject_dir: str | Path,
        slice_selection: SliceSelection = "middle",
        num_thickness_points: int = 100,
        subdivisions: list[float] | None = None,
        subdivision_method: SubdivisionMethod = "shape",
        contour_smoothing: int = 5,
        save_template_dir: str | Path | None = None,
        device: str | torch.device = "auto",
        upright_volume: str | Path | None = None,
        segmentation: str | Path | None = None,
        segmentation_manedit: str | Path | None = None,
        cc_measures: str | Path | None = None,
        cc_mid_measures: str | Path | None = None,
        upright_lta: str | Path | None = None,
        orient_volume_lta: str | Path | None = None,
        midplane_method: str = "fsaverage_symmetry",
        cc_surf: str | Path | None = None,
        cc_thickness_overlay: str | Path | None = None,
        cc_html: str | Path | None = None,
        cc_surf_vtk: str | Path | None = None,
        segmentation_in_orig: str | Path | None = None,
        qc_image: str | Path | None = None,
        thickness_image: str | Path | None = None,
        softlabels_cc: str | Path | None = None,
        softlabels_fn: str | Path | None = None,
        softlabels_background: str | Path | None = None,
        ac_coords: Iterable[float] | None = None,
        pc_coords: Iterable[float] | None = None,
) -> Literal[0] | str:
    """Main pipeline function for corpus callosum analysis.

    This function performs the complete corpus callosum analysis pipeline including
    registration, landmark detection, segmentation, and morphometry analysis.

    Parameters
    ----------
    conf_name : str or Path
        Path to input MRI file.
    aseg_name : str or Path
        Path to input segmentation file.
    subject_dir : str or Path
        FastSurfer/FreeSurfer subject directory and directory for output files.
    slice_selection : "middle", "all" or int, default="middle"
        Which slices to process.
    num_thickness_points : int, default=100
        Number of points for thickness estimation.
    subdivisions : list[float], optional
        List of subdivision fractions for CC subsegmentation.
    subdivision_method : any of "shape", "vertical", "angular", "eigenvector", default="shape"
        Method for contour subdivision.
    contour_smoothing : int, default=5
        Number of Laplace smoothing iterations of the contour polygon (lapy Polygon.smooth_laplace).
    save_template_dir : str or Path, optional
        Directory path where to save contours.txt and thickness_values.txt files. These files can be used to visualize
        the CC shape and volume in 3D. Files are only saved, if a valid directory path is passed.
    device : str, default="auto"
        Device to run inference on ('auto', 'cpu', 'cuda', or 'cuda:X').
    upright_volume : str or Path, optional
        Path to save upright volume.
    segmentation : str or Path, optional
        Path to save segmentation.
    segmentation_manedit : str or Path, optional
        Path to an edited upright CC segmentation. A file containing fornix label 250 is self-contained; otherwise
        the fornix is retained from the automatic segmentation outputs of a previous run.
    cc_measures : str or Path, optional
        Path to save post-processing results.
    cc_mid_measures : str or Path, optional
        Path to save CC markers.
    upright_lta : str or Path, optional
        Path to save upright LTA transform.
    orient_volume_lta : str or Path, optional
        Path to save orientation transform.
    cc_surf : str or Path, optional
        Path to save surface file.
    cc_thickness_overlay : str or Path, optional
        Path to save overlay file.
    cc_html : str or Path, optional
        Path to save HTML visualization.
    cc_surf_vtk : str or Path, optional
        Path to save VTK file.
    segmentation_in_orig : str or Path, optional
        Path to save segmentation in original space.
    qc_image : str or Path, optional
        Path to save QC images.
    thickness_image : str or Path, optional
        Path to save thickness visualization.
    softlabels_cc : str or Path, optional
        Path to save CC soft labels.
    softlabels_fn : str or Path, optional
        Path to save fornix soft labels.
    softlabels_background : str or Path, optional
        Path to save background soft labels.
    ac_coords : tuple of float, optional
        Supplied AC voxel coordinates in original image space; requires ``pc_coords``.
    pc_coords : tuple of float, optional
        Supplied PC voxel coordinates in original image space; requires ``ac_coords``.

    Returns
    -------
    0 or str
        0 if successful, otherwise an error message.

    Raises
    ------
    This function does not follow the convention "main does not raise exceptions" yet.

    Notes
    -----
    The function saves outputs to the specified paths (see DEFAULT_OUTPUT_PATHS in CorpusCallosum.data.constants for
    the defaults relative to the subject directory), e.g.:
    - stats/callosum.CC.midslice.json and stats/callosum.CC.all_slices.json: landmarks and measurements.
    - mri/callosum.CC.upright.mgz and mri/callosum.CC.orig.mgz: CC segmentation in upright and original space.
    - mri/transforms/cc_up.lta and mri/transforms/orient_volume.lta: transforms to upright and standardized space.
    - surf/callosum.surf and surf/callosum.thickness.w: CC surface and thickness overlay.
    - QC images and visualizations.

    The pipeline consists of the following steps:
    1. Initializes environment and loads models.
    2. Registers input image to fsaverage space.
    3. Detects AC and PC points.
    4. Segments the corpus callosum.
    5. Performs enhanced post-processing analysis.
    6. Saves results and visualizations.
    """
    start = perf_counter_ns()

    if subdivisions is None:
        subdivisions = [1 / 6, 1 / 2, 2 / 3, 3 / 4]

    subject_dir = Path("/dev/null/no-subject-dir" if subject_dir is None else subject_dir)

    logger.info("Starting corpus callosum analysis pipeline")
    logger.info(f"Input MRI: {conf_name}")
    logger.info(f"Input segmentation: {aseg_name}")
    logger.info(f"Output directory: {subject_dir}")

    # Convert all paths to Path objects
    sd = SubjectDirectory(
        subject_dir.parent,
        id=subject_dir.name,
        conf_name=conf_name,
        aseg_name=aseg_name,
        save_template_dir=save_template_dir,
        upright_volume=upright_volume,
        cc_segmentation=segmentation,
        cc_segmentation_manedit=segmentation_manedit,
        cc_measures=cc_measures,
        cc_mid_measures=cc_mid_measures,
        upright_lta=upright_lta,
        cc_orient_volume_lta=orient_volume_lta,
        cc_surf=cc_surf,
        cc_thickness_overlay=cc_thickness_overlay,
        cc_html=cc_html,
        cc_mesh=cc_surf_vtk,
        cc_orig_segfile=segmentation_in_orig,
        cc_qc_image=qc_image,
        cc_thickness_image=thickness_image,
        cc_softlabels_cc=softlabels_cc,
        cc_softlabels_fn=softlabels_fn,
        cc_softlabels_background=softlabels_background,
    )

    # Validate subdivision fractions
    if any(i < 0 or i > 1 for i in subdivisions):
        error_message = f"Subdivision fractions must be between 0 and 1, but got: {subdivisions}"
        logger.error(error_message)
        return error_message

    #### setup variables
    futures = []

    manual_edit = sd.has_attribute("cc_segmentation_manedit")
    supplied_landmarks = ac_coords is not None or pc_coords is not None

    # --threads only reaches FastSurfer's own executors, so hand it to torch as well
    torch.set_num_threads(get_num_threads())

    # load only models needed by the selected path
    device = find_device(device)
    logger.info(f"Using device: {device}")
    log_torch_info(logger)

    logger.info("Loading models")
    _model_localization = (
        None if supplied_landmarks else thread_executor().submit(localization_inference.load_model, device=device)
    )
    _model_segmentation = (
        None if manual_edit else thread_executor().submit(segmentation_inference.load_model, device=device)
    )

    _aseg_fut = thread_executor().submit(nib.load, sd.filename_by_attribute("aseg_name"))
    orig = cast(nibabelImage, nib.load(sd.conf_name))

    # check that the image is conformed, the affine should not change (under no circumstance)
    _orig_affine = orig.affine
    if not is_conform(orig, vox_size=None, img_size=None, orientation=None):
        logger.info("Robust rescaling of input intensities.")
        # orig will remain the same class
        orig = conform(orig, vox_size=None, img_size=None, orientation=None)
        if not np.allclose(_orig_affine, orig.affine):
            error_message = "Conforming the image should not change the affine, but it did!"
            logger.error(error_message)
            return error_message

    # MGH header of orig, e.g. for LTA geometries and surfaces; converting a NIfTI header directly
    # (MGHHeader.from_header) does not carry over dimensions, voxel sizes and orientation
    orig_header: MGHHeader = orig.header if isinstance(orig.header, MGHHeader) else nib.MGHImage.from_image(orig).header

    try:
        ac_coords_orig, pc_coords_orig = validate_landmarks_in_image(ac_coords, pc_coords, orig.shape)
    except ValueError as e:
        logger.error(str(e))
        return str(e)

    # Analysis-width slab around the midplane (guaranteed to be aligned RAS by as_closest_canonical).
    vox_size_ras: tuple[float, float, float] = nib.as_closest_canonical(orig).header.get_zooms()
    vox_size = vox_size_ras[0], vox_size_ras[2], vox_size_ras[1]  # convert from RAS to LIA
    slices_to_analyze = int(np.ceil(CC_ANALYSIS_WIDTH_MM / vox_size[0]))
    # slices_to_analyze must be odd
    if slices_to_analyze % 2 == 0:
        slices_to_analyze += 1
    if slice_selection not in ("middle", "all") and not 0 <= int(slice_selection) < slices_to_analyze:
        error_message = (
            f"The slice index {slice_selection} passed as slice_selection is out of range, it must be in "
            f"[0, {slices_to_analyze - 1}] for {slices_to_analyze} slices at {vox_size[0]:.3f} mm resolution."
        )
        logger.error(error_message)
        return error_message

    logger.info(
        f"Segmenting {slices_to_analyze} slices ({CC_ANALYSIS_WIDTH_MM:g} mm width at "
        f"{vox_size[0]:.3f} mm resolution, "
        "center around the mid-sagittal plane)"
    )

    aseg_img = cast(nibabelImage, _aseg_fut.result())

    if not np.allclose(aseg_img.affine, orig.affine):
        error_message = "Input MRI and segmentation are not aligned! Please check your input files."
        logger.error(error_message)
        return error_message

    try:
        midplane = find_midplane_transform(
            orig=orig,
            aseg_img=aseg_img,
            midplane_method=midplane_method,
            ac_coords_orig=ac_coords_orig,
            pc_coords_orig=pc_coords_orig,
        )
    except ValueError as e:
        logger.error(str(e))
        return str(e)
    orig2fsavg_vox2vox = midplane.orig2fsavg_vox2vox
    fsavg_vox2ras = midplane.fsavg_vox2ras
    fsavg_header_dict = midplane.fsavg_header_dict
    base_middle_vox = midplane.base_middle_vox
    midline_shift_vox = midplane.midline_shift_vox
    midline_shift_diagnostics = midplane.midline_shift_diagnostics
    orig2fsavg_ras2ras = fsavg_vox2ras @ orig2fsavg_vox2vox @ np.linalg.inv(orig.affine)
    fsavg_header = init_mgh_header(orig_header, fsavg_header_dict)

    # start saving upright volume, this is the image in fsaverage space but not yet oriented via AC-PC
    if sd.has_attribute("upright_volume"):
        # upright == fsaverage-aligned
        futures.append(
            thread_executor().submit(
                apply_transform_to_volume,
                orig,
                orig2fsavg_vox2vox,
                save_vox2ras=fsavg_vox2ras,
                output_path=sd.filename_by_attribute("upright_volume"),
                output_size=fsavg_header["dims"][:3],
            )
        )

    # calculate affine for segmentation volume
    fsavg2midslice_vox2vox: AffineMatrix4x4 = offset_affine([-base_middle_vox, 0, 0])
    orig2midslice_vox2vox = fsavg2midslice_vox2vox @ orig2fsavg_vox2vox

    # calculate vox2vox for input resampling volumes
    def _orig2midslab_vox2vox(additional_context: int = 0) -> AffineMatrix4x4:
        fsavg2midslab = offset_affine([slices_to_analyze // 2 + additional_context // 2, 0, 0])
        # first, orig->fsaverage, then fsaverage->midslab (all in vox2vox)
        return fsavg2midslab @ orig2midslice_vox2vox

    # first, midslice->fsaverage in vox2vox, then vox2ras in fsaverage space
    fsavg2midslab_vox2vox = offset_affine([slices_to_analyze // 2, 0, 0]) @ fsavg2midslice_vox2vox
    fsaverage_midslab_vox2ras: AffineMatrix4x4 = fsavg_vox2ras @ np.linalg.inv(fsavg2midslab_vox2vox)

    #### resolve landmarks and segmentation
    target_shape: Shape3d = (slices_to_analyze, fsavg_header["dims"][1], fsavg_header["dims"][2])
    if ac_coords_orig is not None and pc_coords_orig is not None:
        logger.info("Using supplied AC/PC coordinates from orig.mgz voxel space")
        ac_coords_vox = apply_transform_to_pt(ac_coords_orig, orig2midslice_vox2vox)[1:]
        pc_coords_vox = apply_transform_to_pt(pc_coords_orig, orig2midslice_vox2vox)[1:]
        landmark_source = "supplied"
    else:
        logger.info("Starting AC/PC localization")
        assert _model_localization is not None
        ac_coords_vox, pc_coords_vox = localize_ac_pc(
            np.asarray(orig.dataobj),
            aseg_img,
            _orig2midslab_vox2vox(additional_context=2),
            _model_localization.result(),
            target_shape,
            voxel_size=(float(vox_size[1]), float(vox_size[2])),
        )
        landmark_source = "model"

    num_context = 8  # 8 extra in x-direction for context slices
    target_shape: Shape3d = (slices_to_analyze + num_context, fsavg_header["dims"][1], fsavg_header["dims"][2])
    midslices: Image3d = affine_transform(
        np.asarray(orig.dataobj),
        np.linalg.inv(
            _orig2midslab_vox2vox(additional_context=num_context)
        ),  # inverse is required for affine_transform
        output_shape=target_shape,
        order=2,  # quadratic spline interpolation
        mode="constant",
        cval=0,
        # interpolating spline (passes through the voxel values, no smoothing), may overshoot at sharp edges, the
        # output keeps the input dtype, so for integer images (e.g. uint8), overshoots are clipped to the dtype range
        prefilter=True,
    )
    cc_fn_softlabels: Image4d | None
    manual_has_fornix = False
    if manual_edit:
        logger.info(f"Using manual upright CC segmentation {sd.filename_by_attribute('cc_segmentation_manedit')}")
        try:
            cc_fn_seg_labels, manual_has_fornix = load_manual_upright_segmentation(
                automatic_path=(
                    sd.filename_by_attribute("cc_segmentation") if sd.has_attribute("cc_segmentation") else None
                ),
                manual_path=sd.filename_by_attribute("cc_segmentation_manedit"),
                expected_shape=(slices_to_analyze, fsavg_header["dims"][1], fsavg_header["dims"][2]),
                expected_affine=fsaverage_midslab_vox2ras,
            )
        except ValueError as e:
            logger.error(str(e))
            return str(e)
        cc_fn_softlabels = None
        segmentation_source = "manual"
    else:
        logger.info("Starting corpus callosum segmentation")
        assert _model_segmentation is not None
        cc_fn_seg_labels, cc_fn_softlabels = segment_cc(
            midslices,
            ac_coords_vox,
            pc_coords_vox,
            aseg_img,
            _model_segmentation.result(),
        )
        segmentation_source = "model"

        # save automatic segmentation softlabels
        for i, (attr, name) in enumerate((("background",) * 2, ("cc", "Corpus Callosum"), ("fn", "Fornix"))):
            if sd.has_attribute(f"cc_softlabels_{attr}"):
                logger.info(f"Saving {name} softlabels to {sd.filename_by_attribute(f'cc_softlabels_{attr}')}")
                futures.append(
                    thread_executor().submit(
                        nib.save,
                        # these are probabilities, so ask for float; the header is the conformed
                        # image's and carries uchar
                        as_mgh_image(
                            cc_fn_softlabels[..., i],
                            fsaverage_midslab_vox2ras,
                            orig_header,
                            dtype=np.float32,
                        ),
                        sd.filename_by_attribute(f"cc_softlabels_{attr}"),
                    )
                )

        if sd.has_attribute("cc_segmentation"):
            _cc_seg_path = sd.filename_by_attribute("cc_segmentation")
            _cc_seg_path.parent.mkdir(exist_ok=True, parents=True)
            logger.info(f"Saving CC segmentation to {_cc_seg_path}")
            futures.append(
                thread_executor().submit(
                    nib.save,
                    as_mgh_image(cc_fn_seg_labels, fsaverage_midslab_vox2ras, orig_header),
                    _cc_seg_path,
                )
            )

    logger.info(f"Processing slices with selection mode: {slice_selection}")
    try:
        (
            slice_results,
            slice_io_futures,
            cc_contours,
            num_failed_slices,
            _,
        ) = recon_cc_surf_measures_multi(
            segmentation=cc_fn_seg_labels,
            slice_selection=slice_selection,
            orig_header=orig_header,
            fsavg2midslab_vox2vox=fsavg2midslab_vox2vox,
            fsavg_vox2ras=fsavg_vox2ras,
            orig2fsavg_vox2vox=orig2fsavg_vox2vox,
            midslices=midslices,
            ac_coords_vox=ac_coords_vox,
            pc_coords_vox=pc_coords_vox,
            num_thickness_points=num_thickness_points,
            subdivisions=subdivisions,
            subdivision_method=cast(SubdivisionMethod, subdivision_method),
            contour_smoothing=contour_smoothing,
            subject_dir=sd,
        )
        futures.extend(slice_io_futures)
    except Exception as e:
        logger.error(f"CC morphometry analysis failed: {e}")
        logger.exception(e)
        # We continue to save what we have
        slice_results = []
        slice_io_futures = []
        cc_contours = []
        num_failed_slices = cc_fn_seg_labels.shape[0] if slice_selection == "all" else 1

    requested_slice_results, selected_slice_position, selected_slice_is_fallback = select_requested_slice_results(
        slice_results,
        cc_fn_seg_labels.shape[0],
        slice_selection,
    )
    middle_slice_result = None if selected_slice_position is None else requested_slice_results[selected_slice_position]
    selected_slice_idx = middle_slice_result["slice_index"] if middle_slice_result is not None else None

    # Filter out failed results for aggregate processing while retaining the
    # requested slice positions for JSON output and midslice selection.
    valid_slice_results = [result for result in slice_results if result is not None]
    valid_cc_contours = [c for c in cc_contours if c is not None]
    outer_contours = []
    cc_volume_contour = None

    if not valid_slice_results:
        logger.error("No valid CC morphometry results found for any slice.")
    else:
        if num_failed_slices > 0:
            logger.warning(
                f"QC flag: CC morphometry analysis failed for {num_failed_slices} of "
                f"{num_failed_slices + len(valid_cc_contours)} slices. Results will only be included/saved for "
                f"successful slices!"
            )
        # the full CC contour is the last of the split contours (the others are the subdivisions)
        outer_contours = [slice_result["split_contours"][-1] for slice_result in valid_slice_results]

        if num_failed_slices == 0 and len(outer_contours) > 1 and not check_area_changes(outer_contours):
            logger.warning(
                "Notable area differences were detected between consecutive CC slices. "
                "Consider reviewing the segmentation."
            )

    # Map automatic soft labels or the edited hard CC mask to original space.
    if sd.has_attribute("cc_orig_segfile"):
        if middle_slice_result is not None and len(middle_slice_result["split_contours"]) <= 5:
            cc_subseg_midslice = make_subdivision_mask(
                (cc_fn_seg_labels.shape[1], cc_fn_seg_labels.shape[2]),
                middle_slice_result["subdivision_lines"],
                vox2ras=fsavg_vox2ras @ np.linalg.inv(fsavg2midslice_vox2vox),
            )
        else:
            if middle_slice_result is None:
                logger.warning("No valid middle slice result found, skipping sub-division of output segmentation.")
            else:
                logger.warning("Too many subsegments for lookup table, skipping sub-division of output segmentation.")
            cc_subseg_midslice = None
        # if num_threads is not large enough (>1), this might be blocking ; serial_executor runs the function in submit
        executor = thread_executor() if get_num_threads() > 2 else serial_executor()
        if manual_edit:
            automatic_orig_path = sd.filename_by_attribute("cc_orig_segfile")
            if not manual_has_fornix and not automatic_orig_path.is_file():
                error_message = (
                    f"Manual upright segmentation does not contain fornix label {FORNIX_LABEL}, and automatic "
                    f"original-space segmentation {automatic_orig_path} is missing. Supply the fornix in the manual "
                    "segmentation or run FastSurfer-CC once without edits."
                )
                logger.error(error_message)
                return error_message
            if cc_subseg_midslice is None:
                error_message = "Cannot map the edited CC to original space without a valid middle-slice subdivision."
                logger.error(error_message)
                return error_message
            futures.append(
                executor.submit(
                    map_hard_segmentation_to_orig,
                    edited_segmentation=cc_fn_seg_labels,
                    reference_image=orig,
                    orig2slab_vox2vox=_orig2midslab_vox2vox(),
                    cc_subseg_midslice=cc_subseg_midslice,
                    orig2midslice_vox2vox=orig2midslice_vox2vox,
                    output_path=add_file_suffix(automatic_orig_path, "manedit"),
                    automatic_orig_segmentation=None if manual_has_fornix else nib.load(automatic_orig_path),
                )
            )
        else:
            assert cc_fn_softlabels is not None
            futures.append(
                executor.submit(
                    map_softlabels_to_orig,
                    cc_fn_softlabels=cc_fn_softlabels,
                    orig=orig,
                    orig_space_segmentation_path=sd.filename_by_attribute("cc_orig_segfile"),
                    orig2slab_vox2vox=_orig2midslab_vox2vox(),
                    cc_subseg_midslice=cc_subseg_midslice,
                    orig2midslice_vox2vox=orig2midslice_vox2vox,
                )
            )

    metrics: tuple[CCMeasures] = get_args(CCMeasures)

    # Record key metrics for middle slice
    if middle_slice_result is not None:
        output_metrics_middle_slice = {metric: middle_slice_result[metric] for metric in metrics}
    else:
        logger.warning("Middle slice morphometry failed, no middle slice metrics available.")
        output_metrics_middle_slice = {}

    # Create enhanced output dictionary with all slice results
    per_slice_output_dict = {
        "slices": [
            convert_numpy_to_json_serializable({metric: result[metric] for metric in metrics}) if result else None
            for result in requested_slice_results
        ],
    }

    ########## Save outputs ##########
    additional_metrics = {}

    cc_mask = np.equal(cc_fn_seg_labels, CC_LABEL)
    slices_without_cc = np.flatnonzero(~np.any(cc_mask, axis=(1, 2)))
    if len(slices_without_cc) > 0:
        logger.warning(
            f"QC flag: The CC segmentation is empty in slice(s) {slices_without_cc.tolist()} of the "
            f"{cc_mask.shape[0]} analyzed slices, the CC voxel count will be underestimated."
        )
    cc_num_voxel: float | None
    try:
        cc_num_voxel = segmentation_postprocessing.get_cc_num_voxel(
            desired_width_mm=CC_ANALYSIS_WIDTH_MM,
            cc_mask=cc_mask,
            voxel_size=vox_size,  # in LIA order
        )
    except Exception as e:
        logger.warning(f"QC flag: Could not compute the CC voxel count: {e}")
        cc_num_voxel = None
    additional_metrics["cc_num_voxel"] = cc_num_voxel
    voxel_volume = np.prod(vox_size)
    additional_metrics["voxel_volume"] = voxel_volume

    cc_volume_contour = calculate_complete_contour_volume(valid_cc_contours, num_failed_slices)
    if cc_volume_contour is not None:
        if cc_num_voxel is not None:
            logger.info(
                f"CC voxel count: {cc_num_voxel} at {voxel_volume:.2f} mm^3 voxel volume => "
                f"{cc_num_voxel * voxel_volume:.2f} mm^3"
            )
        logger.info(f"CC volume contour: {cc_volume_contour}")
    elif num_failed_slices > 0:
        logger.warning("Skipping contour-based CC volume because the requested slice set is incomplete.")

    # surface-based volume estimate (not PV-corrected); only valid if all slices processed successfully
    additional_metrics["cc_volume"] = cc_volume_contour
    additional_metrics["cc_num_failed_slices"] = num_failed_slices

    # get ac and pc in all spaces
    ac_coords_vox_3d, pc_coords_vox_3d = (np.hstack((0, c)) for c in (ac_coords_vox, pc_coords_vox))
    ac_coords_3d, pc_coords_3d = nib.affines.apply_affine(
        np.linalg.inv(fsavg2midslice_vox2vox),
        (ac_coords_vox_3d, pc_coords_vox_3d),
    )
    standardized2orig_vox2vox, ac_coords_standardized, pc_coords_standardized, ac_coords_orig, pc_coords_orig = (
        calc_mapping_to_standard_space(
            fsavg_header["dims"][:3], ac_coords_3d, pc_coords_3d, orig2fsavg_vox2vox, vox_size=vox_size
        )
    )

    # write output dict as csv
    additional_metrics["ac_center"] = ac_coords_orig
    additional_metrics["pc_center"] = pc_coords_orig
    additional_metrics["ac_center_oriented_volume"] = ac_coords_standardized
    additional_metrics["pc_center_oriented_volume"] = pc_coords_standardized
    additional_metrics["ac_center_upright"] = ac_coords_3d
    additional_metrics["pc_center_upright"] = pc_coords_3d
    additional_metrics["slices_in_segmentation"] = slices_to_analyze
    additional_metrics["voxel_size"] = np.asarray(orig.header.get_zooms(), dtype=float).tolist()
    additional_metrics["num_thickness_points"] = num_thickness_points
    additional_metrics["subdivision_method"] = subdivision_method
    additional_metrics["subdivision_ratios"] = subdivisions
    additional_metrics["selected_morphometry_slice"] = selected_slice_idx
    additional_metrics["selected_morphometry_slice_position"] = selected_slice_position
    additional_metrics["selected_morphometry_slice_is_fallback"] = selected_slice_is_fallback
    additional_metrics["contour_smoothing"] = contour_smoothing
    additional_metrics["slice_selection"] = slice_selection
    additional_metrics["midline_refine_shift_vox"] = float(midline_shift_vox)
    additional_metrics["midline_refine_diagnostics"] = midline_shift_diagnostics
    additional_metrics["landmark_source"] = landmark_source
    additional_metrics["segmentation_source"] = segmentation_source

    # QC checks
    if len(outer_contours) > 1 and cc_volume_contour is not None and cc_num_voxel is not None:
        cc_volume_voxel = cc_num_voxel * voxel_volume
        max_vol = max(cc_volume_voxel, cc_volume_contour)
        if max_vol > 0 and abs(cc_volume_voxel - cc_volume_contour) / max_vol > 0.2:
            logger.warning(
                f"QC flag: CC volume estimates differ by more than 20% "
                f"(segmentation: {cc_volume_voxel:.2f} mm³, contour: {cc_volume_contour:.2f} mm³); "
                "this can happen if contour creation failed for some slices."
            )

    cc_index = output_metrics_middle_slice.get("cc_index")
    if cc_index is not None and cc_index > 2:
        logger.warning(
            f"QC flag: CC index is high ({cc_index:.2f} > 2), segmentation or contour creation may be incorrect"
        )

    midline_length = output_metrics_middle_slice.get("midline_length")
    if midline_length is not None and midline_length < 30:
        logger.warning(
            f"QC flag: CC midline length is short ({midline_length:.2f}mm < 30mm), endpoints may be "
            "incorrectly detected or contour creation may have failed"
        )

    if sd.has_attribute("cc_mid_measures") and middle_slice_result is not None:
        sd.filename_by_attribute("cc_mid_measures").parent.mkdir(exist_ok=True, parents=True)
        futures.append(
            thread_executor().submit(
                save_cc_measures_json,
                sd.filename_by_attribute("cc_mid_measures"),
                output_metrics_middle_slice | additional_metrics,
            )
        )

    if sd.has_attribute("cc_measures"):
        sd.filename_by_attribute("cc_measures").parent.mkdir(exist_ok=True, parents=True)
        futures.append(
            thread_executor().submit(
                save_cc_measures_json,
                sd.filename_by_attribute("cc_measures"),
                per_slice_output_dict | additional_metrics,
            )
        )

    # save lta to fsaverage space

    if sd.has_attribute("upright_lta"):
        sd.filename_by_attribute("upright_lta").parent.mkdir(exist_ok=True, parents=True)
        logger.info(f"Saving LTA to fsaverage space: {sd.filename_by_attribute('upright_lta')}")
        futures.append(
            thread_executor().submit(
                LTA.from_matrix(
                    orig2fsavg_ras2ras,
                    str(sd.filename_by_attribute("aseg_name")),
                    aseg_img.header,
                    "fsaverage",
                    fsavg_header,
                ).write,
                sd.filename_by_attribute("upright_lta"),
            )
        )

    if sd.has_attribute("cc_orient_volume_lta"):
        sd.filename_by_attribute("cc_orient_volume_lta").parent.mkdir(exist_ok=True, parents=True)
        # save lta to standardized space (fsaverage + nodding + ac to center)
        orig2standardized_ras2ras = (
                fsavg_vox2ras @ np.linalg.inv(standardized2orig_vox2vox) @ np.linalg.inv(orig.affine)
        )
        logger.info(f"Saving LTA to standardized space: {sd.filename_by_attribute('cc_orient_volume_lta')}")
        futures.append(
            thread_executor().submit(
                LTA.from_matrix(
                    orig2standardized_ras2ras,
                    str(sd.conf_name),
                    orig_header,
                    "standardized",
                    fsavg_header,
                ).write,
                sd.filename_by_attribute("cc_orient_volume_lta"),
            )
        )

    # this waits for all io to finish
    return_value: Literal[0] | str = 0
    success_str = "completed successfully in"
    for fut in futures:
        e = fut.exception()
        if e and isinstance(e, Exception):
            logger.exception(e)
            success_str = "failed after"
            if return_value == 0:
                return_value = f"Error during saving outputs: {e}"
    shutdown_executors()

    duration = (perf_counter_ns() - start) / 1e9
    logger.info(f"CorpusCallosum analysis pipeline {success_str} {duration:.2f} seconds.")
    return return_value


def save_cc_measures_json(cc_mid_measure_file: Path, metrics: dict[str, object]):
    """Save JSON metrics file."""
    # Convert numpy arrays to lists for JSON serialization
    logger.info(f"Saving CC markers to {cc_mid_measure_file}")
    cc_mid_measure_file.parent.mkdir(exist_ok=True, parents=True)
    with open(cc_mid_measure_file, "w") as f:
        json.dump(convert_numpy_to_json_serializable(metrics), f, indent=4)


if __name__ == "__main__":
    import sys

    options = options_parse()

    # INFO by default, as in the other segmentation modules, and to --seg_log if given
    logging.setup_logging(options.log_name or None, "DEBUG" if options.verbose else None)

    sys.exit(
        main(
            conf_name=options.conf_name,
            aseg_name=options.aseg_name,
            subject_dir=options.subject_dir,
            slice_selection=options.slice_selection,
            num_thickness_points=options.num_thickness_points,
            subdivisions=list(options.subdivisions),
            subdivision_method=str(options.subdivision_method),
            contour_smoothing=options.contour_smoothing,
            save_template_dir=options.save_template_dir,
            device=options.device,
            upright_volume=options.upright_volume,
            segmentation=options.segmentation,
            segmentation_manedit=options.segmentation_manedit,
            cc_measures=options.cc_measures,
            cc_mid_measures=options.cc_mid_measures,
            upright_lta=options.upright_lta,
            orient_volume_lta=options.orient_volume_lta,
            midplane_method=options.midplane_method,
            cc_surf=options.cc_surf,
            cc_thickness_overlay=options.thickness_overlay,
            cc_html=options.cc_html,
            cc_surf_vtk=options.cc_surf_vtk,
            segmentation_in_orig=options.segmentation_in_orig,
            qc_image=options.qc_image,
            thickness_image=options.thickness_image,
            softlabels_cc=options.softlabels_cc,
            softlabels_fn=options.softlabels_fn,
            softlabels_background=options.softlabels_background,
            ac_coords=options.ac_coords,
            pc_coords=options.pc_coords,
        )
    )
