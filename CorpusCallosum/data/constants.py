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

from FastSurferCNN.utils.parser_defaults import FASTSURFER_ROOT

### Constants
FSAVERAGE_TARGET_PATH = FASTSURFER_ROOT / "CorpusCallosum" / "data" / "fsaverage_target.json"
FSAVERAGE_CC_CONTOUR_PATH = FASTSURFER_ROOT / "CorpusCallosum" / "data" / "fsaverage_cc_contour.json"
FSAVERAGE_REGISTRATION_LABELS = (
    2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 26, 28, 30, 31,
    41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60, 62, 63, 77, 85,
    251, 252, 253, 254, 255,
)
# LR position of the fsaverage midplane relative to voxel 0, in mm (slice index 128 of the 1 mm fsaverage grid, the
# index on grids resampled to other resolutions is FSAVERAGE_MIDPLANE_MM / voxel size)
FSAVERAGE_MIDPLANE_MM = 128.0
# Width of the corpus callosum slab used for segmentation, measures, and surfaces.
CC_ANALYSIS_WIDTH_MM = 5.0
LOCALIZATION_RESOLUTION_MM = 1.0  # in-plane (I, A) resolution the AC/PC localization model was trained at
CC_TEMPLATE_METADATA_FILENAME = "template_metadata.json"
CC_LABEL = 192  # Label value for corpus callosum in segmentation
FORNIX_LABEL = 250  # Label value for fornix in segmentation
THIRD_VENTRICLE_LABEL = 14  # FreeSurfer label value for the third ventricle
SUBSEGMENT_LABELS = [251, 252, 253, 254, 255]  # labels for subsegments in segmentation

DEFAULT_INPUT_PATHS = {
    "conf_name": "mri/orig.mgz",
    "aseg_name": "mri/aparc.DKTatlas+aseg.deep.mgz",
}

DEFAULT_OUTPUT_PATHS = {
    ## images
    "upright_volume": None,  # orig.mgz mapped to upright space
    ## segmentations
    "segmentation": "mri/callosum.CC.upright.mgz",  # corpus callosum segmentation in upright space
    "segmentation_in_orig": "mri/callosum.CC.orig.mgz",  # cc segmentation in input segmentations space
    "softlabels_cc": "mri/callosum.CC.soft.mgz",  # cc softlabels  in upright space
    "softlabels_fn": "mri/fornix.CC.soft.mgz",  # fornix softlabels in upright space
    "softlabels_background": "mri/background.CC.soft.mgz",  # background softlabels in upright space
    ## stats
    "cc_markers": "stats/callosum.CC.midslice.json",  # cc metrics for middle slice
    "cc_measures": "stats/callosum.CC.all_slices.json",  # cc metrics for all slices
    ## transforms
    "upright_lta": "mri/transforms/cc_up.lta",  # lta transform from orig to upright space
    "orient_volume_lta": "mri/transforms/orient_volume.lta",  # lta transform from orig to upright+acpc corrected space
    ## qc
    "qc_image": None,  # "callosum.png",  # debug image of cc contours
    "thickness_image": None,  # "callosum.thickness.png",  # whippersnappy 3D image of cc thickness
    "cc_html": None,  # "corpus_callosum.html",  # plotly cc visualization
    ## surface
    "cc_surf": "surf/callosum.surf",  # cc surface file
    "cc_thickness_overlay": "surf/callosum.thickness.w",  # cc surface overlay file
    "cc_surf_vtk": "surf/callosum.vtk",  # vtk file of cc mesh
}
