# Copyright 2019 DeepMI Lab, German Center for Neurodegenerative Diseases (DZNE), Bonn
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

"""Build multi-resolution FastSurferCNN training HDF5 files from subject volumes."""

import glob
import multiprocessing as mp
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from os.path import join
from pathlib import Path
from typing import Any

import h5py
import nibabel as nib
import numpy as np
from numpy import typing as npt

from FastSurferCNN.data_loader.conform import is_conform
from FastSurferCNN.data_loader.data_utils import (
    create_weight_mask,
    filter_blank_slices_thick,
    get_labels_from_lut,
    get_thick_slices,
    map_aparc_aseg2label,
    read_classes_from_lut,
    transform_axial,
    transform_sagittal,
    unify_lateralized_labels,
)
from FastSurferCNN.utils import logging
from FastSurferCNN.utils.parser_defaults import FASTSURFER_ROOT

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class SubjectSliceBatch:
    """Processed slices for one subject, ready to append to an HDF5 size group."""

    size: int
    orig: npt.NDArray[np.uint8]
    aseg: npt.NDArray[np.uint8]
    weight: npt.NDArray[np.floating]
    zoom: tuple[float, float]
    subject: bytes
    num_slices: int


def _check_same_grid(
    img1: nib.analyze.SpatialImage,
    img2: nib.analyze.SpatialImage,
    name1: str,
    name2: str,
) -> None:
    """
    Require two images to share the same voxel grid.

    Parameters
    ----------
    img1, img2 : nib.analyze.SpatialImage
        Images to compare.
    name1, name2 : str
        Names used in the error message.

    Raises
    ------
    ValueError
        If shape or affine differ.
    """
    if img1.shape != img2.shape or not np.allclose(img1.affine, img2.affine):
        raise ValueError(
            f"{name1} and {name2} must share the same shape and affine, "
            f"got shapes {tuple(img1.shape)} vs {tuple(img2.shape)}."
        )


def _require_conformed_intensity(img: nib.analyze.SpatialImage, path: str) -> None:
    """
    Require an intensity image suitable for FastSurferCNN HDF5 export.

    Checks uint8 storage without silent cast/wrap. Voxel size and image size are not
    forced to 1 mm or 256^3 so multi-resolution datasets stay supported.

    Parameters
    ----------
    img : nib.analyze.SpatialImage
        Intensity volume.
    path : str
        Path used in error messages.

    Raises
    ------
    ValueError
        If the image fails the intensity conformance checks.
    """
    if not is_conform(
        img,
        vox_size=None,
        img_size=None,
        dtype=np.uint8,
        orientation=None,
        verbose=True,
    ):
        raise ValueError(
            f"Intensity image '{path}' is not uint8 (unscaled). "
            "Conforming the volume before HDF5 generation is required; "
            "values are not cast or scaled here."
        )


def _require_integer_seg(img: nib.analyze.SpatialImage, path: str) -> None:
    """
    Require a segmentation volume with an integer dtype.

    Parameters
    ----------
    img : nib.analyze.SpatialImage
        Segmentation volume.
    path : str
        Path used in error messages.

    Raises
    ------
    ValueError
        If the segmentation is not an unscaled integer image.
    """
    if not is_conform(
        img,
        vox_size=None,
        img_size=None,
        dtype=np.integer,
        orientation=None,
        verbose=True,
    ):
        raise ValueError(
            f"Segmentation '{path}' must be an unscaled integer volume."
        )


def _process_subject_worker(
    state: Mapping[str, Any],
    subject_path: str,
    blank_slice_thresh: int,
) -> SubjectSliceBatch:
    """
    Process one subject in a worker process.

    Parameters
    ----------
    state : Mapping[str, Any]
        Picklable fields needed to build an H5pyDataset-like processor.
    subject_path : str
        Subject directory.
    blank_slice_thresh : int
        Blank-slice filter threshold.

    Returns
    -------
    SubjectSliceBatch
        Slice arrays for HDF5 append.
    """
    processor = H5pyDataset.from_worker_state(state)
    return processor.prepare_subject(subject_path, blank_slice_thresh)


class H5pyDataset:
    """
    Class representing H5py Dataset.

    Attributes
    ----------
    dataset_name : str
        Path and name of hdf5-data_loader
    data_path : str
        Directory with images to load
    slice_thickness : int
        Number of pre- and succeeding slices
    orig_name : str
        Default name of original images
    aparc_name : str
        Default name for ground truth segmentations.
    aparc_nocc : str
        Segmentation without corpus callosum (used to mask this segmentation in ground truth).
        If the used segmentation was already processed, do not set this argument
    available_sizes : int
        Sizes of images in the dataset.
    max_weight : int
        Overall max weight for any voxel in weight mask.
    edge_weight : int
        Weight for edges in weight mask.
    hires_weight : int
        Weight for hires elements (sulci, WM strands, cortex border) in weight mask.
    gradient : bool
        Turn on to only use median weight frequency (no gradient)
    gm_mask : bool
        Turn on to add cortex mask for hires-processing.
    lut : pd.Dataframe
        DataFrame with ids present, name of ids, color for plotting
    labels : np.ndarray
        full label list
    labels_sag : np.ndarray
        sagittal label list
    lateralization : Dict
        dictionary mapping between left and right hemispheres
    subject_dirs : List[str]
        list ob subject directory names
    search_pattern : str
        Pattern to match files in directory
    data_set_size : int
        Number of subjects
    processing : str
        Use aseg, aparc or no specific mapping processing (Default: "aparc")

    Methods
    -------
    __init__
        Constructor
    _load_volumes
        Load image and segmentation volume
    transform
        Transform image along axis
    _pad_image
        Pad image with zeroes
    create_hdf5_dataset
        Create a hdf5 file
    """

    def __init__(self, params: dict, processing: str = "aparc"):
        """
        Construct H5pyDataset object.

        Parameters
        ----------
        params : Dict
            A dictionary containing the following keys:
            - dataset_name (str): Path and name of hdf5-data_loader
            - data_path (str): Directory with images to load
            - thickness (int): Number of pre- and succeeding slices
            - image_name (str): Default name of original images
            - gt_name (str): Default name for ground truth segmentations.
            - gt_nocc (str): Segmentation without corpus callosum (used to mask this segmentation in ground truth).
                            If the used segmentation was already processed, do not set this argument.
            - sizes (int): Sizes of images in the dataset.
            - max_weight (int): Overall max weight for any voxel in the weight mask.
            - edge_weight (int): Weight for edges in the weight mask.
            - hires_weight (int): Weight for hires elements (sulci, WM strands, cortex border) in the weight mask.
            - gradient (bool): Turn on to only use median weight frequency (no gradient)
            - gm_mask (bool): Turn on to add cortex mask for hires-processing.
            - lut (str): FreeSurfer-style Color Lookup Table with labels to use in the final prediction.
                        Has to have columns: ID	LabelName	R	G	B	A
            - sag_mask (tuple[str, str]): Suffixes of labels names to mask for final sagittal labels.
            - combi (str): Suffixes of labels names to combine.
            - pattern (str): Pattern to match files in the directory.
        processing : str, optional
            Use aseg (Default value = "aparc").

        Returns
        -------
        None
            This is a constructor function, it returns nothing.
        """
        self.dataset_name = params["dataset_name"]
        self.data_path = params["data_path"]
        self.slice_thickness = params["thickness"]
        self.orig_name = params["image_name"]
        self.aparc_name = params["gt_name"]
        self.aparc_nocc = params["gt_nocc"]
        self.processing = processing
        self.plane = params["plane"]

        self.available_sizes = params["sizes"]
        self.max_weight = params["max_weight"]
        self.edge_weight = params["edge_weight"]
        self.hires_weight = params["hires_weight"]
        self.gradient = params["gradient"]
        self.gm_mask = params["gm_mask"]

        self.lut = read_classes_from_lut(params["lut"])
        self.labels, self.labels_sag = get_labels_from_lut(self.lut, params["sag_mask"])
        self.lateralization = unify_lateralized_labels(self.lut, params["combi"])

        if params["csv_file"] is not None:
            with open(params["csv_file"]) as s_dirs:
                self.subject_dirs = [line.strip() for line in s_dirs.readlines()]

        else:
            self.search_pattern = join(self.data_path, params["pattern"])
            self.subject_dirs = glob.glob(self.search_pattern)

        self.data_set_size = len(self.subject_dirs)

    def worker_state(self) -> dict[str, Any]:
        """
        Return picklable state for process-pool workers.

        Returns
        -------
        dict[str, Any]
            Fields required by :meth:`from_worker_state`.
        """
        return {
            "dataset_name": self.dataset_name,
            "data_path": self.data_path,
            "thickness": self.slice_thickness,
            "image_name": self.orig_name,
            "gt_name": self.aparc_name,
            "gt_nocc": self.aparc_nocc,
            "processing": self.processing,
            "plane": self.plane,
            "sizes": self.available_sizes,
            "max_weight": self.max_weight,
            "edge_weight": self.edge_weight,
            "hires_weight": self.hires_weight,
            "gradient": self.gradient,
            "gm_mask": self.gm_mask,
            "lut": self.lut,
            "labels": self.labels,
            "labels_sag": self.labels_sag,
            "lateralization": self.lateralization,
            "subject_dirs": [],
            "csv_file": None,
            "pattern": "*",
        }

    @classmethod
    def from_worker_state(cls, state: Mapping[str, Any]) -> "H5pyDataset":
        """
        Reconstruct a dataset helper inside a worker process.

        Parameters
        ----------
        state : Mapping[str, Any]
            State from :meth:`worker_state`.

        Returns
        -------
        H5pyDataset
            Dataset helper with precomputed LUT fields.
        """
        # Avoid re-reading the LUT file in every worker: inject precomputed tables.
        obj = object.__new__(cls)
        obj.dataset_name = state["dataset_name"]
        obj.data_path = state["data_path"]
        obj.slice_thickness = state["thickness"]
        obj.orig_name = state["image_name"]
        obj.aparc_name = state["gt_name"]
        obj.aparc_nocc = state["gt_nocc"]
        obj.processing = state["processing"]
        obj.plane = state["plane"]
        obj.available_sizes = state["sizes"]
        obj.max_weight = state["max_weight"]
        obj.edge_weight = state["edge_weight"]
        obj.hires_weight = state["hires_weight"]
        obj.gradient = state["gradient"]
        obj.gm_mask = state["gm_mask"]
        obj.lut = state["lut"]
        obj.labels = state["labels"]
        obj.labels_sag = state["labels_sag"]
        obj.lateralization = state["lateralization"]
        obj.subject_dirs = []
        obj.data_set_size = 0
        return obj

    def _load_volumes(
        self, subject_path: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, tuple]:
        """
        Load the given image and segmentation and gets the zoom values.

        Validates intensity dtype (uint8), integer labels, and a shared image/label grid.
        Does not silently cast, scale, or conform volumes. Non-cubic volumes are padded
        to a cube with nearest-neighbor semantics for labels (zero fill, no interpolation).

        Parameters
        ----------
        subject_path : str
            Path to subject file.

        Returns
        -------
        ndarray
            Original image.
        ndarray
            Segmentation ground truth.
        ndarray or None
            Segmentation ground truth without corpus callosum.
        tuple
            Zoom values.

        Raises
        ------
        ValueError
            If validation fails.
        """
        orig_path = join(subject_path, self.orig_name)
        aseg_path = join(subject_path, self.aparc_name)
        LOGGER.info(
            f"Processing intensity image {self.orig_name} and ground truth segmentation {self.aparc_name}"
        )
        orig_img = nib.load(orig_path)
        aseg_img = nib.load(aseg_path)

        _require_conformed_intensity(orig_img, orig_path)
        _require_integer_seg(aseg_img, aseg_path)
        _check_same_grid(orig_img, aseg_img, "intensity image", "ground truth segmentation")

        zoom = tuple(float(v) for v in orig_img.header.get_zooms()[:3])
        orig = np.asanyarray(orig_img.dataobj, dtype=np.uint8)
        aseg = np.asanyarray(aseg_img.dataobj, dtype=np.int16)

        aseg_nocc = None
        if self.aparc_nocc is not None:
            nocc_path = join(subject_path, self.aparc_nocc)
            aseg_nocc_img = nib.load(nocc_path)
            _require_integer_seg(aseg_nocc_img, nocc_path)
            _check_same_grid(
                orig_img, aseg_nocc_img, "intensity image", "aseg without corpus callosum"
            )
            aseg_nocc = np.asanyarray(aseg_nocc_img.dataobj, dtype=np.int16)

        if orig.ndim != 3:
            raise ValueError(f"Expected a 3D intensity volume, got shape {orig.shape}.")
        if not (orig.shape[0] == orig.shape[1] == orig.shape[2]):
            max_out = int(max(orig.shape))
            LOGGER.warning(
                f"Non-cubic volume {orig.shape} for subject '{subject_path}': "
                f"padding to {max_out}^3 so slices share one size-group shape."
            )
            orig = self._pad_image(orig, max_out)
            aseg = self._pad_image(aseg, max_out)
            if aseg_nocc is not None:
                aseg_nocc = self._pad_image(aseg_nocc, max_out)

        return orig, aseg, aseg_nocc, zoom

    def transform(
        self, imgs: Sequence[npt.NDArray], zoom: Sequence[float]
    ) -> tuple[list[npt.NDArray], npt.NDArray]:
        """
        Transform the image and zoom along the given axis.

        Parameters
        ----------
        imgs : Sequence[npt.NDArray]
            Input images (intensity, labels, weights).
        zoom : Sequence[float]
            Zoom factors.

        Returns
        -------
        list[npt.NDArray]
            Transformed images.
        npt.NDArray
            Transformed zoom factors.
        """
        imgs = list(imgs)
        zooms: npt.NDArray
        for i in range(len(imgs)):
            if self.plane == "sagittal":
                imgs[i] = transform_sagittal(imgs[i])
                zooms = np.asarray(zoom[::-1][:2])
            elif self.plane == "axial":
                imgs[i] = transform_axial(imgs[i])
                zooms = np.asarray(zoom[1:])
            else:
                zooms = np.asarray(zoom[:2])
        return imgs, zooms

    def _pad_image(self, img: npt.NDArray, max_out: int) -> np.ndarray:
        """
        Pad the margins of the input image with zeros.

        Parameters
        ----------
        img : npt.NDArray
            Image array.
        max_out : int
            Size of output image.

        Returns
        -------
        np.ndarray
            0-padded image to the given size.
        """
        # Get correct size = max along shape
        h, w, d = img.shape
        LOGGER.info(f"Padding image from {img.shape} to {max_out}x{max_out}x{max_out}")
        padded_img = np.zeros((max_out, max_out, max_out), dtype=img.dtype)
        padded_img[0:h, 0:w, 0:d] = img
        return padded_img

    def prepare_subject(self, subject_path: str, blt: int) -> SubjectSliceBatch:
        """
        Load, validate, and convert one subject into HDF5 slice arrays.

        Parameters
        ----------
        subject_path : str
            Subject directory.
        blt : int
            Blank slice threshold.

        Returns
        -------
        SubjectSliceBatch
            Arrays for one size group append.
        """
        orig, aseg, aseg_nocc, zoom = self._load_volumes(subject_path)
        size = int(orig.shape[0])

        mapped_aseg, mapped_aseg_sag = map_aparc_aseg2label(
            aseg,
            self.labels,
            self.labels_sag,
            self.lateralization,
            aseg_nocc,
            processing=self.processing,
        )

        if self.plane == "sagittal":
            mapped_aseg = mapped_aseg_sag
            weights = create_weight_mask(
                mapped_aseg,
                max_weight=self.max_weight,
                ctx_thresh=19,
                max_edge_weight=self.edge_weight,
                max_hires_weight=self.hires_weight,
                cortex_mask=self.gm_mask,
                gradient=self.gradient,
            )
        else:
            weights = create_weight_mask(
                mapped_aseg,
                max_weight=self.max_weight,
                ctx_thresh=33,
                max_edge_weight=self.edge_weight,
                max_hires_weight=self.hires_weight,
                cortex_mask=self.gm_mask,
                gradient=self.gradient,
            )

        LOGGER.info(
            f"Created weights with max_w {self.max_weight}, gradient {self.gradient}, "
            f"edge_w {self.edge_weight}, hires_w {self.hires_weight}, gm_mask {self.gm_mask}"
        )

        [orig, mapped_aseg, weights], zoom = self.transform(
            [orig, mapped_aseg, weights], zoom
        )

        orig_thick = get_thick_slices(orig, self.slice_thickness)
        orig, mapped_aseg, weights = filter_blank_slices_thick(
            orig_thick, mapped_aseg, weights, threshold=blt
        )

        num_batch = orig.shape[2]
        if num_batch == 0:
            raise ValueError(
                f"Subject '{subject_path}' has no slices left after blank-slice filtering "
                f"(threshold={blt})."
            )

        orig = np.transpose(orig, (2, 0, 1, 3))
        mapped_aseg = np.transpose(mapped_aseg, (2, 0, 1))
        weights = np.transpose(weights, (2, 0, 1))
        zoom_xy = (float(zoom[0]), float(zoom[1]))

        sub_name = subject_path.rstrip("/").split("/")[-1]
        return SubjectSliceBatch(
            size=size,
            orig=np.asarray(orig, dtype=np.uint8),
            aseg=np.asarray(mapped_aseg, dtype=np.uint8),
            weight=np.asarray(weights, dtype=float),
            zoom=zoom_xy,
            subject=sub_name.encode("ascii", "ignore"),
            num_slices=int(num_batch),
        )

    @staticmethod
    def _append_batch(hf: h5py.File, batch: SubjectSliceBatch) -> None:
        """
        Append one subject's slices to resizable HDF5 datasets.

        Parameters
        ----------
        hf : h5py.File
            Open HDF5 file.
        batch : SubjectSliceBatch
            Subject payload.
        """
        key = f"{batch.size}"
        n = batch.num_slices
        zoom_rows = np.asarray((batch.zoom,) * n, dtype=float)

        if key not in hf:
            group = hf.create_group(key)
            group.create_dataset(
                "orig_dataset",
                data=batch.orig,
                maxshape=(None, *batch.orig.shape[1:]),
                chunks=True,
                dtype=np.uint8,
            )
            group.create_dataset(
                "aseg_dataset",
                data=batch.aseg,
                maxshape=(None, *batch.aseg.shape[1:]),
                chunks=True,
                dtype=np.uint8,
            )
            group.create_dataset(
                "weight_dataset",
                data=batch.weight,
                maxshape=(None, *batch.weight.shape[1:]),
                chunks=True,
                dtype=float,
            )
            group.create_dataset(
                "zoom_dataset",
                data=zoom_rows,
                maxshape=(None, 2),
                chunks=True,
                dtype=float,
            )
            dt = h5py.special_dtype(vlen=str)
            group.create_dataset(
                "subject",
                data=[batch.subject],
                maxshape=(None,),
                chunks=True,
                dtype=dt,
            )
            return

        group = hf[key]
        for name, data in (
            ("orig_dataset", batch.orig),
            ("aseg_dataset", batch.aseg),
            ("weight_dataset", batch.weight),
            ("zoom_dataset", zoom_rows),
        ):
            dset = group[name]
            old = dset.shape[0]
            dset.resize(old + data.shape[0], axis=0)
            dset[old:] = data

        subj = group["subject"]
        old = subj.shape[0]
        subj.resize(old + 1, axis=0)
        subj[old] = batch.subject

    def create_hdf5_dataset(self, blt: int, threads: int = 1):
        """
        Create a hdf5 dataset.

        Parameters
        ----------
        blt : int
            Blank slice threshold.
        threads : int, default=1
            Number of worker processes for subject processing. ``1`` runs serially.
        """
        start_d = time.time()
        failed: list[tuple[int, str, str]] = []
        written_subjects = 0
        threads = max(1, int(threads))

        with h5py.File(self.dataset_name, "w") as hf:
            if threads == 1:
                for idx, current_subject in enumerate(self.subject_dirs):
                    LOGGER.info(
                        f"Volume Nr: {idx + 1} Processing MRI Data from {current_subject}/{self.orig_name}"
                    )
                    try:
                        batch = self.prepare_subject(current_subject, blt)
                        self._append_batch(hf, batch)
                        written_subjects += 1
                    except Exception as e:
                        failed.append((idx, current_subject, f"{type(e).__name__}: {e}"))
                        LOGGER.error(
                            f"Volume Nr: {idx + 1} subject '{current_subject}' failed and was skipped. "
                            f"Error: {type(e).__name__}: {e}",
                            exc_info=True,
                        )
            else:
                state = self.worker_state()
                futures = {}
                # spawn avoids fork-after-threads issues when called from a threaded host.
                with ProcessPoolExecutor(
                    max_workers=threads, mp_context=mp.get_context("spawn")
                ) as pool:
                    for idx, current_subject in enumerate(self.subject_dirs):
                        LOGGER.info(
                            f"Volume Nr: {idx + 1} Scheduling MRI Data from {current_subject}/{self.orig_name}"
                        )
                        fut = pool.submit(
                            _process_subject_worker, state, current_subject, blt
                        )
                        futures[fut] = (idx, current_subject)

                    pending: dict[int, SubjectSliceBatch | BaseException] = {}
                    next_idx = 0
                    for fut in as_completed(futures):
                        idx, current_subject = futures[fut]
                        try:
                            pending[idx] = fut.result()
                        except Exception as e:
                            pending[idx] = e

                        while next_idx in pending:
                            result = pending.pop(next_idx)
                            subject_path = self.subject_dirs[next_idx]
                            if isinstance(result, BaseException):
                                failed.append(
                                    (
                                        next_idx,
                                        subject_path,
                                        f"{type(result).__name__}: {result}",
                                    )
                                )
                                LOGGER.error(
                                    f"Volume Nr: {next_idx + 1} subject '{subject_path}' failed and was skipped. "
                                    f"Error: {type(result).__name__}: {result}",
                                    exc_info=result,
                                )
                            else:
                                self._append_batch(hf, result)
                                written_subjects += 1
                            next_idx += 1

        if failed:
            summary = "; ".join(
                f"#{idx + 1} '{path}': {err}" for idx, path, err in failed
            )
            LOGGER.error(
                f"Skipped {len(failed)} of {self.data_set_size} subjects while writing "
                f"{self.dataset_name}: {summary}"
            )
            LOGGER.warning(
                f"HDF5 write finished with {written_subjects} successful subject(s) and "
                f"{len(failed)} failure(s)."
            )
        else:
            LOGGER.info(
                f"Processed all {written_subjects} subject(s) without failures."
            )

        end_d = time.time() - start_d
        LOGGER.info(
            f"Successfully written {self.dataset_name} in {end_d:.3f} seconds."
        )


def make_parser():
    import argparse

    # Training settings
    parser = argparse.ArgumentParser(description="HDF5-Creation")

    parser.add_argument(
        "--hdf5_name",
        type=str,
        default="../data/hdf5_set/Multires_coronal.hdf5",
        help="path and name of hdf5-data_loader (default: ../data/hdf5_set/Multires_coronal.hdf5)",
    )
    parser.add_argument(
        "--plane",
        type=str,
        default="axial",
        choices=["axial", "coronal", "sagittal"],
        help="Which plane to put into file (axial (default), coronal or sagittal)",
    )
    parser.add_argument(
        "--data_dir", type=str, default="/data", help="Directory with images to load"
    )
    parser.add_argument(
        "--thickness",
        type=int,
        default=3,
        help="Number of pre- and succeeding slices (default: 3)",
    )
    parser.add_argument(
        "--csv_file",
        type=str,
        default=None,
        help="Csv-file listing subjects to include in file",
    )
    parser.add_argument(
        "--pattern", type=str, help="Pattern to match files in directory."
    )
    parser.add_argument(
        "--image_name",
        type=str,
        default="mri/orig.mgz",
        help="Default name of original images. FreeSurfer orig.mgz is default (mri/orig.mgz)",
    )
    parser.add_argument(
        "--gt_name",
        type=str,
        default="mri/aparc.DKTatlas+aseg.mgz",
        help="Default name for ground truth segmentations. Default: mri/aparc.DKTatlas+aseg.mgz."
        " If Corpus Callosum segmentation is already removed, do not set gt_nocc."
        " (e.g. for our internal training set mri/aparc.DKTatlas+aseg.filled.mgz exists already"
        " and should be used here instead of mri/aparc.DKTatlas+aseg.mgz). ",
    )
    parser.add_argument(
        "--gt_nocc",
        type=str,
        default=None,
        help="Segmentation without corpus callosum (used to mask this segmentation in ground truth)."
        " If the used segmentation was already processed, do not set this argument."
        " For a normal FreeSurfer input, use mri/aseg.auto_noCCseg.mgz.",
    )
    parser.add_argument(
        "--lut",
        type=Path,
        default=FASTSURFER_ROOT / "FastSurferCNN/config/FastSurfer_ColorLUT.tsv",
        help="FreeSurfer-style Color Lookup Table with labels to use in final prediction. "
        "Has to have columns: ID	LabelName	R	G	B	A"
        "Default: <fastsurfer_home>/FastSurferCNN/config/FastSurfer_ColorLUT.tsv.",
    )
    parser.add_argument(
        "--combi",
        action="append",
        default=["Left-", "Right-"],
        help="Suffixes of labels names to combine. Default: Left- and Right-.",
    )
    parser.add_argument(
        "--sag_mask",
        default=("Left-", "ctx-rh"),
        help="Suffixes of labels names to mask for final sagittal labels. Default: Left- and ctx-rh.",
    )
    parser.add_argument(
        "--max_w",
        type=int,
        default=5,
        help="Overall max weight for any voxel in weight mask. Default=5",
    )
    parser.add_argument(
        "--edge_w",
        type=int,
        default=5,
        help="Weight for edges in weight mask. Default=5",
    )
    parser.add_argument(
        "--hires_w",
        type=int,
        default=None,
        help="Weight for hires elements (sulci, WM strands, cortex border) in weight mask. Default=None",
    )
    parser.add_argument(
        "--no_grad",
        action="store_true",
        default=False,
        help="Turn on to only use median weight frequency (no gradient)",
    )
    parser.add_argument(
        "--gm",
        action="store_true",
        default=False,
        help="Turn on to add cortex mask for hires-processing.",
    )
    parser.add_argument(
        "--processing",
        type=str,
        default="aparc",
        choices=["aparc", "aseg", "none"],
        help="Use aseg, aparc or no specific mapping processing",
    )
    parser.add_argument(
        "--blank_slice_thresh",
        type=int,
        default=50,
        help="Threshold value for function filter_blank_slices. Slices with number of"
        "labeled voxels below this threshold are discarded. Default: 50.",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=256,
        help="Sizes of images in the dataset. Default: 256",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="Number of processes for subject processing (default: 1, serial). "
        "Raise to parallelize independent subjects; memory use grows with the worker count.",
    )
    return parser


def main(args):
    dataset_params = {
        "dataset_name": args.hdf5_name,
        "data_path": args.data_dir,
        "thickness": args.thickness,
        "csv_file": args.csv_file,
        "pattern": args.pattern,
        "image_name": args.image_name,
        "gt_name": args.gt_name,
        "gt_nocc": args.gt_nocc,
        "sizes": args.sizes,
        "max_weight": args.max_w,
        "edge_weight": args.edge_w,
        "plane": args.plane,
        "lut": str(args.lut),
        "combi": args.combi,
        "sag_mask": args.sag_mask,
        "hires_weight": args.hires_w,
        "gm_mask": args.gm,
        "gradient": not args.no_grad,
    }

    dataset_generator = H5pyDataset(params=dataset_params, processing=args.processing)
    dataset_generator.create_hdf5_dataset(args.blank_slice_thresh, threads=args.threads)


if __name__ == "__main__":
    parser = make_parser()
    args = parser.parse_args()
    main(args)
