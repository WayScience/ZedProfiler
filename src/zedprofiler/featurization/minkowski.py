"""Minkowski functionals and tensors for 3D objects.

Minkowski functionals (volume, surface area, integrated mean curvature, Euler
characteristic) and the rank-2 Minkowski tensors capture size, curvature,
anisotropy, and orientation of each segmented 3D object. Values come from
`pykarambola <https://github.com/Ishihara-SynthMorph/pykarambola>`_ (a Python
port of karambola) run on a marching-cubes surface of each object.

Conventions (inherited from pykarambola/karambola):

- Axis order is (Z, Y, X) and lengths are in physical units, via the image set's
  ``anisotropy_spacing``.
- ``W100`` is surface area / 3, ``W200`` is integrated mean curvature / 3, and
  ``W300`` is 2 * pi * Euler characteristic / 3. ``W000`` is volume.
- Position-dependent tensors are taken about each object's own mesh centroid, so
  features do not depend on where the object sits in the image.
- Eigenvalues of each rank-2 tensor are sorted by ascending magnitude
  (``Eigval1`` <= ``Eigval2`` <= ``Eigval3``). ``Beta`` is the anisotropy index
  ``|Eigval1| / |Eigval3|`` (1 = isotropic, near 0 = strongly directional).
- ``PrincipalAxis{Z,Y,X}`` is the unit eigenvector of the largest-magnitude
  eigenvalue. Its sign is arbitrary, so it is fixed so the largest-magnitude
  component is positive. For (near-)isotropic objects the axis is not
  meaningful because eigenvalues are tied.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from types import ModuleType
from typing import Protocol

import numpy as np
import pandas
from scipy import ndimage

from zedprofiler.contracts import validate_column_name_schema
from zedprofiler.exceptions import ZedProfilerError
from zedprofiler.IO.feature_writing_utils import format_morphology_feature_name

# Minkowski functionals (scalars) reported per object.
_SCALAR_NAMES = ("W000", "W100", "W200", "W300")
# Rank-2 tensors reported per object (eigen-summary only).
_TENSOR_NAMES = ("W020", "W120", "W220", "W320", "W102", "W202")
_EIGENVALUE_SUFFIXES = ("Eigval1", "Eigval2", "Eigval3")
_AXIS_SUFFIXES = ("PrincipalAxisZ", "PrincipalAxisY", "PrincipalAxisX")
_SCALAR_STATS_SUFFIXES = ("Beta", "Trace")
# Quantities requested from pykarambola (it uses lowercase names).
_PYKARAMBOLA_QUANTITIES = [name.lower() for name in (*_SCALAR_NAMES, *_TENSOR_NAMES)]


class _SupportsImageSetLoader(Protocol):
    """Minimal image-set loader interface required by this module."""

    # voxel size in z,y,x space
    anisotropy_spacing: tuple[float, float, float]


class _SupportsImageSetName(Protocol):
    """Minimal image-set-loader interface for metadata access."""

    image_set_name: str | None
    image_id: str | None


class SupportsObjectLoader(Protocol):
    """Minimal object loader interface required by this module."""

    # label image: each object is a unique non-zero integer (0 is background)
    label_image: np.ndarray
    object_ids: Sequence[int]
    compartment: str
    channel: str
    image_set_loader: _SupportsImageSetName


def _measurement_names() -> list[str]:
    """Return deterministic, ordered measurement names (no compartment prefix)."""
    names: list[str] = list(_SCALAR_NAMES)
    for tensor in _TENSOR_NAMES:
        names.extend(f"{tensor}-{suffix}" for suffix in _EIGENVALUE_SUFFIXES)
        names.extend(f"{tensor}-{suffix}" for suffix in _SCALAR_STATS_SUFFIXES)
        names.extend(f"{tensor}-{suffix}" for suffix in _AXIS_SUFFIXES)
    return names


def _empty_feature_result() -> dict[str, list[float]]:
    """Return deterministic empty output schema for Minkowski features."""
    result: dict[str, list[float]] = {"Metadata_Object_ObjectID": []}
    result.update({name: [] for name in _measurement_names()})
    return result


def _nan_features() -> dict[str, float]:
    """Return all-NaN measurements, used when a surface cannot be built."""
    return {name: float("nan") for name in _measurement_names()}


def _get_pykarambola() -> ModuleType:
    """Return `pykarambola` or raise a user-facing dependency error."""
    try:
        return import_module("pykarambola")
    except ImportError as exc:
        raise ZedProfilerError(
            "minkowski requires pykarambola for Minkowski tensor computation.",
        ) from exc


def _principal_axis(eigenvectors: np.ndarray) -> np.ndarray:
    """Return the sign-normalized eigenvector of the largest-magnitude eigenvalue.

    Eigenvalues are sorted by ascending magnitude, so that is the last column.
    The sign is fixed so the largest-magnitude component is positive, which
    makes the output deterministic (eigenvector signs are otherwise arbitrary).
    """
    axis = np.asarray(eigenvectors, dtype=float)[:, -1]
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis
    return axis


def _tensor_features(
    name: str,
    tensor: np.ndarray,
    eigenvalues: np.ndarray,
    eigenvectors: np.ndarray,
) -> dict[str, float]:
    """Summarize one rank-2 tensor as eigenvalues, anisotropy, trace and axis."""
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    largest = float(np.abs(eigenvalues).max())
    features = {
        f"{name}-{suffix}": float(value)
        for suffix, value in zip(_EIGENVALUE_SUFFIXES, eigenvalues, strict=True)
    }
    features[f"{name}-Beta"] = (
        float(np.abs(eigenvalues).min() / largest) if largest > 0 else np.nan
    )
    features[f"{name}-Trace"] = float(np.trace(np.asarray(tensor, dtype=float)))
    features.update(
        {
            f"{name}-{suffix}": float(value)
            for suffix, value in zip(
                _AXIS_SUFFIXES,
                _principal_axis(eigenvectors),
                strict=True,
            )
        },
    )
    return features


def calculate_minkowski_features(
    object_mask: np.ndarray,
    spacing: tuple[float, float, float],
) -> dict[str, float]:
    """Calculate Minkowski features for one object from its binary mask.

    Parameters
    ----------
    object_mask : np.ndarray
        3D boolean/integer mask (Z, Y, X) of a single object. It is padded
        internally by one voxel so objects touching the array edge still yield
        a closed surface.
    spacing : tuple[float, float, float]
        Voxel size in (Z, Y, X) physical units.

    Returns
    -------
    dict[str, float]
        Measurement name (without compartment/channel prefix) to value, in the
        deterministic order of ``_measurement_names``.

    """
    pykarambola = _get_pykarambola()
    results = pykarambola.minkowski_tensors_from_label_image(
        np.asarray(object_mask, dtype=bool).astype(np.uint8),
        spacing=spacing,
        compute=_PYKARAMBOLA_QUANTITIES,
        compute_eigensystems=True,
    )
    raw = results[1]
    features = {name: float(raw[name.lower()]) for name in _SCALAR_NAMES}
    for name in _TENSOR_NAMES:
        key = name.lower()
        features.update(
            _tensor_features(
                name,
                raw[key],
                raw[f"{key}_eigvals"],
                raw[f"{key}_eigvecs"],
            ),
        )
    return features


def compute_minkowski(
    image_set_loader: _SupportsImageSetLoader | None = None,
    object_loader: SupportsObjectLoader | None = None,
) -> pandas.DataFrame:
    """Compute Minkowski features for one object loader.

    Supports two invocation modes:

    - no arguments: returns an empty deterministic schema so dispatchers can
      call the function without crashing.
    - both loaders provided: executes feature extraction.
    """
    if image_set_loader is None and object_loader is None:
        return pandas.DataFrame(_empty_feature_result())
    if image_set_loader is None or object_loader is None:
        raise ZedProfilerError(
            "minkowski.compute requires both image_set_loader and "
            "object_loader for execution.",
        )

    return measure_3D_minkowski(
        image_set_loader=image_set_loader,
        object_loader=object_loader,
    )


def measure_3D_minkowski(
    image_set_loader: _SupportsImageSetLoader,
    object_loader: SupportsObjectLoader,
) -> pandas.DataFrame:
    """Measure Minkowski features for each non-zero label object.

    Objects whose surface cannot be built (for example a degenerate mask) get
    NaN in every Minkowski column rather than failing the whole table.
    """
    label_image = np.asarray(object_loader.label_image)
    if not np.issubdtype(label_image.dtype, np.integer):
        label_image = label_image.astype(np.int64)
    spacing = image_set_loader.anisotropy_spacing

    # One pass for every object's bounding box; each object is then measured on
    # its own crop rather than the full image.
    bounding_boxes = ndimage.find_objects(label_image)

    features_to_record = _empty_feature_result()
    for label in object_loader.object_ids:
        # label 0 is the background and not an object
        if label == 0 or not 0 < label <= len(bounding_boxes):
            continue
        box = bounding_boxes[int(label) - 1]
        if box is None:
            continue
        object_mask = label_image[box] == label
        try:
            features = calculate_minkowski_features(object_mask, spacing)
        except (RuntimeError, ValueError):
            features = _nan_features()
        features_to_record["Metadata_Object_ObjectID"].append(label)
        for name, value in features.items():
            features_to_record[name].append(value)

    final_df = pandas.DataFrame(features_to_record)

    # prepend compartment and channel to column names
    final_df = final_df.rename(
        columns={
            col: format_morphology_feature_name(
                compartment=object_loader.compartment,
                channel=object_loader.channel,
                feature_type="Minkowski",
                measurement=col,
            )
            for col in final_df.columns
            if col != "Metadata_Object_ObjectID"
        },
    )

    final_df.insert(
        0,
        "Metadata_Imaging_ImageID",
        object_loader.image_set_loader.image_id,
    )
    final_df.insert(
        1,
        "Metadata_Experiment_ImageSet",
        object_loader.image_set_loader.image_set_name,
    )

    # validate column names against schema
    for col in final_df.columns:
        try:
            validate_column_name_schema(
                column_name=col,
                compartments=[object_loader.compartment],
                channels=[f"{object_loader.channel}"],
            )
        except ValueError as e:
            raise ValueError(f"Column name {col} does not conform to schema: {e}")

    return final_df
