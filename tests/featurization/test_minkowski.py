from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pykarambola
import pytest
from pydantic import BaseModel, ConfigDict, field_validator
from skimage import measure

from zedprofiler.exceptions import ZedProfilerError
from zedprofiler.featurization import minkowski
from zedprofiler.featurization.minkowski import (
    calculate_minkowski_features,
    compute_minkowski,
)

ANISOTROPY_SPACINGS = [
    (1.0, 1.0, 1.0),
    (2.0, 1.0, 1.0),
    (5.0, 1.0, 1.0),
]
EXPECTED_COLUMN_COUNT = (
    4 + 6 * 8
)  # 4 scalars + 6 tensors x (3 eig, beta, trace, 3 axis)
VOLUME_TOLERANCE = 0.05
ISOTROPIC_BETA = 0.9
ALIGNED_AXIS = 0.99
PERPENDICULAR_AXIS = 0.1


class ImageSetLoaderModel(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    anisotropy_spacing: tuple[float, float, float]
    image_set_name: str = "testset"
    image_id: str = "testset"


class ObjectLoaderModel(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    label_image: np.ndarray
    object_ids: list[int]
    image_set_loader: ImageSetLoaderModel
    compartment: str = "Nuclei"
    channel: str = "DNA"

    @field_validator("label_image", mode="before")
    @classmethod
    def ensure_ndarray(_cls, v: object) -> np.ndarray:
        return np.asarray(v)


def make_ellipsoid(
    shape: tuple[int, int, int],
    center: tuple[float, float, float],
    radii: tuple[float, float, float],
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Boolean ellipsoid whose center/radii are in physical (Z, Y, X) units."""
    grids = np.meshgrid(
        *(np.arange(n) * s for n, s in zip(shape, spacing, strict=True)),
        indexing="ij",
    )
    dist = sum(((g - c) / r) ** 2 for g, c, r in zip(grids, center, radii, strict=True))
    return dist <= 1.0


def run(
    label: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    object_ids: list[int] | None = None,
) -> pd.DataFrame:
    imgset = ImageSetLoaderModel(anisotropy_spacing=spacing)
    if object_ids is None:
        object_ids = [int(v) for v in np.unique(label) if v != 0]
    loader = ObjectLoaderModel(
        label_image=label,
        object_ids=object_ids,
        image_set_loader=imgset,
    )
    return compute_minkowski(image_set_loader=imgset, object_loader=loader)


def col(name: str) -> str:
    return f"Nuclei_DNA_Minkowski_{name}"


def test_no_arguments_returns_empty_deterministic_schema() -> None:
    first = compute_minkowski()
    second = compute_minkowski()

    assert isinstance(first, pd.DataFrame)
    assert first.empty
    assert list(first.columns) == list(second.columns)
    assert next(iter(first.columns)) == "Metadata_Object_ObjectID"
    assert len(first.columns) == EXPECTED_COLUMN_COUNT + 1


def test_requires_both_loaders() -> None:
    imgset = ImageSetLoaderModel(anisotropy_spacing=(1.0, 1.0, 1.0))
    with pytest.raises(ZedProfilerError, match="requires both"):
        compute_minkowski(image_set_loader=imgset)


@pytest.mark.parametrize("anisotropy_spacing", ANISOTROPY_SPACINGS)
def test_returns_one_row_per_object_with_schema_valid_columns(
    anisotropy_spacing: tuple[float, float, float],
) -> None:
    label = np.zeros((16, 16, 16), dtype=int)
    label[2:7, 2:7, 2:7] = 1
    label[9:14, 9:14, 9:14] = 2

    df = run(label, anisotropy_spacing)

    assert df["Metadata_Object_ObjectID"].tolist() == [1, 2]
    assert df["Metadata_Imaging_ImageID"].eq("testset").all()
    assert df["Metadata_Experiment_ImageSet"].eq("testset").all()
    measurement_columns = [c for c in df.columns if "_Minkowski_" in c]
    assert len(measurement_columns) == EXPECTED_COLUMN_COUNT
    assert np.isfinite(df[measurement_columns].to_numpy()).all()
    # same column order as the empty schema (with prefixes applied)
    assert [c.rsplit("_", 1)[-1] for c in measurement_columns] == [
        c for c in compute_minkowski().columns if c != "Metadata_Object_ObjectID"
    ]


def test_skips_background_and_missing_object_ids() -> None:
    label = np.zeros((9, 9, 9), dtype=int)
    label[2:7, 2:7, 2:7] = 1

    df = run(label, object_ids=[0, 1, 99])

    assert df["Metadata_Object_ObjectID"].tolist() == [1]


def test_float_label_image_is_accepted() -> None:
    label = np.zeros((9, 9, 9), dtype=float)
    label[2:7, 2:7, 2:7] = 1

    assert run(label)["Metadata_Object_ObjectID"].tolist() == [1]


def test_sphere_matches_analytic_functionals() -> None:
    radius = 12.0
    mask = make_ellipsoid((40, 40, 40), (20, 20, 20), (radius, radius, radius))

    features = calculate_minkowski_features(mask, (1.0, 1.0, 1.0))

    assert features["W000"] == pytest.approx(
        4 / 3 * math.pi * radius**3,
        rel=VOLUME_TOLERANCE,
    )
    # W300 = 2 * pi * chi / 3 with chi = 2 for the closed surface (topology only)
    assert features["W300"] == pytest.approx(4 * math.pi / 3)
    assert features["W020-Beta"] > ISOTROPIC_BETA
    assert features["W120-Beta"] > ISOTROPIC_BETA


def test_elongated_object_is_anisotropic_with_principal_axis_along_length() -> None:
    # long axis along X (last axis)
    mask = make_ellipsoid((30, 30, 60), (15, 15, 30), (5, 6, 20))

    features = calculate_minkowski_features(mask, (1.0, 1.0, 1.0))

    assert features["W020-Beta"] < ISOTROPIC_BETA / 2
    assert features["W020-PrincipalAxisX"] > ALIGNED_AXIS
    assert abs(features["W020-PrincipalAxisZ"]) < PERPENDICULAR_AXIS
    assert abs(features["W020-PrincipalAxisY"]) < PERPENDICULAR_AXIS
    # eigenvalues are sorted by ascending magnitude
    assert (
        abs(features["W020-Eigval1"])
        <= abs(features["W020-Eigval2"])
        <= abs(features["W020-Eigval3"])
    )


def test_anisotropy_spacing_gives_physical_units() -> None:
    """A physical sphere sampled with 2x coarser Z looks round once spaced."""
    spacing = (2.0, 1.0, 1.0)
    radius = 10.0
    mask = make_ellipsoid(
        (20, 32, 32),
        (10 * spacing[0], 16, 16),
        (radius, radius, radius),
        spacing,
    )

    spaced = calculate_minkowski_features(mask, spacing)
    unspaced = calculate_minkowski_features(mask, (1.0, 1.0, 1.0))

    assert spaced["W000"] == pytest.approx(
        4 / 3 * math.pi * radius**3,
        rel=0.1,
    )
    assert spaced["W020-Beta"] > ISOTROPIC_BETA
    # ignoring the spacing sees a squashed object instead
    assert unspaced["W020-Beta"] < spaced["W020-Beta"] - 0.1


@pytest.mark.parametrize(
    "offset",
    [(0, 0, 0), (7, 5, 3), (14, 14, 14)],
)
def test_features_do_not_depend_on_position_or_image_edge(
    offset: tuple[int, int, int],
) -> None:
    """Same object anywhere (including touching the image edge) is identical."""
    blob = make_ellipsoid((10, 12, 14), (4.5, 5.5, 6.5), (4, 5, 6))
    reference = np.zeros((24, 26, 28), dtype=int)
    reference[:10, :12, :14] = blob
    moved = np.zeros_like(reference)
    z, y, x = offset
    moved[z : z + 10, y : y + 12, x : x + 14] = blob

    ref_row = run(reference).iloc[0].filter(like="_Minkowski_")
    moved_row = run(moved).iloc[0].filter(like="_Minkowski_")

    np.testing.assert_allclose(
        moved_row.to_numpy(dtype=float),
        ref_row.to_numpy(dtype=float),
        rtol=1e-9,
        atol=1e-9,
    )


def test_eigenvalues_are_rotation_invariant_and_axis_follows_rotation() -> None:
    mask = make_ellipsoid((24, 30, 50), (12, 15, 25), (5, 7, 18))
    # rotate 90 degrees in the Y-X plane: long axis moves from X to Y
    rotated = np.rot90(mask, axes=(1, 2))

    base = calculate_minkowski_features(mask, (1.0, 1.0, 1.0))
    turned = calculate_minkowski_features(
        np.ascontiguousarray(rotated), (1.0, 1.0, 1.0)
    )

    for suffix in ("Eigval1", "Eigval2", "Eigval3", "Beta", "Trace"):
        assert turned[f"W020-{suffix}"] == pytest.approx(base[f"W020-{suffix}"])
    assert base["W020-PrincipalAxisX"] > ALIGNED_AXIS
    assert turned["W020-PrincipalAxisY"] > ALIGNED_AXIS


@pytest.mark.parametrize("anisotropy_spacing", ANISOTROPY_SPACINGS)
def test_matches_pykarambola_mesh_api_on_marching_cubes_surface(
    anisotropy_spacing: tuple[float, float, float],
) -> None:
    """Cropping/padding/spacing plumbing agrees with calling pykarambola directly."""
    mask = make_ellipsoid((24, 28, 36), (11, 13, 17), (6, 8, 12))
    label = mask.astype(int)
    # embed in a larger image so the crop step is exercised
    big = np.zeros((40, 44, 52), dtype=int)
    big[8:32, 8:36, 8:44] = label

    df = run(big, anisotropy_spacing)

    padded = np.pad(mask.astype(float), 1)
    verts, faces, _normals, _values = measure.marching_cubes(
        padded,
        level=0.5,
        spacing=anisotropy_spacing,
    )
    reference = pykarambola.minkowski_tensors(
        verts,
        # skimage winds faces inward; pykarambola expects outward normals
        faces[:, ::-1],
        center="centroid_mesh",
        compute=["w000", "w100", "w200", "w300", "w020", "w120", "w102"],
    )

    row = df.iloc[0]
    for name in ("W000", "W100", "W200", "W300"):
        assert row[col(name)] == pytest.approx(reference[name.lower()], rel=1e-6)
    for name in ("W020", "W120", "W102"):
        expected = np.asarray(reference[f"{name.lower()}_eigvals"])
        got = [row[col(f"{name}-Eigval{i}")] for i in (1, 2, 3)]
        np.testing.assert_allclose(got, expected, rtol=1e-6)
        assert row[col(f"{name}-Trace")] == pytest.approx(
            np.trace(reference[name.lower()]),
            rel=1e-6,
        )


def test_principal_axis_sign_is_normalized() -> None:
    vectors = np.array([[0.0, 0.6, -0.8], [0.0, 0.8, 0.6], [1.0, 0.0, 0.0]])

    axis = minkowski._principal_axis(vectors)

    np.testing.assert_allclose(axis, [0.8, -0.6, 0.0])
    np.testing.assert_allclose(minkowski._principal_axis(-vectors), axis)


def test_object_that_cannot_be_meshed_gets_nan_not_a_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    label = np.zeros((9, 9, 9), dtype=int)
    label[1:4, 1:4, 1:4] = 1
    label[5:8, 5:8, 5:8] = 2
    real = minkowski.calculate_minkowski_features
    calls: list[int] = []

    def fail_first_object(
        object_mask: np.ndarray,
        spacing: tuple[float, float, float],
    ) -> dict[str, float]:
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("no surface")
        return real(object_mask, spacing)

    monkeypatch.setattr(minkowski, "calculate_minkowski_features", fail_first_object)

    df = run(label)

    assert df["Metadata_Object_ObjectID"].tolist() == [1, 2]
    values = df.filter(like="_Minkowski_")
    assert values.iloc[0].isna().all()
    assert values.iloc[1].notna().all()


def test_missing_pykarambola_raises_user_facing_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(_name: str) -> object:
        raise ImportError("no pykarambola")

    monkeypatch.setattr(minkowski, "import_module", fail)

    with pytest.raises(ZedProfilerError, match="pykarambola"):
        calculate_minkowski_features(np.ones((3, 3, 3), dtype=bool), (1.0, 1.0, 1.0))
