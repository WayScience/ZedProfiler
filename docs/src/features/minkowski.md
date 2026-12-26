# Minkowski

## Description

Minkowski features describe the size, surface curvature, directionality, and orientation of each segmented 3D object using Minkowski functionals and rank-2 Minkowski tensors from integral geometry.
Unlike simple bounding-box or ellipsoid-fit descriptors, tensors capture anisotropy and orientation of the volume, surface, and curvature distributions without assuming an ellipsoidal shape.

Values are computed with [pykarambola](https://github.com/Ishihara-SynthMorph/pykarambola) on a marching-cubes surface of each object (Khurana and Ishihara, *Bioinformatics Advances*, 2026, [doi:10.1093/bioadv/vbag273](https://doi.org/10.1093/bioadv/vbag273)).
The feature type is `Minkowski`, and it is channel-agnostic: it only uses the compartment mask, so the channel in the column name is for naming only.

## Features extracted

Column names follow `<Compartment>_<Channel>_Minkowski_<Measurement>`.

### Scalar functionals

| Measurement | Description                                                 |
| ----------- | ----------------------------------------------------------- |
| `W000`      | Volume                                                      |
| `W100`      | Surface area / 3                                            |
| `W200`      | Integrated mean curvature / 3                               |
| `W300`      | 2 * pi * Euler characteristic / 3 (topology of the surface) |

The factor of 3 follows the karambola/Hadwiger convention. Recover surface area as `3 * W100`.

### Rank-2 tensors

For each of `W020` (volume), `W120` (surface), `W220` (curvature), `W320` (topology), `W102` (surface normals), and `W202` (curvature normals), these measurements are reported as `<Tensor>-<Suffix>`:

| Suffix                                               | Description                                                                                  |
| ---------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| `Eigval1`, `Eigval2`, `Eigval3`                      | Tensor eigenvalues, sorted by ascending magnitude                                            |
| `Beta`                                               | Anisotropy index `\|Eigval1\| / \|Eigval3\|`: 1 is isotropic, near 0 is strongly directional |
| `Trace`                                              | Trace of the tensor                                                                          |
| `PrincipalAxisZ`, `PrincipalAxisY`, `PrincipalAxisX` | Unit eigenvector of the largest eigenvalue, in (Z, Y, X) order                               |

## Calculation notes

- Lengths use the image set's `anisotropy_spacing` (Z, Y, X), so values are in physical units.
- Tensors are taken about each object's own mesh centroid, so they do not depend on where the object sits in the image. Objects touching the image edge are padded by one voxel so their surface is closed.
- The surface comes from marching cubes at level 0.5 on the binary mask. For small objects the meshed volume differs from the voxel count (for a 3x3x3 cube, about 23 vs 27); for large nuclei the two agree to within 1%.
- The sign of an eigenvector is arbitrary, so `PrincipalAxis*` is flipped so its largest-magnitude component is positive. For (near-)isotropic objects the eigenvalues are tied and the axis is not meaningful.
- If a surface cannot be built for an object, all of its Minkowski columns are `NaN` and other objects are unaffected.

## Applications

- Measuring nuclear or organoid elongation and flatness
- Comparing orientation of objects relative to the imaging axes
- Quantifying surface roughness and curvature differences between conditions
