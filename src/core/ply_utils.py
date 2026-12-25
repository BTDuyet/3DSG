"""Pure-NumPy PLY utilities for sparse COLMAP clouds and standard 3DGS `scene.ply`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.core.io_utils import atomic_write_bytes

# Spherical harmonics degree-0 normalization constant: 1 / (2 * sqrt(pi))
SH_C0 = 0.28209479177387814


def rgb_to_sh0(rgb_01: np.ndarray) -> np.ndarray:
    """Convert normalized RGB values in `[0, 1]` to degree-0 SH DC coefficients."""
    return (np.asarray(rgb_01, dtype=np.float32) - 0.5) / SH_C0


def sh0_to_rgb(sh0: np.ndarray) -> np.ndarray:
    """Convert degree-0 SH DC coefficients to clipped RGB values in `[0, 1]`."""
    return np.clip(np.asarray(sh0, dtype=np.float32) * SH_C0 + 0.5, 0.0, 1.0)


@dataclass
class GaussianSplatData:
    """CPU container for standard 3D Gaussian Splatting parameters.

    Conventions (matching original 3DGS / gsplat / SuperSplat / Viser):
    - `xyz`: `(N, 3)` float32 centers in scene units.
    - `f_dc`: `(N, 3)` float32 degree-0 SH DC coefficients.
    - `f_rest`: `(N, K, 3)` float32 higher-order SH coefficients, where `K = (deg+1)^2 - 1`.
    - `opacity`: `(N,)` float32 raw logits (activated via sigmoid).
    - `scale`: `(N, 3)` float32 log-scales (activated via exp).
    - `rotation`: `(N, 4)` float32 quaternions `[w, x, y, z]`.
    """

    xyz: np.ndarray
    f_dc: np.ndarray
    f_rest: np.ndarray
    opacity: np.ndarray
    scale: np.ndarray
    rotation: np.ndarray

    @property
    def num_gaussians(self) -> int:
        return int(self.xyz.shape[0])

    @property
    def sh_degree(self) -> int:
        k = int(self.f_rest.shape[1]) if self.f_rest.ndim == 3 else 0
        total_basis = k + 1
        deg = int(round(np.sqrt(total_basis))) - 1
        return max(0, deg)

    @property
    def colors_rgb(self) -> np.ndarray:
        """Return view-independent DC RGB colors in `[0, 1]`, shape `(N, 3)`."""
        return sh0_to_rgb(self.f_dc)

    @property
    def activated_opacity(self) -> np.ndarray:
        """Return sigmoid-activated opacities in `(0, 1)`, shape `(N,)`."""
        clipped = np.clip(self.opacity, -50.0, 50.0)
        return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)

    def subset(self, indices: np.ndarray) -> GaussianSplatData:
        """Return a new `GaussianSplatData` keeping only the selected indices."""
        return GaussianSplatData(
            xyz=self.xyz[indices],
            f_dc=self.f_dc[indices],
            f_rest=self.f_rest[indices],
            opacity=self.opacity[indices],
            scale=self.scale[indices],
            rotation=self.rotation[indices],
        )


def _parse_ply_header(raw: bytes) -> tuple[int, list[tuple[str, str]], int]:
    marker = b"end_header\n"
    idx = raw.find(marker)
    if idx < 0:
        marker = b"end_header\r\n"
        idx = raw.find(marker)
    if idx < 0:
        raise ValueError("Invalid PLY file: missing 'end_header'")

    header_text = raw[:idx].decode("ascii")
    lines = [line.strip() for line in header_text.splitlines() if line.strip()]
    if not lines or lines[0] != "ply":
        raise ValueError("Invalid PLY file: header must start with 'ply'")

    fmt = None
    vertex_count = 0
    in_vertex = False
    properties: list[tuple[str, str]] = []
    for line in lines[1:]:
        parts = line.split()
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            if parts[1] == "vertex":
                vertex_count = int(parts[2])
                in_vertex = True
            else:
                in_vertex = False
        elif parts[0] == "property" and in_vertex:
            properties.append((parts[1], parts[2]))

    if fmt != "binary_little_endian":
        raise ValueError(f"Unsupported PLY format '{fmt}'; expected 'binary_little_endian'")
    return vertex_count, properties, idx + len(marker)


_PLY_TO_NUMPY_DTYPE: dict[str, str] = {
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
    "uchar": "u1",
    "uint8": "u1",
    "char": "i1",
    "int8": "i1",
    "short": "<i2",
    "int16": "<i2",
    "ushort": "<u2",
    "uint16": "<u2",
    "int": "<i4",
    "int32": "<i4",
    "uint": "<u4",
    "uint32": "<u4",
}


def _read_vertex_array(path: str | Path) -> tuple[np.ndarray, list[str]]:
    raw = Path(path).read_bytes()
    vertex_count, properties, data_offset = _parse_ply_header(raw)
    dtype_fields: list[tuple[str, str]] = []
    for p_type, p_name in properties:
        if p_type not in _PLY_TO_NUMPY_DTYPE:
            raise ValueError(f"Unsupported PLY property type '{p_type}' for '{p_name}'")
        dtype_fields.append((p_name, _PLY_TO_NUMPY_DTYPE[p_type]))

    dtype = np.dtype(dtype_fields)
    expected_bytes = vertex_count * dtype.itemsize
    payload = raw[data_offset : data_offset + expected_bytes]
    if len(payload) != expected_bytes:
        raise ValueError(
            f"Truncated PLY file {path}: expected {expected_bytes} bytes, got {len(payload)}"
        )
    arr = np.frombuffer(payload, dtype=dtype, count=vertex_count)
    return arr, [name for _, name in properties]


def load_sparse_ply(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load sparse COLMAP `points3D_sparse.ply` into `(xyz float32, rgb uint8)`."""
    verts, names = _read_vertex_array(path)
    name_set = set(names)
    for req in ("x", "y", "z"):
        if req not in name_set:
            raise ValueError(f"Sparse PLY {path} missing required property '{req}'")

    xyz = np.stack([verts["x"], verts["y"], verts["z"]], axis=-1).astype(np.float32)
    if {"red", "green", "blue"}.issubset(name_set):
        rgb = np.stack([verts["red"], verts["green"], verts["blue"]], axis=-1).astype(np.uint8)
    else:
        rgb = np.full((xyz.shape[0], 3), 128, dtype=np.uint8)
    return xyz, rgb


def save_gaussian_ply(path: str | Path, splats: GaussianSplatData) -> Path:
    """Atomically save a standard 3DGS binary little-endian `scene.ply` file."""
    n = splats.num_gaussians
    xyz = np.asarray(splats.xyz, dtype=np.float32).reshape(n, 3)
    f_dc = np.asarray(splats.f_dc, dtype=np.float32).reshape(n, 3)
    if splats.f_rest.size == 0:
        f_rest_flat = np.zeros((n, 0), dtype=np.float32)
    else:
        f_rest = np.asarray(splats.f_rest, dtype=np.float32)
        if f_rest.ndim != 3 or f_rest.shape[0] != n or f_rest.shape[2] != 3:
            raise ValueError(f"Expected f_rest of shape ({n}, K, 3), got {f_rest.shape}")
        # Standard 3DGS PLY layout: channel-major (all R, then G, then B)
        f_rest_flat = np.ascontiguousarray(f_rest.transpose(0, 2, 1).reshape(n, -1))

    opacity = np.asarray(splats.opacity, dtype=np.float32).reshape(n)
    scale = np.asarray(splats.scale, dtype=np.float32).reshape(n, 3)
    rotation = np.asarray(splats.rotation, dtype=np.float32).reshape(n, 4)

    num_rest = int(f_rest_flat.shape[1])
    prop_names = (
        ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
        + [f"f_rest_{i}" for i in range(num_rest)]
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    )

    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        *[f"property float {p}" for p in prop_names],
        "end_header",
    ]
    header = ("\n".join(header_lines) + "\n").encode("ascii")

    matrix = np.zeros((n, len(prop_names)), dtype="<f4")
    if n > 0:
        offset = 0
        matrix[:, offset : offset + 3] = xyz
        offset += 6  # skip zero normals (nx, ny, nz)
        matrix[:, offset : offset + 3] = f_dc
        offset += 3
        if num_rest > 0:
            matrix[:, offset : offset + num_rest] = f_rest_flat
            offset += num_rest
        matrix[:, offset] = opacity
        offset += 1
        matrix[:, offset : offset + 3] = scale
        offset += 3
        matrix[:, offset : offset + 4] = rotation

    return atomic_write_bytes(path, header + matrix.tobytes())


def load_gaussian_ply(path: str | Path) -> GaussianSplatData:
    """Load a standard 3DGS binary little-endian `scene.ply` file into CPU NumPy arrays."""
    verts, names = _read_vertex_array(path)
    n = int(verts.shape[0])
    name_set = set(names)
    for req in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"):
        if req not in name_set:
            raise ValueError(f"3DGS PLY {path} missing required property '{req}'")

    xyz = np.stack([verts["x"], verts["y"], verts["z"]], axis=-1).astype(np.float32)
    f_dc = np.stack([verts["f_dc_0"], verts["f_dc_1"], verts["f_dc_2"]], axis=-1).astype(np.float32)

    rest_names = sorted(
        (nm for nm in names if nm.startswith("f_rest_")),
        key=lambda nm: int(nm.split("_")[-1]),
    )
    if rest_names:
        if len(rest_names) % 3 != 0:
            raise ValueError(f"Invalid f_rest count ({len(rest_names)}); must be divisible by 3")
        k = len(rest_names) // 3
        rest_flat = np.stack([verts[nm] for nm in rest_names], axis=-1).astype(np.float32)
        f_rest = np.ascontiguousarray(rest_flat.reshape(n, 3, k).transpose(0, 2, 1))
    else:
        f_rest = np.zeros((n, 0, 3), dtype=np.float32)

    opacity = np.asarray(verts["opacity"], dtype=np.float32)
    scale = np.stack([verts["scale_0"], verts["scale_1"], verts["scale_2"]], axis=-1).astype(
        np.float32
    )
    rotation = np.stack(
        [verts["rot_0"], verts["rot_1"], verts["rot_2"], verts["rot_3"]], axis=-1
    ).astype(np.float32)

    return GaussianSplatData(
        xyz=xyz,
        f_dc=f_dc,
        f_rest=f_rest,
        opacity=opacity,
        scale=scale,
        rotation=rotation,
    )
