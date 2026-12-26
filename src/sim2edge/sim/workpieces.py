"""Parameterized inspection workpieces and watertight external OBJ support.

The procedural path generates randomized SMT PCB configurations with a single
defect state (``normal``, ``solder_bridge``, ``lifted_lead``, or
``surface_scratch``), configurable copper/solder materials, and small fixture
pose jitter. The external path validates a watertight ``.obj`` mesh, fits it
uniformly into a target fixture bounding box, and caches the normalized mesh
under cold storage for MuJoCo compilation.
"""

from __future__ import annotations

import hashlib
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DefectType = Literal["normal", "solder_bridge", "lifted_lead", "surface_scratch"]
WorkpieceKind = Literal["procedural_pcb", "external_obj"]

DEFECT_TYPES: tuple[DefectType, ...] = (
    "solder_bridge",
    "lifted_lead",
    "surface_scratch",
)

MAX_FIXTURE_OFFSET_M = 0.012
MAX_FIXTURE_YAW_RAD = math.radians(7.0)


def _finite_tuple(
    value: tuple[float, ...],
    *,
    name: str,
    length: int,
) -> tuple[float, ...]:
    if len(value) != length:
        raise ValueError(f"{name} must contain exactly {length} values")
    if not all(math.isfinite(float(item)) for item in value):
        raise ValueError(f"{name} must contain only finite values")
    return tuple(float(item) for item in value)


class WorkpieceConfig(BaseModel):
    """Frozen configuration for one fixture workpiece and its appearance."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: WorkpieceKind = "procedural_pcb"
    defect_type: DefectType = "normal"

    # Rigid fixture/PCB placement jitter relative to PCB_CENTER_XY.
    fixture_offset_xy_m: tuple[float, float] = (0.0, 0.0)
    fixture_yaw_rad: float = Field(default=0.0, ge=-MAX_FIXTURE_YAW_RAD, le=MAX_FIXTURE_YAW_RAD)

    # Single-defect placement/size (half extents) in the board frame.
    defect_offset_xy_m: tuple[float, float] = (0.0, -0.047)
    defect_size_m: tuple[float, float, float] = (0.0032, 0.0008, 0.0006)
    defect_yaw_rad: float = Field(default=0.0, ge=-1.2, le=1.2)
    defect_pitch_rad: float = Field(default=0.0, ge=-0.6, le=0.6)

    # Configurable glossy copper/solder materials.
    copper_specular: float = Field(default=1.0, ge=0.0, le=1.0)
    copper_shininess: float = Field(default=1.0, ge=0.0, le=1.0)
    solder_specular: float = Field(default=1.0, ge=0.0, le=1.0)
    solder_shininess: float = Field(default=1.0, ge=0.0, le=1.0)

    # External watertight mesh normalized into a target fixture bounding box.
    obj_path: Path | None = None
    target_size_m: tuple[float, float, float] = (0.12, 0.09, 0.035)
    obj_yaw_rad: float = Field(default=0.0, ge=-math.pi, le=math.pi)
    rgba: tuple[float, float, float, float] = (0.72, 0.74, 0.78, 1.0)
    metallic: float = Field(default=0.85, ge=0.0, le=1.0)
    roughness: float = Field(default=0.25, ge=0.0, le=1.0)
    specular: float = Field(default=1.0, ge=0.0, le=1.0)
    shininess: float = Field(default=1.0, ge=0.0, le=1.0)
    reflectance: float = Field(default=0.55, ge=0.0, le=1.0)

    @field_validator("fixture_offset_xy_m")
    @classmethod
    def _validate_fixture_offset(cls, value: tuple[float, float]) -> tuple[float, float]:
        x, y = _finite_tuple(value, name="fixture_offset_xy_m", length=2)
        limit = MAX_FIXTURE_OFFSET_M + 1e-9
        if abs(x) > limit or abs(y) > limit:
            raise ValueError(
                f"fixture_offset_xy_m components must be within +/-{MAX_FIXTURE_OFFSET_M} m"
            )
        return float(x), float(y)

    @field_validator("defect_offset_xy_m")
    @classmethod
    def _validate_defect_offset(cls, value: tuple[float, float]) -> tuple[float, float]:
        x, y = _finite_tuple(value, name="defect_offset_xy_m", length=2)
        if not -0.065 <= x <= 0.065 or not -0.050 <= y <= 0.050:
            raise ValueError("defect_offset_xy_m must stay on the 0.16 x 0.12 m PCB")
        return float(x), float(y)

    @field_validator("defect_size_m")
    @classmethod
    def _validate_defect_size(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        x, y, z = _finite_tuple(value, name="defect_size_m", length=3)
        if not 0.001 <= x <= 0.030 or not 0.0003 <= y <= 0.008 or not 0.0001 <= z <= 0.003:
            raise ValueError("defect_size_m half extents are outside supported PCB defect bounds")
        return float(x), float(y), float(z)

    @field_validator("target_size_m")
    @classmethod
    def _validate_target_size(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        x, y, z = _finite_tuple(value, name="target_size_m", length=3)
        if not 0.02 <= x <= 0.15 or not 0.02 <= y <= 0.12 or not 0.005 <= z <= 0.06:
            raise ValueError(
                "target_size_m must fit the fixture: x<=0.15, y<=0.12, z in [0.005, 0.06]"
            )
        return float(x), float(y), float(z)

    @field_validator("rgba")
    @classmethod
    def _validate_rgba(
        cls,
        value: tuple[float, float, float, float],
    ) -> tuple[float, float, float, float]:
        rgba = _finite_tuple(value, name="rgba", length=4)
        if not all(0.0 <= channel <= 1.0 for channel in rgba):
            raise ValueError("rgba channels must be in [0, 1]")
        return float(rgba[0]), float(rgba[1]), float(rgba[2]), float(rgba[3])

    @model_validator(mode="after")
    def _validate_external_mesh(self) -> WorkpieceConfig:
        if self.kind == "external_obj":
            if self.obj_path is None:
                raise ValueError("external_obj workpieces require obj_path")
            if self.defect_type != "normal":
                raise ValueError("external_obj workpieces do not support procedural defects")
        return self


def sample_workpiece_config(
    rng: np.random.Generator,
    *,
    defect_type: DefectType = "normal",
    kind: WorkpieceKind = "procedural_pcb",
    obj_path: Path | None = None,
) -> WorkpieceConfig:
    """Sample a deterministic randomized workpiece configuration from ``rng``."""
    fixture_offset = (
        float(rng.uniform(-0.009, 0.009)),
        float(rng.uniform(-0.009, 0.009)),
    )
    fixture_yaw = float(rng.uniform(-math.radians(5.0), math.radians(5.0)))
    copper_specular = float(rng.uniform(0.78, 1.0))
    copper_shininess = float(rng.uniform(0.86, 1.0))
    solder_specular = float(rng.uniform(0.82, 1.0))
    solder_shininess = float(rng.uniform(0.88, 1.0))

    if kind == "external_obj":
        if obj_path is None:
            raise ValueError("obj_path is required when kind='external_obj'")
        return WorkpieceConfig(
            kind="external_obj",
            defect_type="normal",
            fixture_offset_xy_m=fixture_offset,
            fixture_yaw_rad=fixture_yaw,
            obj_path=obj_path,
            target_size_m=(0.12, 0.09, 0.035),
            obj_yaw_rad=float(rng.uniform(-math.pi, math.pi)),
            rgba=(
                float(rng.uniform(0.58, 0.82)),
                float(rng.uniform(0.60, 0.84)),
                float(rng.uniform(0.64, 0.88)),
                1.0,
            ),
            metallic=float(rng.uniform(0.70, 1.0)),
            roughness=float(rng.uniform(0.14, 0.36)),
            specular=float(rng.uniform(0.80, 1.0)),
            shininess=float(rng.uniform(0.82, 1.0)),
            reflectance=float(rng.uniform(0.40, 0.70)),
        )

    if defect_type == "solder_bridge":
        defect_offset = (
            float(rng.uniform(-0.032, 0.032)),
            float(rng.uniform(-0.050, -0.035)),
        )
        defect_size = (
            float(rng.uniform(0.0028, 0.0045)),
            float(rng.uniform(0.0010, 0.0014)),
            float(rng.uniform(0.0005, 0.0008)),
        )
        defect_yaw = float(rng.uniform(-0.15, 0.15))
        defect_pitch = 0.0
    elif defect_type == "lifted_lead":
        defect_offset = (
            float(rng.uniform(0.035, 0.052)),
            float(rng.uniform(-0.004, 0.016)),
        )
        defect_size = (
            float(rng.uniform(0.0040, 0.0070)),
            float(rng.uniform(0.0012, 0.0018)),
            float(rng.uniform(0.0005, 0.0008)),
        )
        defect_yaw = float(rng.uniform(-0.22, 0.22))
        defect_pitch = float(rng.uniform(0.16, 0.34))
    elif defect_type == "surface_scratch":
        # Keep the scratch on the open upper board strip above the IC packages
        # so it is visible from the spherical camera envelope.
        defect_offset = (
            float(rng.uniform(-0.045, 0.045)),
            float(rng.uniform(0.030, 0.046)),
        )
        defect_size = (
            float(rng.uniform(0.010, 0.022)),
            float(rng.uniform(0.0007, 0.0010)),
            float(rng.uniform(0.00018, 0.00025)),
        )
        defect_yaw = float(rng.uniform(-0.45, 0.45))
        defect_pitch = 0.0
    else:
        defect_offset = (float(rng.uniform(-0.02, 0.02)), float(rng.uniform(-0.02, 0.02)))
        defect_size = (0.0032, 0.0008, 0.0006)
        defect_yaw = 0.0
        defect_pitch = 0.0

    return WorkpieceConfig(
        kind="procedural_pcb",
        defect_type=defect_type,
        fixture_offset_xy_m=fixture_offset,
        fixture_yaw_rad=fixture_yaw,
        defect_offset_xy_m=defect_offset,
        defect_size_m=defect_size,
        defect_yaw_rad=defect_yaw,
        defect_pitch_rad=defect_pitch,
        copper_specular=copper_specular,
        copper_shininess=copper_shininess,
        solder_specular=solder_specular,
        solder_shininess=solder_shininess,
    )


class ExternalMeshError(ValueError):
    """Raised when an external OBJ mesh is malformed or not watertight."""


@dataclass(frozen=True, slots=True)
class NormalizedMesh:
    """Path and normalized extents of a watertight external OBJ mesh."""

    path: Path
    extents_m: tuple[float, float, float]
    source_path: Path


def _parse_obj(path: Path) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ExternalMeshError(f"Unable to read OBJ mesh {path}: {exc}") from exc

    vertices: list[tuple[float, float, float]] = []
    raw_faces: list[tuple[int, list[str]]] = []
    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if parts[0] == "v":
            if len(parts) < 4:
                raise ExternalMeshError(f"{path}:{line_number}: vertex requires three coordinates")
            try:
                coords = tuple(float(item) for item in parts[1:4])
            except ValueError as exc:
                raise ExternalMeshError(
                    f"{path}:{line_number}: vertex coordinates must be numeric"
                ) from exc
            if not all(math.isfinite(value) for value in coords):
                raise ExternalMeshError(f"{path}:{line_number}: non-finite vertex coordinate")
            vertices.append((coords[0], coords[1], coords[2]))
        elif parts[0] == "f":
            raw_faces.append((line_number, parts[1:]))

    if not vertices:
        raise ExternalMeshError(f"{path}: OBJ contains no vertices")
    if not raw_faces:
        raise ExternalMeshError(f"{path}: OBJ contains no faces")

    faces: list[tuple[int, int, int]] = []
    vertex_count = len(vertices)
    for line_number, tokens in raw_faces:
        if len(tokens) < 3:
            raise ExternalMeshError(f"{path}:{line_number}: face requires at least three vertices")
        indices: list[int] = []
        for token in tokens:
            index_token = token.split("/", 1)[0]
            try:
                raw_index = int(index_token)
            except ValueError as exc:
                raise ExternalMeshError(
                    f"{path}:{line_number}: invalid face vertex index {token!r}"
                ) from exc
            if raw_index == 0:
                raise ExternalMeshError(f"{path}:{line_number}: OBJ indices are 1-based")
            resolved = raw_index - 1 if raw_index > 0 else vertex_count + raw_index
            if not 0 <= resolved < vertex_count:
                raise ExternalMeshError(
                    f"{path}:{line_number}: vertex index {raw_index} out of range"
                )
            indices.append(resolved)
        for triangle_index in range(1, len(indices) - 1):
            faces.append((indices[0], indices[triangle_index], indices[triangle_index + 1]))

    if not faces:
        raise ExternalMeshError(f"{path}: OBJ contains no triangular faces")
    vertex_array = np.asarray(vertices, dtype=np.float64)
    face_array = np.asarray(faces, dtype=np.int64)
    if not np.all(np.isfinite(vertex_array)):
        raise ExternalMeshError(f"{path}: OBJ contains non-finite vertices")
    return vertex_array, face_array


def _validate_watertight_surface(
    path: Path,
    vertices: NDArray[np.float64],
    faces: NDArray[np.int64],
) -> NDArray[np.int64]:
    directed_edges: dict[tuple[int, int], int] = {}
    for face in faces:
        a, b, c = (int(face[0]), int(face[1]), int(face[2]))
        if a == b or b == c or a == c:
            raise ExternalMeshError(f"{path}: degenerate triangle with repeated vertex index")
        for edge in ((a, b), (b, c), (c, a)):
            directed_edges[edge] = directed_edges.get(edge, 0) + 1

    for edge, count in directed_edges.items():
        if count != 1:
            raise ExternalMeshError(
                f"{path}: non-manifold or inconsistently oriented duplicate edge {edge}"
            )
        reverse = (edge[1], edge[0])
        if directed_edges.get(reverse, 0) != 1:
            raise ExternalMeshError(
                f"{path}: mesh is not watertight; edge {edge} has no matching reverse face"
            )

    triangles = vertices[faces]
    edge_lengths = np.linalg.norm(
        triangles[:, [1, 2, 0], :] - triangles,
        axis=-1,
    )
    areas = 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=-1,
    )
    scale = float(np.max(edge_lengths))
    if scale <= 1e-12:
        raise ExternalMeshError(f"{path}: mesh has zero spatial extent")
    if np.any(areas <= 1e-14 * scale * scale):
        raise ExternalMeshError(f"{path}: mesh contains a degenerate zero-area triangle")

    signed_volume = float(
        np.sum(np.einsum("ij,ij->i", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])))
        / 6.0
    )
    if abs(signed_volume) <= 1e-12 * scale**3:
        raise ExternalMeshError(f"{path}: mesh encloses near-zero volume")

    if signed_volume < 0.0:
        faces = faces[:, [0, 2, 1]].copy()
    return faces


def load_and_normalize_obj(
    obj_path: Path,
    target_size_m: tuple[float, float, float],
    destination: Path,
) -> NormalizedMesh:
    """Validate a watertight OBJ and write a uniformly fitted normalized copy."""
    source_path = Path(obj_path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"External OBJ mesh not found: {source_path}")

    vertices, faces = _parse_obj(source_path)
    faces = _validate_watertight_surface(source_path, vertices, faces)

    bbox_min = np.min(vertices, axis=0)
    bbox_max = np.max(vertices, axis=0)
    extent = bbox_max - bbox_min
    if np.any(extent <= 1e-12):
        raise ExternalMeshError(f"{source_path}: mesh bounding box is degenerate")

    target = np.asarray(target_size_m, dtype=np.float64)
    scale = float(np.min(target / extent))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ExternalMeshError(f"{source_path}: invalid normalization scale")
    center = 0.5 * (bbox_min + bbox_max)
    normalized = (vertices - center) * scale
    normalized_extent = extent * scale

    destination.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# sim2edge normalized watertight external workpiece mesh"]
    lines.extend(
        f"v {vertex[0]:.9g} {vertex[1]:.9g} {vertex[2]:.9g}" for vertex in normalized
    )
    lines.extend(
        f"f {int(face[0]) + 1} {int(face[1]) + 1} {int(face[2]) + 1}" for face in faces
    )
    payload = "\n".join(lines) + "\n"

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temp_path = Path(handle.name)
        try:
            handle.write(payload)
        except BaseException:
            handle.close()
            temp_path.unlink(missing_ok=True)
            raise
    temp_path.replace(destination)

    return NormalizedMesh(
        path=destination,
        extents_m=(
            float(normalized_extent[0]),
            float(normalized_extent[1]),
            float(normalized_extent[2]),
        ),
        source_path=source_path,
    )


def prepare_external_mesh(
    config: WorkpieceConfig,
    mesh_cache_dir: Path,
) -> NormalizedMesh:
    """Validate ``config``'s external OBJ and return a cached normalized mesh."""
    if config.kind != "external_obj" or config.obj_path is None:
        raise ValueError("prepare_external_mesh requires an external_obj WorkpieceConfig")
    source_path = config.obj_path.expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"External OBJ mesh not found: {source_path}")

    digest = hashlib.sha256()
    digest.update(b"sim2edge-external-obj-v1|")
    digest.update(source_path.read_bytes())
    digest.update(
        f"|{config.target_size_m[0]:.9g},{config.target_size_m[1]:.9g},"
        f"{config.target_size_m[2]:.9g}".encode()
    )
    cache_path = mesh_cache_dir.expanduser().resolve() / f"{digest.hexdigest()[:24]}.obj"
    if cache_path.is_file() and cache_path.stat().st_size > 0:
        vertex_array, faces = _parse_obj(cache_path)
        faces = _validate_watertight_surface(cache_path, vertex_array, faces)
        del faces
        extents = np.max(vertex_array, axis=0) - np.min(vertex_array, axis=0)
        return NormalizedMesh(
            path=cache_path,
            extents_m=(float(extents[0]), float(extents[1]), float(extents[2])),
            source_path=source_path,
        )
    return load_and_normalize_obj(source_path, config.target_size_m, cache_path)
