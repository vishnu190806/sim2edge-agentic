"""Procedural UR5e inspection-cell scene with parameterized workpieces.

The scene starts from the pinned MuJoCo Menagerie UR5e MJCF and programmatically
adds a workbench, robot pedestal, fixture, procedural SMT PCB or normalized
watertight external OBJ workpiece, configurable visual defects, collision proxies
(``table_col``/``workpiece_hull``), wrist camera, and configurable glare lights
before compiling with ``mujoco.MjSpec``.
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from sim2edge.sim.workpieces import (
    NormalizedMesh,
    WorkpieceConfig,
    prepare_external_mesh,
)

# Workcell geometry in metres. The tabletop is z = 0 and the UR5e base sits on a
# 12 cm pedestal so the wrist has clearance for low-angle inspection views.
TABLE_TOP_Z = 0.0
PEDESTAL_HEIGHT = 0.12
PCB_CENTER_XY = (0.52, 0.0)
PCB_SIZE = (0.16, 0.12, 0.006)
PCB_CENTER_Z = 0.083
PCB_TOP_Z = PCB_CENTER_Z + PCB_SIZE[2] / 2.0
ROI_CENTROID = np.array([PCB_CENTER_XY[0], PCB_CENTER_XY[1], PCB_TOP_Z + 0.002])
FIXTURE_TOP_Z = 0.08

CAMERA_SITE_NAME = "camera_site"
WRIST_CAMERA_NAME = "wrist_cam"
CAMERA_FOVY_DEG = 45.0

# Inspection-ready nominal posture: elbow-up UR5e with the base pan aimed over
# the PCB. Keeping the wrist high gives IK a collision-free, centered start.
SCENE_HOME_QPOS: tuple[float, ...] = (
    -3.40,
    -1.5708,
    1.5708,
    -1.5708,
    -1.5708,
    0.0,
)

_DEFECT_CLASS_BY_TYPE: dict[str, str] = {
    "solder_bridge": "solder_bridge",
    "lifted_lead": "lifted_lead",
    "surface_scratch": "surface_scratch",
}


class DefectConfig(BaseModel):
    """Toggle procedural PCB defects for visual inspection benchmarks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    solder_bridge: bool = False
    lifted_lead: bool = False
    scratch: bool = False


class LightingConfig(BaseModel):
    """Configurable key light used to sweep glare incidence across the PCB."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["spot", "directional"] = "spot"
    azimuth_deg: float = Field(default=35.0, ge=-180.0, le=180.0)
    elevation_deg: float = Field(default=55.0, ge=5.0, le=89.0)
    distance_m: float = Field(default=0.9, gt=0.1, le=5.0)
    intensity: float = Field(default=2.2, gt=0.0, le=20.0)
    specular_intensity: float = Field(default=4.5, ge=0.0, le=40.0)
    color: tuple[float, float, float] = (1.0, 0.98, 0.94)
    spot_cutoff_deg: float = Field(default=55.0, gt=1.0, lt=89.0)
    spot_exponent: float = Field(default=2.0, ge=0.0, le=20.0)
    fill_intensity: float = Field(default=0.22, ge=0.0, le=5.0)
    headlight_ambient: float = Field(default=0.18, ge=0.0, le=1.0)
    headlight_diffuse: float = Field(default=0.10, ge=0.0, le=1.0)


@dataclass(frozen=True, slots=True)
class InspectionScene:
    """Compiled scene plus metadata needed by IK and rendering."""

    model: mujoco.MjModel
    xml: str
    roi_centroid: np.ndarray
    roi_geom_names: tuple[str, ...]
    ur5e_dir: Path
    defects: DefectConfig
    lighting: LightingConfig
    workpiece: WorkpieceConfig
    segmentation_classes: dict[str, tuple[int, ...]]
    defect_geom_ids: dict[str, tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class _DefectGeomSpec:
    name: str
    class_name: str
    pos: tuple[float, float, float]
    size: tuple[float, float, float]
    material: str
    quat: tuple[float, float, float, float] | None = None


@dataclass(frozen=True, slots=True)
class _BuiltXml:
    xml: str
    roi_centroid: np.ndarray
    roi_geom_names: tuple[str, ...]
    class_geom_names: dict[str, tuple[str, ...]]


def default_cold_dir() -> Path:
    """Return ``SIM2EDGE_COLD_DIR`` or the native Linux Btrfs cold cache."""
    override = os.environ.get("SIM2EDGE_COLD_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "sim2edge_cold"


def default_ur5e_asset_dir() -> Path:
    """Return ``<SIM2EDGE_COLD_DIR>/assets/ur5e`` without creating it."""
    return default_cold_dir() / "assets" / "ur5e"


def default_mesh_cache_dir() -> Path:
    """Return ``<SIM2EDGE_COLD_DIR>/cache/workpiece_meshes`` without creating it."""
    return default_cold_dir() / "cache" / "workpiece_meshes"


def _vec_str(values: tuple[float, ...] | list[float] | np.ndarray) -> str:
    return " ".join(f"{float(value):.8g}" for value in values)


def _scaled_color(color: tuple[float, float, float], scale: float) -> str:
    return _vec_str((color[0] * scale, color[1] * scale, color[2] * scale))


def _yaw_quat(yaw_rad: float) -> tuple[float, float, float, float]:
    half = yaw_rad / 2.0
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _quat_mul(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    return (
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    )


def _add_material(
    asset: ET.Element,
    *,
    name: str,
    rgba: tuple[float, float, float, float],
    specular: float,
    shininess: float,
    reflectance: float,
    metallic: float,
    roughness: float,
) -> None:
    attributes = {
        "name": name,
        "rgba": _vec_str(rgba),
        "specular": f"{specular:g}",
        "shininess": f"{shininess:g}",
        "reflectance": f"{reflectance:g}",
        "metallic": f"{metallic:g}",
        "roughness": f"{roughness:g}",
    }
    existing = asset.find(f"material[@name='{name}']")
    if existing is None:
        ET.SubElement(asset, "material", attributes)
    else:
        existing.attrib.update(attributes)


def _add_box(
    parent: ET.Element,
    *,
    name: str,
    pos: tuple[float, float, float],
    size: tuple[float, float, float],
    material: str | None = None,
    rgba: tuple[float, float, float, float] | None = None,
    group: int = 0,
    contype: int = 0,
    conaffinity: int = 0,
    quat: tuple[float, float, float, float] | None = None,
    extra: dict[str, str] | None = None,
) -> ET.Element:
    attributes: dict[str, str] = {
        "name": name,
        "type": "box",
        "pos": _vec_str(pos),
        "size": _vec_str(size),
        "group": str(group),
        "contype": str(contype),
        "conaffinity": str(conaffinity),
    }
    if material is not None:
        attributes["material"] = material
    if rgba is not None:
        attributes["rgba"] = _vec_str(rgba)
    if quat is not None:
        attributes["quat"] = _vec_str(quat)
    if extra:
        attributes.update(extra)
    return ET.SubElement(parent, "geom", attributes)


def _legacy_defect_specs(defects: DefectConfig) -> tuple[_DefectGeomSpec, ...]:
    specs: list[_DefectGeomSpec] = []
    if defects.solder_bridge:
        specs.append(
            _DefectGeomSpec(
                name="defect_solder_bridge",
                class_name="solder_bridge",
                pos=(0.0, -0.047, PCB_TOP_Z + 0.0009),
                size=(0.0032, 0.0008, 0.0006),
                material="solder",
            )
        )
    if defects.lifted_lead:
        specs.append(
            _DefectGeomSpec(
                name="defect_lifted_lead",
                class_name="lifted_lead",
                pos=(0.032, 0.0035, 0.0930),
                size=(0.0070, 0.0017, 0.0006),
                material="lead",
                quat=(math.cos(0.22), 0.0, math.sin(0.22), 0.0),
            )
        )
    if defects.scratch:
        specs.append(
            _DefectGeomSpec(
                name="defect_scratch",
                class_name="surface_scratch",
                pos=(0.046, 0.030, PCB_TOP_Z + 0.00025),
                size=(0.018, 0.00045, 0.00018),
                material="copper",
                quat=(math.cos(0.25), 0.0, 0.0, math.sin(0.25)),
            )
        )
    return tuple(specs)


def _workpiece_defect_specs(workpiece: WorkpieceConfig) -> tuple[_DefectGeomSpec, ...]:
    defect_type = workpiece.defect_type
    if defect_type == "normal":
        return ()
    x, y = workpiece.defect_offset_xy_m
    sx, sy, sz = workpiece.defect_size_m
    yaw_quat = _yaw_quat(workpiece.defect_yaw_rad)
    pitch_half = workpiece.defect_pitch_rad / 2.0
    pitch_quat = (math.cos(pitch_half), 0.0, math.sin(pitch_half), 0.0)
    if defect_type == "solder_bridge":
        return (
            _DefectGeomSpec(
                name="defect_solder_bridge",
                class_name="solder_bridge",
                pos=(x, y, PCB_TOP_Z + 0.0009),
                size=(sx, sy, sz),
                material="solder",
                quat=yaw_quat,
            ),
        )
    if defect_type == "lifted_lead":
        return (
            _DefectGeomSpec(
                name="defect_lifted_lead",
                class_name="lifted_lead",
                pos=(x, y, PCB_TOP_Z + 0.006 + sz),
                size=(sx, sy, sz),
                material="lead",
                quat=_quat_mul(yaw_quat, pitch_quat),
            ),
        )
    return (
        _DefectGeomSpec(
            name="defect_scratch",
            class_name="surface_scratch",
            pos=(x, y, PCB_TOP_Z + sz + 0.00005),
            size=(sx, sy, sz),
            material="copper",
            quat=yaw_quat,
        ),
    )


def _legacy_defect_config(workpiece: WorkpieceConfig) -> DefectConfig:
    defect_type = workpiece.defect_type
    return DefectConfig(
        solder_bridge=defect_type == "solder_bridge",
        lifted_lead=defect_type == "lifted_lead",
        scratch=defect_type == "surface_scratch",
    )


def _world_roi_centroid(
    local_roi: tuple[float, float, float],
    workpiece: WorkpieceConfig,
) -> np.ndarray:
    offset_x, offset_y = workpiece.fixture_offset_xy_m
    yaw = workpiece.fixture_yaw_rad
    cos_yaw = math.cos(yaw)
    sin_yaw = math.sin(yaw)
    local = np.array(local_roi, dtype=np.float64)
    rotated = np.array(
        [
            cos_yaw * local[0] - sin_yaw * local[1],
            sin_yaw * local[0] + cos_yaw * local[1],
            local[2],
        ],
        dtype=np.float64,
    )
    origin = np.array(
        [PCB_CENTER_XY[0] + offset_x, PCB_CENTER_XY[1] + offset_y, 0.0],
        dtype=np.float64,
    )
    return origin + rotated


def _workpiece_body(
    worldbody: ET.Element,
    workpiece: WorkpieceConfig,
) -> ET.Element:
    offset_x, offset_y = workpiece.fixture_offset_xy_m
    return ET.SubElement(
        worldbody,
        "body",
        {
            "name": "workpiece",
            "pos": _vec_str((PCB_CENTER_XY[0] + offset_x, PCB_CENTER_XY[1] + offset_y, 0.0)),
            "quat": _vec_str(_yaw_quat(workpiece.fixture_yaw_rad)),
        },
    )


def _add_pcb_geometry(
    body: ET.Element,
    defect_specs: tuple[_DefectGeomSpec, ...],
) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """Add fixture, PCB, SMT parts, and defects in the jittered workpiece body."""
    all_names: list[str] = []
    roi_names: list[str] = []
    class_names: dict[str, list[str]] = {}

    def box(
        name: str,
        pos: tuple[float, float, float],
        size: tuple[float, float, float],
        *,
        material: str,
        roi: bool = True,
        class_name: str | None = "pcb_board",
        quat: tuple[float, float, float, float] | None = None,
        extra: dict[str, str] | None = None,
    ) -> None:
        _add_box(
            body,
            name=name,
            pos=pos,
            size=size,
            material=material,
            group=0,
            contype=0,
            conaffinity=0,
            quat=quat,
            extra=extra,
        )
        all_names.append(name)
        if roi:
            roi_names.append(name)
        if class_name is not None:
            class_names.setdefault(class_name, []).append(name)

    # Anodized fixture pedestal under the board.
    box(
        "fixture_visual",
        (0.0, 0.0, 0.04),
        (0.092, 0.072, 0.04),
        material="fixture",
        roi=False,
        class_name=None,
    )

    # Solder-mask PCB substrate.
    box(
        "pcb_substrate",
        (0.0, 0.0, PCB_CENTER_Z),
        (PCB_SIZE[0] / 2.0, PCB_SIZE[1] / 2.0, PCB_SIZE[2] / 2.0),
        material="pcb_green",
    )

    # Copper traces on the top surface.
    trace_specs = (
        (-0.045, 0.040, 0.022, 0.0012),
        (-0.040, 0.031, 0.032, 0.0012),
        (0.020, 0.043, 0.036, 0.0012),
        (-0.048, -0.010, 0.025, 0.0012),
        (0.035, 0.008, 0.028, 0.0012),
        (0.043, -0.004, 0.018, 0.0012),
    )
    for index, (x, y, length, width) in enumerate(trace_specs):
        box(
            f"pcb_trace_{index}",
            (x, y, PCB_TOP_Z + 0.00012),
            (length / 2.0, width / 2.0, 0.00012),
            material="copper",
        )

    # Solder pads: two rows near the front edge plus a connector footprint.
    pad_index = 0
    for y in (-0.047, -0.037):
        for col in range(9):
            x = -0.040 + col * 0.010
            box(
                f"pcb_pad_{pad_index}",
                (x, y, PCB_TOP_Z + 0.00045),
                (0.0030, 0.0020, 0.00035),
                material="solder",
            )
            pad_index += 1
    for col in range(4):
        box(
            f"pcb_pad_{pad_index}",
            (-0.058 + col * 0.007, 0.045, PCB_TOP_Z + 0.00045),
            (0.0024, 0.0040, 0.00035),
            material="solder",
        )
        pad_index += 1

    # Main IC package and gull-wing leads.
    ic_x, ic_y = -0.015, 0.006
    box(
        "pcb_ic_main",
        (ic_x, ic_y, 0.090),
        (0.021, 0.015, 0.004),
        material="ic_black",
        class_name="ic_package",
    )
    for side in (-1.0, 1.0):
        for pin in range(6):
            y = ic_y - 0.0125 + pin * 0.005
            box(
                f"pcb_lead_main_{'l' if side < 0 else 'r'}_{pin}",
                (ic_x + side * 0.026, y, 0.0872),
                (0.005, 0.0017, 0.0008),
                material="lead",
                class_name="ic_package",
            )

    # Secondary IC package with leads.
    ic2_x, ic2_y = 0.040, -0.020
    box(
        "pcb_ic_secondary",
        (ic2_x, ic2_y, 0.0895),
        (0.013, 0.010, 0.0035),
        material="ic_black",
        class_name="ic_package",
    )
    for side in (-1.0, 1.0):
        for pin in range(4):
            y = ic2_y - 0.0075 + pin * 0.005
            box(
                f"pcb_lead_secondary_{'l' if side < 0 else 'r'}_{pin}",
                (ic2_x + side * 0.016, y, 0.0870),
                (0.0035, 0.0015, 0.0007),
                material="lead",
                class_name="ic_package",
            )

    # Small cylindrical capacitor cans rendered as short boxes with metallic tops.
    for index, (x, y) in enumerate(((-0.055, -0.012), (0.015, 0.030))):
        box(
            f"pcb_cap_{index}",
            (x, y, 0.0885),
            (0.0045, 0.0045, 0.0025),
            material="solder",
        )

    for spec in defect_specs:
        box(
            spec.name,
            spec.pos,
            spec.size,
            material=spec.material,
            class_name=spec.class_name,
            quat=spec.quat,
        )

    return all_names, roi_names, class_names


def _add_external_geometry(
    body: ET.Element,
    workpiece: WorkpieceConfig,
    mesh: NormalizedMesh,
) -> tuple[list[str], list[str], dict[str, list[str]]]:
    all_names = ["fixture_visual"]
    roi_names: list[str] = []
    class_names: dict[str, list[str]] = {"workpiece_obj": []}

    _add_box(
        body,
        name="fixture_visual",
        pos=(0.0, 0.0, 0.04),
        size=(0.092, 0.072, 0.04),
        material="fixture",
        group=0,
        contype=0,
        conaffinity=0,
    )

    extent_x, extent_y, extent_z = mesh.extents_m
    mesh_center_z = FIXTURE_TOP_Z + extent_z / 2.0
    mesh_quat = _yaw_quat(workpiece.obj_yaw_rad)
    ET.SubElement(
        body,
        "geom",
        {
            "name": "workpiece_mesh",
            "type": "mesh",
            "mesh": "workpiece_mesh_asset",
            "pos": _vec_str((0.0, 0.0, mesh_center_z)),
            "quat": _vec_str(mesh_quat),
            "material": "workpiece_metal",
            "group": "0",
            "contype": "0",
            "conaffinity": "0",
        },
    )
    all_names.append("workpiece_mesh")
    roi_names.append("workpiece_mesh")
    class_names["workpiece_obj"].append("workpiece_mesh")
    return all_names, roi_names, class_names


def _add_lights(
    worldbody: ET.Element,
    lighting: LightingConfig,
    target: np.ndarray,
) -> None:
    azimuth = math.radians(lighting.azimuth_deg)
    elevation = math.radians(lighting.elevation_deg)
    to_light = np.array(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ]
    )
    ray_dir = -to_light
    key_pos = target + to_light * lighting.distance_m
    diffuse = _scaled_color(lighting.color, lighting.intensity)
    specular = _scaled_color(lighting.color, lighting.specular_intensity)

    if lighting.kind == "directional":
        ET.SubElement(
            worldbody,
            "light",
            {
                "name": "glare_key",
                "directional": "true",
                "dir": _vec_str(ray_dir),
                "diffuse": diffuse,
                "specular": specular,
                "castshadow": "false",
            },
        )
    else:
        ET.SubElement(
            worldbody,
            "light",
            {
                "name": "glare_key",
                "type": "spot",
                "pos": _vec_str(key_pos),
                "dir": _vec_str(ray_dir),
                "diffuse": diffuse,
                "specular": specular,
                "cutoff": f"{lighting.spot_cutoff_deg:g}",
                "exponent": f"{lighting.spot_exponent:g}",
                "attenuation": "0.5 0.01 0.0005",
                "castshadow": "false",
            },
        )

    # Gentle fixed fill and headlight make the dark IC bodies readable without
    # creating a second strong specular highlight on the pads.
    if lighting.fill_intensity > 0.0:
        ET.SubElement(
            worldbody,
            "light",
            {
                "name": "fill_light",
                "directional": "true",
                "dir": "0.45 0.35 -0.82",
                "diffuse": _scaled_color((0.8, 0.88, 1.0), lighting.fill_intensity),
                "specular": _scaled_color((0.8, 0.88, 1.0), 0.0),
                "castshadow": "false",
            },
        )


def apply_lighting_to_model(
    model: mujoco.MjModel,
    lighting: LightingConfig,
    target: np.ndarray,
) -> None:
    """Mutate an existing compiled ``glare_key`` light for per-view lighting."""
    light_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "glare_key")
    if light_id < 0:
        raise ValueError("Model is missing required light 'glare_key'")

    azimuth = math.radians(lighting.azimuth_deg)
    elevation = math.radians(lighting.elevation_deg)
    to_light = np.array(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ],
        dtype=np.float64,
    )
    ray_dir = -to_light
    target_array = np.asarray(target, dtype=np.float64)
    key_pos = target_array + to_light * lighting.distance_m

    model.light_diffuse[light_id] = np.asarray(lighting.color) * lighting.intensity
    model.light_specular[light_id] = np.asarray(lighting.color) * lighting.specular_intensity
    model.light_dir[light_id] = ray_dir
    if lighting.kind == "directional":
        model.light_type[light_id] = int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    else:
        model.light_type[light_id] = int(mujoco.mjtLightType.mjLIGHT_SPOT)
        model.light_pos[light_id] = key_pos
        model.light_cutoff[light_id] = lighting.spot_cutoff_deg
        model.light_exponent[light_id] = lighting.spot_exponent
        model.light_attenuation[light_id] = np.array([0.5, 0.01, 0.0005])


def _make_scene_xml(
    ur5e_dir: Path,
    lighting: LightingConfig,
    workpiece: WorkpieceConfig,
    *,
    defect_specs: tuple[_DefectGeomSpec, ...],
    external_mesh: NormalizedMesh | None,
) -> _BuiltXml:
    ur5e_xml_path = ur5e_dir / "ur5e.xml"
    if not ur5e_xml_path.is_file():
        raise FileNotFoundError(
            f"UR5e asset not found at {ur5e_xml_path}; run `uv run python scripts/fetch_assets.py`"
        )

    tree = ET.parse(ur5e_xml_path)
    root = tree.getroot()

    compiler = root.find("compiler")
    if compiler is None:
        compiler = ET.SubElement(root, "compiler")
    compiler.set("angle", "radian")
    compiler.set("meshdir", str((ur5e_dir / "assets").resolve()))

    # Render buffer must accommodate the 512x512 wrist camera.
    visual = root.find("visual")
    if visual is None:
        visual = ET.Element("visual")
        insert_at = 1 if len(root) > 0 else 0
        root.insert(insert_at, visual)
    ET.SubElement(visual, "global", {"offwidth": "1024", "offheight": "1024", "fovy": "45"})
    ET.SubElement(
        visual,
        "headlight",
        {
            "ambient": _vec_str(
                (lighting.headlight_ambient, lighting.headlight_ambient, lighting.headlight_ambient)
            ),
            "diffuse": _vec_str(
                (lighting.headlight_diffuse, lighting.headlight_diffuse, lighting.headlight_diffuse)
            ),
            "specular": "0 0 0",
        },
    )

    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")

    materials: list[
        tuple[str, tuple[float, float, float, float], float, float, float, float, float]
    ] = [
        ("workbench", (0.24, 0.26, 0.29, 1.0), 0.35, 0.25, 0.08, 0.25, 0.55),
        ("pedestal", (0.10, 0.11, 0.13, 1.0), 0.45, 0.35, 0.10, 0.55, 0.40),
        ("fixture", (0.045, 0.05, 0.06, 1.0), 0.55, 0.55, 0.18, 0.80, 0.30),
        ("pcb_green", (0.012, 0.16, 0.070, 1.0), 0.55, 0.78, 0.28, 0.12, 0.26),
        (
            "copper",
            (0.86, 0.40, 0.12, 1.0),
            workpiece.copper_specular,
            workpiece.copper_shininess,
            0.62,
            0.96,
            0.20,
        ),
        (
            "solder",
            (0.88, 0.91, 0.95, 1.0),
            workpiece.solder_specular,
            workpiece.solder_shininess,
            0.82,
            1.0,
            0.10,
        ),
        ("lead", (0.77, 0.80, 0.84, 1.0), 1.0, 1.0, 0.65, 0.95, 0.16),
        ("ic_black", (0.018, 0.020, 0.024, 1.0), 0.35, 0.45, 0.08, 0.05, 0.48),
    ]
    if external_mesh is not None:
        materials.append(
            (
                "workpiece_metal",
                workpiece.rgba,
                workpiece.specular,
                workpiece.shininess,
                workpiece.reflectance,
                workpiece.metallic,
                workpiece.roughness,
            )
        )
    for name, rgba, specular, shininess, reflectance, metallic, roughness in materials:
        _add_material(
            asset,
            name=name,
            rgba=rgba,
            specular=specular,
            shininess=shininess,
            reflectance=reflectance,
            metallic=metallic,
            roughness=roughness,
        )
    if external_mesh is not None:
        ET.SubElement(
            asset,
            "mesh",
            {
                "name": "workpiece_mesh_asset",
                "file": str(external_mesh.path.resolve()),
            },
        )

    worldbody = root.find("worldbody")
    if worldbody is None:
        raise RuntimeError("UR5e XML has no worldbody")

    # Workbench top is z = 0; robot base remains at the UR5e origin (z = 0 local)
    # and is raised onto the pedestal at (0, 0, PEDESTAL_HEIGHT).
    base_body = worldbody.find("body[@name='base']")
    if base_body is None:
        raise RuntimeError("UR5e XML has no base body")
    base_body.set("pos", _vec_str((0.0, 0.0, PEDESTAL_HEIGHT)))

    _add_box(
        worldbody,
        name="table_visual",
        pos=(0.35, 0.0, -0.04),
        size=(0.85, 0.65, 0.04),
        material="workbench",
        group=0,
    )
    _add_box(
        worldbody,
        name="table_col",
        pos=(0.35, 0.0, -0.04),
        size=(0.85, 0.65, 0.04),
        rgba=(0.0, 0.0, 0.0, 0.0),
        group=3,
        contype=1,
        conaffinity=1,
        extra={"friction": "0.8 0.005 0.0001"},
    )
    _add_box(
        worldbody,
        name="pedestal_visual",
        pos=(0.0, 0.0, PEDESTAL_HEIGHT / 2.0),
        size=(0.13, 0.13, PEDESTAL_HEIGHT / 2.0),
        material="pedestal",
        group=0,
    )
    _add_box(
        worldbody,
        name="pedestal_col",
        pos=(0.0, 0.0, PEDESTAL_HEIGHT / 2.0),
        size=(0.13, 0.13, PEDESTAL_HEIGHT / 2.0),
        rgba=(0.0, 0.0, 0.0, 0.0),
        group=3,
        contype=1,
        conaffinity=1,
    )

    body = _workpiece_body(worldbody, workpiece)
    if external_mesh is None:
        _, roi_names, class_names = _add_pcb_geometry(body, defect_specs)
        local_roi = (0.0, 0.0, PCB_TOP_Z + 0.002)
        hull_pos = (0.0, 0.0, 0.049)
        hull_size = (0.096, 0.076, 0.049)
    else:
        _, roi_names, class_names = _add_external_geometry(body, workpiece, external_mesh)
        extent_x, extent_y, extent_z = external_mesh.extents_m
        local_roi = (0.0, 0.0, FIXTURE_TOP_Z + extent_z / 2.0)
        hull_half_x = max(0.096, extent_x / 2.0 + 0.004)
        hull_half_y = max(0.076, extent_y / 2.0 + 0.004)
        hull_half_z = (FIXTURE_TOP_Z + extent_z + 0.003) / 2.0
        hull_pos = (0.0, 0.0, hull_half_z)
        hull_size = (hull_half_x, hull_half_y, hull_half_z)

    # A single conservative collision proxy encloses fixture, workpiece, and components.
    _add_box(
        body,
        name="workpiece_hull",
        pos=hull_pos,
        size=hull_size,
        rgba=(1.0, 0.2, 0.0, 0.0),
        group=3,
        contype=1,
        conaffinity=1,
    )

    roi_centroid = _world_roi_centroid(local_roi, workpiece)
    _add_lights(worldbody, lighting, roi_centroid)

    # Attach the camera frame and optical camera to the UR5e wrist body.
    wrist_body = worldbody.find(".//body[@name='wrist_3_link']")
    if wrist_body is None:
        raise RuntimeError("UR5e XML has no wrist_3_link body")
    # Local -Z points out along wrist_3_link +Y (away from the arm), with
    # camera +Y as image-up. This keeps the wrist body behind the optical frame.
    optical_quat = "0.7071067811865476 0.7071067811865476 0 0"
    ET.SubElement(
        wrist_body,
        "site",
        {
            "name": CAMERA_SITE_NAME,
            "pos": "0 0.1 0",
            "quat": optical_quat,
            "size": "0.005",
            "rgba": "1 0 0 0.5",
            "group": "4",
        },
    )
    ET.SubElement(
        wrist_body,
        "camera",
        {
            "name": WRIST_CAMERA_NAME,
            "pos": "0 0.1 0",
            "quat": optical_quat,
            "fovy": f"{CAMERA_FOVY_DEG:g}",
            "mode": "fixed",
        },
    )

    keyframe = root.find("keyframe")
    if keyframe is not None:
        home_key = keyframe.find("key[@name='home']")
        if home_key is not None:
            home_key.set("qpos", _vec_str(SCENE_HOME_QPOS))
            home_key.set("ctrl", _vec_str(SCENE_HOME_QPOS))

    xml = ET.tostring(root, encoding="unicode")
    class_geom_names = {
        class_name: tuple(names) for class_name, names in class_names.items() if names
    }
    return _BuiltXml(
        xml=xml,
        roi_centroid=roi_centroid,
        roi_geom_names=tuple(roi_names),
        class_geom_names=class_geom_names,
    )


def build_scene(
    *,
    ur5e_dir: Path | None = None,
    defects: DefectConfig | None = None,
    workpiece: WorkpieceConfig | None = None,
    lighting: LightingConfig | None = None,
    mesh_cache_dir: Path | None = None,
    execute_mjcf: bool = False,
) -> InspectionScene:
    """Compose and compile the inspection-cell scene with ``MjSpec``."""
    if defects is not None and workpiece is not None:
        raise ValueError("Pass either legacy defects or a workpiece configuration, not both")

    resolved_ur5e_dir = (ur5e_dir or default_ur5e_asset_dir()).expanduser().resolve()
    light_config = lighting or LightingConfig()

    if workpiece is None:
        defect_config = defects or DefectConfig()
        workpiece_config = WorkpieceConfig()
        defect_specs = _legacy_defect_specs(defect_config)
    else:
        defect_config = _legacy_defect_config(workpiece)
        workpiece_config = workpiece
        defect_specs = _workpiece_defect_specs(workpiece)

    external_mesh: NormalizedMesh | None = None
    if workpiece_config.kind == "external_obj":
        cache_dir = (mesh_cache_dir or default_mesh_cache_dir()).expanduser()
        external_mesh = prepare_external_mesh(workpiece_config, cache_dir)

    built = _make_scene_xml(
        resolved_ur5e_dir,
        light_config,
        workpiece_config,
        defect_specs=defect_specs,
        external_mesh=external_mesh,
    )
    spec = mujoco.MjSpec.from_string(built.xml)
    model = spec.compile()
    if execute_mjcf:
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

    segmentation_classes: dict[str, tuple[int, ...]] = {}
    for class_name, geom_names in built.class_geom_names.items():
        geom_ids: list[int] = []
        for geom_name in geom_names:
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
            if geom_id < 0:
                raise RuntimeError(
                    f"Expected segmentation geom {geom_name!r} for class {class_name!r}"
                )
            geom_ids.append(geom_id)
        segmentation_classes[class_name] = tuple(geom_ids)
    defect_geom_ids = {
        class_name: segmentation_classes[class_name]
        for class_name in _DEFECT_CLASS_BY_TYPE.values()
        if class_name in segmentation_classes
    }

    return InspectionScene(
        model=model,
        xml=built.xml,
        roi_centroid=built.roi_centroid,
        roi_geom_names=built.roi_geom_names,
        ur5e_dir=resolved_ur5e_dir,
        defects=defect_config,
        lighting=light_config,
        workpiece=workpiece_config,
        segmentation_classes=segmentation_classes,
        defect_geom_ids=defect_geom_ids,
    )
