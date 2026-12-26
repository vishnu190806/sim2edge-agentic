"""Procedural UR5e inspection-cell scene with a glossy metallic PCB workpiece.

The scene starts from the pinned MuJoCo Menagerie UR5e MJCF and programmatically
adds a workbench, robot pedestal, fixture, procedural SMT PCB, configurable
visual defects, collision proxies (``table_col``/``workpiece_hull``), wrist camera,
and configurable glare lights before compiling with ``mujoco.MjSpec``.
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

# Workcell geometry in metres. The tabletop is z = 0 and the UR5e base sits on a
# 12 cm pedestal so the wrist has clearance for low-angle inspection views.
TABLE_TOP_Z = 0.0
PEDESTAL_HEIGHT = 0.12
PCB_CENTER_XY = (0.52, 0.0)
PCB_SIZE = (0.16, 0.12, 0.006)
PCB_CENTER_Z = 0.083
PCB_TOP_Z = PCB_CENTER_Z + PCB_SIZE[2] / 2.0
ROI_CENTROID = np.array([PCB_CENTER_XY[0], PCB_CENTER_XY[1], PCB_TOP_Z + 0.002])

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


def default_ur5e_asset_dir() -> Path:
    """Return ``<SIM2EDGE_COLD_DIR>/assets/ur5e`` without creating it."""
    override = os.environ.get("SIM2EDGE_COLD_DIR")
    cold_dir = Path(override).expanduser() if override else Path.home() / ".cache" / "sim2edge_cold"
    return cold_dir / "assets" / "ur5e"


def _vec_str(values: tuple[float, float, float] | list[float] | np.ndarray) -> str:
    return " ".join(f"{float(value):.8g}" for value in values)


def _scaled_color(color: tuple[float, float, float], scale: float) -> str:
    return _vec_str((color[0] * scale, color[1] * scale, color[2] * scale))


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
    ET.SubElement(
        asset,
        "material",
        {
            "name": name,
            "rgba": _vec_str(rgba),
            "specular": f"{specular:g}",
            "shininess": f"{shininess:g}",
            "reflectance": f"{reflectance:g}",
            "metallic": f"{metallic:g}",
            "roughness": f"{roughness:g}",
        },
    )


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


def _add_pcb_geometry(
    worldbody: ET.Element,
    defects: DefectConfig,
) -> tuple[list[str], list[str]]:
    """Add fixture, PCB, SMT parts, and optional defects. Returns (all, roi) names."""
    cx, cy = PCB_CENTER_XY
    all_names: list[str] = []
    roi_names: list[str] = []

    def box(
        name: str,
        pos: tuple[float, float, float],
        size: tuple[float, float, float],
        *,
        material: str,
        roi: bool = True,
        quat: tuple[float, float, float, float] | None = None,
        extra: dict[str, str] | None = None,
    ) -> None:
        _add_box(
            worldbody,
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

    # Anodized fixture pedestal under the board.
    box(
        "fixture_visual",
        (cx, cy, 0.04),
        (0.092, 0.072, 0.04),
        material="fixture",
        roi=False,
    )

    # Solder-mask PCB substrate.
    box(
        "pcb_substrate",
        (cx, cy, PCB_CENTER_Z),
        (PCB_SIZE[0] / 2.0, PCB_SIZE[1] / 2.0, PCB_SIZE[2] / 2.0),
        material="pcb_green",
    )

    # Copper traces on the top surface.
    trace_specs = (
        (cx - 0.045, cy + 0.040, 0.022, 0.0012),
        (cx - 0.040, cy + 0.031, 0.032, 0.0012),
        (cx + 0.020, cy + 0.043, 0.036, 0.0012),
        (cx - 0.048, cy - 0.010, 0.025, 0.0012),
        (cx + 0.035, cy + 0.008, 0.028, 0.0012),
        (cx + 0.043, cy - 0.004, 0.018, 0.0012),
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
    for row, y in enumerate((cy - 0.047, cy - 0.037)):
        for col in range(9):
            x = cx - 0.040 + col * 0.010
            box(
                f"pcb_pad_{pad_index}",
                (x, y, PCB_TOP_Z + 0.00045),
                (0.0030, 0.0020, 0.00035),
                material="solder",
            )
            pad_index += 1
        del row
    for col in range(4):
        box(
            f"pcb_pad_{pad_index}",
            (cx - 0.058 + col * 0.007, cy + 0.045, PCB_TOP_Z + 0.00045),
            (0.0024, 0.0040, 0.00035),
            material="solder",
        )
        pad_index += 1

    # Main IC package and gull-wing leads.
    ic_x, ic_y = cx - 0.015, cy + 0.006
    box(
        "pcb_ic_main",
        (ic_x, ic_y, 0.090),
        (0.021, 0.015, 0.004),
        material="ic_black",
    )
    for side in (-1.0, 1.0):
        for pin in range(6):
            y = ic_y - 0.0125 + pin * 0.005
            box(
                f"pcb_lead_main_{'l' if side < 0 else 'r'}_{pin}",
                (ic_x + side * 0.026, y, 0.0872),
                (0.005, 0.0017, 0.0008),
                material="lead",
            )

    # Secondary IC package with leads.
    ic2_x, ic2_y = cx + 0.040, cy - 0.020
    box(
        "pcb_ic_secondary",
        (ic2_x, ic2_y, 0.0895),
        (0.013, 0.010, 0.0035),
        material="ic_black",
    )
    for side in (-1.0, 1.0):
        for pin in range(4):
            y = ic2_y - 0.0075 + pin * 0.005
            box(
                f"pcb_lead_secondary_{'l' if side < 0 else 'r'}_{pin}",
                (ic2_x + side * 0.016, y, 0.0870),
                (0.0035, 0.0015, 0.0007),
                material="lead",
            )

    # Small cylindrical capacitor cans rendered as short boxes with metallic tops.
    for index, (x, y) in enumerate(((cx - 0.055, cy - 0.012), (cx + 0.015, cy + 0.030))):
        box(
            f"pcb_cap_{index}",
            (x, y, 0.0885),
            (0.0045, 0.0045, 0.0025),
            material="solder",
        )

    if defects.solder_bridge:
        # Bridge across the gap between adjacent pads in the front row.
        box(
            "defect_solder_bridge",
            (cx, cy - 0.047, PCB_TOP_Z + 0.0009),
            (0.0032, 0.0008, 0.0006),
            material="solder",
        )

    if defects.lifted_lead:
        # Raised and rotated lead at the right edge of the main IC.
        box(
            "defect_lifted_lead",
            (ic_x + 0.047, ic_y - 0.0025, 0.0930),
            (0.0070, 0.0017, 0.0006),
            material="lead",
            quat=(math.cos(0.22), 0.0, math.sin(0.22), 0.0),
        )

    if defects.scratch:
        # Exposed-copper scratch across the lower-right solder mask.
        box(
            "defect_scratch",
            (cx + 0.046, cy + 0.030, PCB_TOP_Z + 0.00025),
            (0.018, 0.00045, 0.00018),
            material="copper",
            quat=(math.cos(0.25), 0.0, 0.0, math.sin(0.25)),
        )

    return all_names, roi_names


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


def _make_scene_xml(
    ur5e_dir: Path,
    defects: DefectConfig,
    lighting: LightingConfig,
) -> tuple[str, tuple[str, ...]]:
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

    materials = (
        ("workbench", (0.24, 0.26, 0.29, 1.0), 0.35, 0.25, 0.08, 0.25, 0.55),
        ("pedestal", (0.10, 0.11, 0.13, 1.0), 0.45, 0.35, 0.10, 0.55, 0.40),
        ("fixture", (0.045, 0.05, 0.06, 1.0), 0.55, 0.55, 0.18, 0.80, 0.30),
        ("pcb_green", (0.012, 0.16, 0.070, 1.0), 0.55, 0.78, 0.28, 0.12, 0.26),
        ("copper", (0.86, 0.40, 0.12, 1.0), 1.0, 1.0, 0.62, 0.96, 0.20),
        ("solder", (0.88, 0.91, 0.95, 1.0), 1.0, 1.0, 0.82, 1.0, 0.10),
        ("lead", (0.77, 0.80, 0.84, 1.0), 1.0, 1.0, 0.65, 0.95, 0.16),
        ("ic_black", (0.018, 0.020, 0.024, 1.0), 0.35, 0.45, 0.08, 0.05, 0.48),
    )
    for name, rgba, specular, shininess, reflectance, metallic, roughness in materials:
        if asset.find(f"material[@name='{name}']") is None:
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

    all_roi_names, roi_names = _add_pcb_geometry(worldbody, defects)
    del all_roi_names

    # A single conservative collision proxy encloses fixture, PCB, and components.
    _add_box(
        worldbody,
        name="workpiece_hull",
        pos=(PCB_CENTER_XY[0], PCB_CENTER_XY[1], 0.049),
        size=(0.096, 0.076, 0.049),
        rgba=(1.0, 0.2, 0.0, 0.0),
        group=3,
        contype=1,
        conaffinity=1,
    )

    _add_lights(worldbody, lighting, ROI_CENTROID)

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
    return xml, tuple(roi_names)


def build_scene(
    *,
    ur5e_dir: Path | None = None,
    defects: DefectConfig | None = None,
    lighting: LightingConfig | None = None,
    execute_mjcf: bool = False,
) -> InspectionScene:
    """Compose and compile the inspection-cell scene with ``MjSpec``."""
    resolved_ur5e_dir = (ur5e_dir or default_ur5e_asset_dir()).expanduser().resolve()
    defect_config = defects or DefectConfig()
    light_config = lighting or LightingConfig()

    xml, roi_geom_names = _make_scene_xml(resolved_ur5e_dir, defect_config, light_config)
    spec = mujoco.MjSpec.from_string(xml)
    model = spec.compile()
    if execute_mjcf:
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

    return InspectionScene(
        model=model,
        xml=xml,
        roi_centroid=ROI_CENTROID.copy(),
        roi_geom_names=roi_geom_names,
        ur5e_dir=resolved_ur5e_dir,
        defects=defect_config,
        lighting=light_config,
    )
