"""Single-process MuJoCo EGL renderer and ROI specular-glare metric.

All rendering runs in the calling process through one ``mujoco.Renderer`` using
``MUJOCO_GL=egl``; no multiprocessing or worker pools are created.
"""

from __future__ import annotations

from collections.abc import Sequence

import mujoco
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, field_validator

from sim2edge.sim.scene import WRIST_CAMERA_NAME

GLARE_SATURATION_THRESHOLD = 245


class RenderObservation(BaseModel):
    """One wrist-camera frame plus its ROI glare measurement."""

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    frame: NDArray[np.uint8]
    glare_ratio: float = Field(ge=0.0, le=1.0)
    roi_pixels: int = Field(ge=0)

    @field_validator("frame")
    @classmethod
    def _validate_frame(cls, frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be an HxWx3 uint8 RGB array")
        return frame


class InspectionRenderer:
    """Deterministic 512x512 wrist-camera renderer with saturation glare ratio."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        camera_name: str = WRIST_CAMERA_NAME,
        width: int = 512,
        height: int = 512,
        roi_geom_names: Sequence[str] | None = None,
        saturation_threshold: int = GLARE_SATURATION_THRESHOLD,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        if not 0 <= saturation_threshold <= 255:
            raise ValueError("saturation_threshold must be in [0, 255]")

        self.model = model
        self.camera_name = camera_name
        self.width = width
        self.height = height
        self.saturation_threshold = saturation_threshold
        self._closed = False
        self._data = mujoco.MjData(model)

        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name) < 0:
            raise ValueError(f"Model is missing camera {camera_name!r}")
        self._roi_geom_ids = self._resolve_roi_geom_ids(model, roi_geom_names)
        if not self._roi_geom_ids:
            raise ValueError("No ROI geoms resolved for glare measurement")

        self._renderer = mujoco.Renderer(model, height=height, width=width)

    @staticmethod
    def _resolve_roi_geom_ids(
        model: mujoco.MjModel,
        roi_geom_names: Sequence[str] | None,
    ) -> tuple[int, ...]:
        if roi_geom_names is None:
            names = [
                model.geom(i).name
                for i in range(model.ngeom)
                if model.geom(i).name.startswith(("pcb_", "defect_"))
            ]
        else:
            names = list(roi_geom_names)

        ids: list[int] = []
        for name in names:
            geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom_id < 0:
                raise ValueError(f"ROI geom {name!r} does not exist in the model")
            ids.append(geom_id)
        return tuple(sorted(set(ids)))

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("InspectionRenderer has been closed")

    def _set_qpos(self, qpos: NDArray[np.float64] | Sequence[float]) -> None:
        values = np.asarray(qpos, dtype=np.float64)
        if values.shape != (self.model.nq,):
            raise ValueError(
                f"qpos must have shape ({self.model.nq},), got {values.shape}"
            )
        if not np.all(np.isfinite(values)):
            raise ValueError("qpos contains non-finite values")
        self._data.qpos[:] = values
        mujoco.mj_forward(self.model, self._data)

    def _render_current(self, *, segmentation: bool) -> NDArray[np.uint8] | NDArray[np.int32]:
        if segmentation:
            self._renderer.enable_segmentation_rendering()
        else:
            self._renderer.disable_segmentation_rendering()
        self._renderer.update_scene(self._data, camera=self.camera_name)
        image = self._renderer.render()
        if segmentation:
            self._renderer.disable_segmentation_rendering()
        return image

    def capture(self, qpos: NDArray[np.float64] | Sequence[float]) -> RenderObservation:
        """Render RGB plus ROI specular-saturation fraction for ``qpos``."""
        self._ensure_open()
        self._set_qpos(qpos)

        rgb = np.ascontiguousarray(self._render_current(segmentation=False), dtype=np.uint8)
        segmentation = np.asarray(self._render_current(segmentation=True))

        is_geom = segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        roi_mask = is_geom & np.isin(segmentation[..., 0], self._roi_geom_ids)
        roi_pixels = int(np.count_nonzero(roi_mask))

        if roi_pixels == 0:
            glare_ratio = 0.0
        else:
            saturated = np.all(rgb >= self.saturation_threshold, axis=-1)
            glare_ratio = float(np.count_nonzero(saturated & roi_mask) / roi_pixels)
            glare_ratio = min(1.0, max(0.0, glare_ratio))

        return RenderObservation(
            frame=rgb,
            glare_ratio=glare_ratio,
            roi_pixels=roi_pixels,
        )

    def render(self, qpos: NDArray[np.float64] | Sequence[float]) -> NDArray[np.uint8]:
        """Render a 512x512 uint8 RGB frame from the wrist camera."""
        return self.capture(qpos).frame

    def glare_ratio(self, qpos: NDArray[np.float64] | Sequence[float]) -> float:
        """Return only the ROI specular-saturation glare ratio ``g_t``."""
        return self.capture(qpos).glare_ratio

    def close(self) -> None:
        """Release the EGL/MuJoCo render context; safe to call repeatedly."""
        if not self._closed:
            self._renderer.close()
            self._closed = True

    def __enter__(self) -> InspectionRenderer:
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        del exc_type, exc_value, traceback
        self.close()
