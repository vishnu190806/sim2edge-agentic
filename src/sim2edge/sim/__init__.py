"""Simulation, IK, and single-process EGL rendering primitives for System 1."""

from __future__ import annotations

import os

# MuJoCo reads this at import time; force EGL when no explicit backend was given.
os.environ.setdefault("MUJOCO_GL", "egl")
