"""Headless MuJoCo Crazyflie 2 environment with Kreo Owl Lite camera & DR.

Call configure_mujoco_gl() (or set MUJOCO_GL) before importing mujoco in worker entrypoints.
"""

from __future__ import annotations

import os
from collections import deque
from pathlib import Path
from typing import Any

# Default to egl on headless Linux (works on RunPod NVIDIA GPUs and Mesa EGL).
if "MUJOCO_GL" not in os.environ and "DISPLAY" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import mujoco
import numpy as np
import yaml
from PIL import Image, ImageFilter

from sim.controller import CascadedVelocityController
from sim.scene_builder import (
    SceneLayout,
    apply_layout_and_dr,
    compile_room_model,
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "sim_default.yaml"


def load_sim_config(path: str | Path | None = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class DroneRoomEnv:
    """Fixed-camera Crazyflie 2 MuJoCo environment (6 Hz policy / 30 Hz action / 240 Hz sim)."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        enable_rendering: bool = True,
        seed: int = 0,
    ) -> None:
        self.cfg = cfg if cfg is not None else load_sim_config()
        self.rng = np.random.default_rng(seed)

        self.dt = float(self.cfg["physics"]["dt"])
        self.chunk_size = int(self.cfg["physics"]["chunk_size"])
        self.substeps_per_action = int(self.cfg["physics"]["substeps_per_action"])
        self.cam_name = str(self.cfg["camera"]["name"])
        self.cap_w = int(self.cfg["camera"]["capture_width"])
        self.cap_h = int(self.cfg["camera"]["capture_height"])

        lim = self.cfg["action_limits"]
        self.action_limits = np.array(
            [lim["vx"], lim["vy"], lim["vz"], lim["vyaw"]], dtype=np.float64
        )

        self.model, self.data = compile_room_model(self.cfg)
        self.base_cf2_mass = float(self.model.body("cf2").mass[0])
        self.controller = CascadedVelocityController(self.cfg, mass_kg=self.base_cf2_mass)

        self._renderer: mujoco.Renderer | None = None
        if enable_rendering:
            self._renderer = mujoco.Renderer(self.model, height=self.cap_h, width=self.cap_w)

        self._latency_queue: deque[np.ndarray] = deque()
        self._latency_steps = 0
        self._exposure_scale = 1.0
        self._apply_blur = False
        self.layout: SceneLayout | None = None
        self.step_count = 0
        self.dr_info: dict[str, Any] = {}

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self) -> DroneRoomEnv:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def reset(
        self,
        layout: SceneLayout | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Reset physics, apply layout + DR, and return initial observation dict."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if layout is None:
            layout = SceneLayout(
                drone_start_pos=np.array([0.0, -0.4, 0.50], dtype=np.float64),
                pad_positions={
                    "red": np.array([-0.55, 0.45, 0.0], dtype=np.float64),
                    "blue": np.array([0.55, 0.45, 0.0], dtype=np.float64),
                    "green": np.array([0.0, -0.55, 0.0], dtype=np.float64),
                },
                obstacles=[],
            )
        self.layout = layout

        mujoco.mj_resetData(self.model, self.data)
        self.dr_info = apply_layout_and_dr(
            self.model, self.cfg, layout, self.rng, self.base_cf2_mass
        )

        # Place cf2 at start pose with level attitude (w=1, x=0, y=0, z=0) and zero vel
        # Freejoint is the sole joint on cf2; access via named body/joint API
        cf2_jnt = self.data.joint(self.model.body("cf2").jntadr[0])
        cf2_jnt.qpos[0:3] = layout.drone_start_pos
        cf2_jnt.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        cf2_jnt.qvel[:] = 0.0

        # Dynamics DR for controller & latency
        dr = self.cfg["domain_randomization"]
        dr_enabled = bool(dr.get("enabled", True))
        if dr_enabled:
            gain_scale = float(self.rng.uniform(*dr["pid_gain_scale_range"]))
            yaw_drift = float(self.rng.uniform(*dr["yaw_drift_rad_s_range"]))
            lat_lo, lat_hi = dr["action_latency_steps"]
            self._latency_steps = int(self.rng.integers(lat_lo, lat_hi + 1))
            exp_jit = float(dr["exposure_jitter"])
            self._exposure_scale = float(self.rng.uniform(1.0 - exp_jit, 1.0 + exp_jit))
            self._apply_blur = bool(self.rng.random() < float(dr["blur_prob"]))
        else:
            gain_scale = 1.0
            yaw_drift = 0.0
            self._latency_steps = 0
            self._exposure_scale = 1.0
            self._apply_blur = False

        # Controller uses nominal mass (simulates slight unknown battery mass mismatch!)
        self.controller.reset(
            initial_yaw=0.0,
            mass_kg=self.base_cf2_mass,
            gain_scale=gain_scale,
            yaw_drift_rad_s=yaw_drift,
        )
        self._latency_queue.clear()
        for _ in range(self._latency_steps):
            self._latency_queue.append(np.zeros(4, dtype=np.float64))

        self.dr_info.update(
            {
                "gain_scale": gain_scale,
                "yaw_drift_rad_s": yaw_drift,
                "latency_steps": self._latency_steps,
                "exposure_scale": self._exposure_scale,
                "apply_blur": self._apply_blur,
            }
        )

        # Settle hover thrust briefly so initial frame is steady
        mujoco.mj_forward(self.model, self.data)
        self.step_count = 0
        return self.get_obs()

    def get_state(self) -> dict[str, np.ndarray]:
        """Return ground-truth drone pose and velocity via MuJoCo named access."""
        cf2 = self.data.body("cf2")
        return {
            "pos": cf2.xpos.copy(),
            "vel": cf2.cvel[3:6].copy(),
            "quat": cf2.xquat.copy(),
            "ang_vel": cf2.cvel[0:3].copy(),
        }

    def render_rgb(self) -> np.ndarray | None:
        """Render a (H, W, 3) uint8 RGB frame from the fixed room camera."""
        if self._renderer is None:
            return None
        self._renderer.update_scene(self.data, camera=self.cam_name)
        frame = self._renderer.render().copy()

        # Mild indoor webcam augmentation (exposure / noise / slight blur)
        dr = self.cfg["domain_randomization"]
        if bool(dr.get("enabled", True)):
            if abs(self._exposure_scale - 1.0) > 1e-3:
                frame = np.clip(frame.astype(np.float32) * self._exposure_scale, 0, 255).astype(
                    np.uint8
                )
            noise_std = float(dr.get("noise_std", 0.0))
            if noise_std > 0.0:
                noise = self.rng.normal(0.0, noise_std, size=frame.shape).astype(np.float32)
                frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            if self._apply_blur:
                frame = np.asarray(
                    Image.fromarray(frame).filter(ImageFilter.GaussianBlur(radius=0.6)),
                    dtype=np.uint8,
                )
        return frame

    def get_obs(self) -> dict[str, Any]:
        return {
            "rgb": self.render_rgb(),
            "state": self.get_state(),
            "time_s": float(self.data.time),
            "step": self.step_count,
        }

    def has_collision(self) -> bool:
        """Check whether cf2 collided with an obstacle or wall (floor contact < z_min)."""
        for i in range(self.data.ncon):
            con = self.data.contact[i]
            g1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, con.geom1) or ""
            g2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, con.geom2) or ""
            names = {g1, g2}
            if any(n.startswith("obs_") or n.startswith("wall_") for n in names):
                return True
        return False

    def is_out_of_bounds(self) -> bool:
        pos = self.data.body("cf2").xpos
        a = self.cfg["arena"]
        margin = 0.15  # Slight grace margin outside nominal active zone before hard fail
        return bool(
            pos[0] < a["x_min"] - margin
            or pos[0] > a["x_max"] + margin
            or pos[1] < a["y_min"] - margin
            or pos[1] > a["y_max"] + margin
            or pos[2] < a["z_min"]
            or pos[2] > a["z_max"] + margin
        )

    def apply_velocity_impulse(self, dv: np.ndarray) -> None:
        """Inject a mid-flight velocity perturbation (synthetic DAgger recovery)."""
        cf2_jnt = self.data.joint(self.model.body("cf2").jntadr[0])
        cf2_jnt.qvel[0:3] += np.asarray(dv, dtype=np.float64)

    def step_action_30hz(self, vel_cmd: np.ndarray) -> None:
        """Execute a single 30 Hz velocity command (8 physics substeps @ 240 Hz)."""
        clamped = np.clip(np.asarray(vel_cmd, dtype=np.float64), -self.action_limits, self.action_limits)
        if self._latency_steps > 0:
            self._latency_queue.append(clamped)
            active_cmd = self._latency_queue.popleft()
        else:
            active_cmd = clamped

        for _ in range(self.substeps_per_action):
            ctrl = self.controller.compute_ctrl(self.model, self.data, active_cmd, self.dt)
            self.data.actuator("body_thrust").ctrl[0] = ctrl[0]
            self.data.actuator("x_moment").ctrl[0] = ctrl[1]
            self.data.actuator("y_moment").ctrl[0] = ctrl[2]
            self.data.actuator("z_moment").ctrl[0] = ctrl[3]
            mujoco.mj_step(self.model, self.data)

    def step_chunk(self, chunk: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute a 5-step (5, 4) velocity chunk (exact 6.0 Hz policy step)."""
        chunk_arr = np.asarray(chunk, dtype=np.float64)
        if chunk_arr.shape != (self.chunk_size, 4):
            raise ValueError(f"Expected chunk shape ({self.chunk_size}, 4), got {chunk_arr.shape}")

        collided = False
        oob = False
        for i in range(self.chunk_size):
            self.step_action_30hz(chunk_arr[i])
            if self.has_collision():
                collided = True
            if self.is_out_of_bounds():
                oob = True

        self.step_count += 1
        obs = self.get_obs()
        info = {"collided": collided, "out_of_bounds": oob}
        return obs, info
