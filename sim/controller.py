"""240 Hz cascaded geometric SO(3) velocity controller for Crazyflie 2 in MuJoCo.

Mimics the onboard inner-loop flight controller (Crazyflie / LiteWing + Flow deck):
accepts world/camera-frame velocity commands [vx, vy, vz, vyaw] and outputs
[body_thrust, x_moment, y_moment, z_moment] actuator commands.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

GRAVITY = 9.81


@dataclass
class ControllerGains:
    kp_vel_xy: float = 3.2
    kp_vel_z: float = 8.0
    ki_vel_z: float = 14.0
    max_tilt_rad: float = 0.35
    kp_att_rp: float = 0.0040
    kd_att_rp: float = 0.00058
    kp_att_yaw: float = 0.0020
    kd_att_yaw: float = 0.00040
    min_thrust_n: float = 0.05
    max_thrust_n: float = 0.35
    gear_rp: float = 0.0012
    gear_yaw: float = 0.0006


class CascadedVelocityController:
    """Geometric SE(3) velocity -> attitude -> body-moment controller."""

    def __init__(
        self,
        cfg: dict[str, Any],
        mass_kg: float = 0.027,
        gain_scale: float = 1.0,
        yaw_drift_rad_s: float = 0.0,
    ) -> None:
        c = cfg["controller"]
        self.yaw_locked = bool(c.get("yaw_locked", True))
        self.mass_kg = float(mass_kg)
        self.yaw_drift_rad_s = float(yaw_drift_rad_s)

        self._base_kp_xy = float(c.get("kp_vel_xy", 3.2))
        self._base_kp_z = float(c.get("kp_vel_z", 8.0))
        self._base_ki_z = float(c.get("ki_vel_z", 14.0))

        self.gains = ControllerGains(
            kp_vel_xy=self._base_kp_xy * gain_scale,
            kp_vel_z=self._base_kp_z * gain_scale,
            ki_vel_z=self._base_ki_z * gain_scale,
            max_tilt_rad=float(c.get("max_tilt_rad", 0.35)),
            min_thrust_n=float(c.get("min_thrust_n", 0.05)),
            max_thrust_n=float(c.get("max_thrust_n", 0.35)),
        )
        self.vz_integral = 0.0
        self.target_yaw = 0.0

    def reset(
        self,
        initial_yaw: float = 0.0,
        mass_kg: float | None = None,
        gain_scale: float | None = None,
        yaw_drift_rad_s: float | None = None,
    ) -> None:
        self.vz_integral = 0.0
        self.target_yaw = float(initial_yaw)
        if mass_kg is not None:
            self.mass_kg = float(mass_kg)
        if gain_scale is not None:
            self.gains.kp_vel_xy = self._base_kp_xy * float(gain_scale)
            self.gains.kp_vel_z = self._base_kp_z * float(gain_scale)
            self.gains.ki_vel_z = self._base_ki_z * float(gain_scale)
        if yaw_drift_rad_s is not None:
            self.yaw_drift_rad_s = float(yaw_drift_rad_s)

    def compute_ctrl(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        vel_cmd: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Compute [body_thrust, x_moment, y_moment, z_moment] from [vx, vy, vz, vyaw]."""
        vx_d, vy_d, vz_d, vyaw_d = (
            float(vel_cmd[0]),
            float(vel_cmd[1]),
            float(vel_cmd[2]),
            float(vel_cmd[3]),
        )

        # Read current world linear velocity, rotation matrix, and body angular velocity
        # via MuJoCo 3.x named access (no raw indexing).
        cf2_body = data.body("cf2")
        rot = cf2_body.xmat.reshape(3, 3)  # body-to-world rotation matrix
        # cvel is [ang_x, ang_y, ang_z, lin_x, lin_y, lin_z] in world-oriented COM frame
        vel_world = cf2_body.cvel[3:6]
        omega_world = cf2_body.cvel[0:3]
        omega_body = rot.T @ omega_world

        # Integrate yaw target
        if self.yaw_locked:
            self.target_yaw += self.yaw_drift_rad_s * dt
            omega_z_des = self.yaw_drift_rad_s
        else:
            self.target_yaw += vyaw_d * dt
            omega_z_des = vyaw_d

        # 1. Outer velocity loop -> desired world acceleration
        vz_err = vz_d - float(vel_world[2])
        self.vz_integral = float(np.clip(self.vz_integral + vz_err * dt, -0.5, 0.5))

        ax_d = self.gains.kp_vel_xy * (vx_d - float(vel_world[0]))
        ay_d = self.gains.kp_vel_xy * (vy_d - float(vel_world[1]))
        az_d = self.gains.kp_vel_z * vz_err + self.gains.ki_vel_z * self.vz_integral

        # Clamp horizontal acceleration so tilt stays within max_tilt_rad
        az_eff = max(GRAVITY + az_d, 2.0)
        max_a_xy = az_eff * float(np.tan(self.gains.max_tilt_rad))
        a_xy_norm = float(np.hypot(ax_d, ay_d))
        if a_xy_norm > max_a_xy and a_xy_norm > 1e-6:
            scale = max_a_xy / a_xy_norm
            ax_d *= scale
            ay_d *= scale

        # 2. Desired force vector & body-Z axis
        f_des = self.mass_kg * np.array([ax_d, ay_d, az_eff], dtype=np.float64)
        f_norm = float(np.linalg.norm(f_des))
        b3_des = f_des / max(f_norm, 1e-6)
        b3_cur = rot[:, 2]
        thrust = float(np.clip(np.dot(f_des, b3_cur), self.gains.min_thrust_n, self.gains.max_thrust_n))

        # 3. Desired rotation matrix R_des from b3_des and target_yaw
        c1_des = np.array([np.cos(self.target_yaw), np.sin(self.target_yaw), 0.0], dtype=np.float64)
        b2_des = np.cross(b3_des, c1_des)
        b2_norm = float(np.linalg.norm(b2_des))
        if b2_norm < 1e-6:
            b2_des = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        else:
            b2_des = b2_des / b2_norm
        b1_des = np.cross(b2_des, b3_des)
        r_des = np.column_stack([b1_des, b2_des, b3_des])

        # 4. SO(3) attitude error e_R = 0.5 * vee(R_des^T R - R^T R_des)
        err_mat = 0.5 * (r_des.T @ rot - rot.T @ r_des)
        e_r = np.array([err_mat[2, 1], err_mat[0, 2], err_mat[1, 0]], dtype=np.float64)
        e_omega = omega_body - np.array([0.0, 0.0, omega_z_des], dtype=np.float64)

        tau_x = -self.gains.kp_att_rp * e_r[0] - self.gains.kd_att_rp * e_omega[0]
        tau_y = -self.gains.kp_att_rp * e_r[1] - self.gains.kd_att_rp * e_omega[1]
        tau_z = -self.gains.kp_att_yaw * e_r[2] - self.gains.kd_att_yaw * e_omega[2]

        ctrl = np.array(
            [
                thrust,
                np.clip(tau_x / self.gains.gear_rp, -1.0, 1.0),
                np.clip(tau_y / self.gains.gear_rp, -1.0, 1.0),
                np.clip(tau_z / self.gains.gear_yaw, -1.0, 1.0),
            ],
            dtype=np.float64,
        )
        return ctrl
