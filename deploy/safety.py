"""Phase 4B: Deterministic safety watchdog and coordinate-frame guard for LiteWing.

Sits between any velocity source (keyboard calibration teleop or 6 Hz VLA client)
and the LiteWing CRTP/UDP link. Pure Python + NumPy (zero hardware dependencies)
so all safety invariants are unit-tested before spinning a single propeller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import yaml


class WatchdogState(str, Enum):
    OK = "OK"
    HOVER_TIMEOUT = "HOVER_TIMEOUT"
    AUTO_LAND = "AUTO_LAND"
    KILLED = "KILLED"


@dataclass
class SafetyConfig:
    max_vx_ms: float = 0.20
    max_vy_ms: float = 0.20
    max_vz_ms: float = 0.15
    max_vyaw_rad_s: float = 0.35
    yaw_locked: bool = True
    min_z_m: float = 0.20
    max_z_m: float = 1.00
    default_hover_z_m: float = 0.40
    inference_timeout_s: float = 0.25
    max_consecutive_misses: int = 3
    auto_land_descent_ms: float = 0.15
    min_preflight_battery_v: float = 3.70
    warn_battery_v: float = 3.35
    critical_battery_v: float = 3.05
    critical_battery_hold_s: float = 1.5
    firmware_rp_limit_deg: float = 12.0
    firmware_xy_vel_max_ms: float = 0.30
    firmware_z_vel_max_ms: float = 0.30
    firmware_vel_xy_ki: float = 1.5
    firmware_thrust_base: int | None = 43000


@dataclass
class CalibrationConfig:
    body_vx_from_vla_vy: float = 1.0
    body_vy_from_vla_vx: float = -1.0
    body_vz_from_vla_vz: float = 1.0
    body_vyaw_from_vla_vyaw: float = 1.0
    scale_vx: float = 1.0
    scale_vy: float = 1.0
    scale_vz: float = 1.0
    trim_body_vx_ms: float = 0.0
    trim_body_vy_ms: float = 0.0
    imu_roll_offset_deg: float = 0.0
    imu_pitch_offset_deg: float = 0.0
    tof_ground_offset_m: float = 0.0
    flow_verified: bool = False


@dataclass
class SafeBodyCommand:
    """Velocity/hover command in LiteWing Crazyflie body frame (+X fwd, +Y left, +Z up)."""

    vx_ms: float
    vy_ms: float
    vz_ms: float
    yawrate_deg_s: float
    target_z_m: float
    state: WatchdogState
    reason: str = ""


def load_litewing_config(
    path: str | Path = "configs/litewing_calibration.yaml",
) -> tuple[dict[str, Any], SafetyConfig, CalibrationConfig]:
    """Load connection, safety, and calibration sections from YAML."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    conn = raw.get("connection", {})
    s = raw.get("safety", {})
    c = raw.get("calibration", {})
    signs = c.get("axis_signs", {})
    scales = c.get("velocity_scale", {})
    trim = c.get("hover_trim_ms", {})
    imu = c.get("imu_level_offset_deg", {})

    safety = SafetyConfig(
        max_vx_ms=float(s.get("max_vx_ms", 0.20)),
        max_vy_ms=float(s.get("max_vy_ms", 0.20)),
        max_vz_ms=float(s.get("max_vz_ms", 0.15)),
        max_vyaw_rad_s=float(s.get("max_vyaw_rad_s", 0.35)),
        yaw_locked=bool(s.get("yaw_locked", True)),
        min_z_m=float(s.get("min_z_m", 0.20)),
        max_z_m=float(s.get("max_z_m", 1.00)),
        default_hover_z_m=float(s.get("default_hover_z_m", 0.40)),
        inference_timeout_s=float(s.get("inference_timeout_s", 0.25)),
        max_consecutive_misses=int(s.get("max_consecutive_misses", 3)),
        auto_land_descent_ms=float(s.get("auto_land_descent_ms", 0.15)),
        min_preflight_battery_v=float(s.get("min_preflight_battery_v", 3.70)),
        warn_battery_v=float(s.get("warn_battery_v", 3.35)),
        critical_battery_v=float(s.get("critical_battery_v", 3.05)),
        critical_battery_hold_s=float(s.get("critical_battery_hold_s", 1.5)),
        firmware_rp_limit_deg=float(s.get("firmware_rp_limit_deg", 12.0)),
        firmware_xy_vel_max_ms=float(s.get("firmware_xy_vel_max_ms", 0.30)),
        firmware_z_vel_max_ms=float(s.get("firmware_z_vel_max_ms", 0.30)),
        firmware_vel_xy_ki=float(s.get("firmware_vel_xy_ki", 1.5)),
        firmware_thrust_base=(
            int(s["firmware_thrust_base"]) if s.get("firmware_thrust_base") is not None else None
        ),
    )
    cal = CalibrationConfig(
        body_vx_from_vla_vy=float(signs.get("body_vx_from_vla_vy", 1.0)),
        body_vy_from_vla_vx=float(signs.get("body_vy_from_vla_vx", -1.0)),
        body_vz_from_vla_vz=float(signs.get("body_vz_from_vla_vz", 1.0)),
        body_vyaw_from_vla_vyaw=float(signs.get("body_vyaw_from_vla_vyaw", 1.0)),
        scale_vx=float(scales.get("vx", 1.0)),
        scale_vy=float(scales.get("vy", 1.0)),
        scale_vz=float(scales.get("vz", 1.0)),
        trim_body_vx_ms=float(trim.get("body_vx", 0.0)),
        trim_body_vy_ms=float(trim.get("body_vy", 0.0)),
        imu_roll_offset_deg=float(imu.get("roll", 0.0)),
        imu_pitch_offset_deg=float(imu.get("pitch", 0.0)),
        tof_ground_offset_m=float(c.get("tof_ground_offset_m", 0.0)),
        flow_verified=bool(c.get("flow_verified", False)),
    )
    return conn, safety, cal


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _all_finite(*vals: float) -> bool:
    return all(math.isfinite(v) for v in vals)


def vla_to_body_velocity(
    vla_vx: float,
    vla_vy: float,
    vla_vz: float,
    vla_vyaw_rad_s: float,
    cal: CalibrationConfig,
) -> tuple[float, float, float, float]:
    """Convert VLA camera-world velocity (+X right, +Y away, +Z up) to LiteWing body frame."""
    body_vx = cal.body_vx_from_vla_vy * vla_vy * cal.scale_vy + cal.trim_body_vx_ms
    body_vy = cal.body_vy_from_vla_vx * vla_vx * cal.scale_vx + cal.trim_body_vy_ms
    body_vz = cal.body_vz_from_vla_vz * vla_vz * cal.scale_vz
    body_vyaw_rad_s = cal.body_vyaw_from_vla_vyaw * vla_vyaw_rad_s
    return body_vx, body_vy, body_vz, body_vyaw_rad_s


class SafetyWatchdog:
    """Stateful deterministic failsafe guard for LiteWing flight."""

    def __init__(self, safety: SafetyConfig, cal: CalibrationConfig) -> None:
        self.safety = safety
        self.cal = cal
        self._killed = False
        self._kill_reason = ""
        self._auto_land = False
        self._auto_land_reason = ""
        self._consecutive_misses = 0
        self._low_vbat_accum_s = 0.0
        self._target_z_m = _clamp(
            safety.default_hover_z_m, safety.min_z_m, safety.max_z_m
        )

    @property
    def is_killed(self) -> bool:
        return self._killed

    @property
    def is_auto_landing(self) -> bool:
        return self._auto_land

    @property
    def target_z_m(self) -> float:
        return self._target_z_m

    def set_target_z(self, z_m: float) -> None:
        self._target_z_m = _clamp(z_m, self.safety.min_z_m, self.safety.max_z_m)

    def trigger_kill(self, reason: str = "Manual emergency stop") -> None:
        """Latched immediate motor-stop kill switch."""
        self._killed = True
        self._kill_reason = reason

    def trigger_auto_land(self, reason: str) -> None:
        """Latch controlled descent to floor."""
        if not self._auto_land:
            self._auto_land = True
            self._auto_land_reason = reason

    def check_preflight_battery(self, vbat: float) -> tuple[bool, str]:
        if not math.isfinite(vbat) or vbat <= 0.0:
            return False, f"Invalid battery voltage reading: {vbat}"
        if vbat < self.safety.min_preflight_battery_v:
            return (
                False,
                f"Battery {vbat:.2f}V is below preflight minimum "
                f"{self.safety.min_preflight_battery_v:.2f}V — charge before flight.",
            )
        return True, f"Battery OK ({vbat:.2f}V)"

    def update_battery(self, vbat: float, dt_s: float = 0.033) -> str | None:
        """Check in-flight battery with sag debounce; latches auto-land only on sustained critical sag."""
        if not math.isfinite(vbat) or vbat <= 0.0:
            return None
        if vbat < self.safety.critical_battery_v:
            self._low_vbat_accum_s += max(dt_s, 0.0)
            if self._low_vbat_accum_s >= self.safety.critical_battery_hold_s:
                self.trigger_auto_land(
                    f"Sustained critical battery {vbat:.2f}V < {self.safety.critical_battery_v:.2f}V "
                    f"for {self._low_vbat_accum_s:.1f}s"
                )
                return self._auto_land_reason
            return f"Battery sag: {vbat:.2f}V ({self._low_vbat_accum_s:.1f}s)"
        self._low_vbat_accum_s = 0.0
        if vbat < self.safety.warn_battery_v:
            return f"Low battery warning: {vbat:.2f}V"
        return None

    def guard_body_command(
        self,
        body_vx: float,
        body_vy: float,
        body_vz: float,
        body_vyaw_rad_s: float,
        dt_s: float,
        cmd_age_s: float = 0.0,
        current_z_m: float | None = None,
    ) -> SafeBodyCommand:
        """Apply kill-switch, timeout, NaN guard, velocity clamps, and Z geofence."""
        if self._killed:
            return SafeBodyCommand(
                vx_ms=0.0,
                vy_ms=0.0,
                vz_ms=0.0,
                yawrate_deg_s=0.0,
                target_z_m=0.0,
                state=WatchdogState.KILLED,
                reason=self._kill_reason,
            )

        if self._auto_land:
            safe_dt = dt_s if math.isfinite(dt_s) else 0.0
            self._target_z_m = max(
                0.0, self._target_z_m - self.safety.auto_land_descent_ms * max(safe_dt, 0.0)
            )
            return SafeBodyCommand(
                vx_ms=0.0,
                vy_ms=0.0,
                vz_ms=-self.safety.auto_land_descent_ms,
                yawrate_deg_s=0.0,
                target_z_m=self._target_z_m,
                state=WatchdogState.AUTO_LAND,
                reason=self._auto_land_reason,
            )

        # NaN / Inf guard
        if not _all_finite(body_vx, body_vy, body_vz, body_vyaw_rad_s, dt_s, cmd_age_s):
            self._consecutive_misses += 1
            if self._consecutive_misses >= self.safety.max_consecutive_misses:
                self.trigger_auto_land("Repeated NaN/Inf commands")
                return self.guard_body_command(0.0, 0.0, 0.0, 0.0, dt_s, 0.0, current_z_m)
            return SafeBodyCommand(
                vx_ms=0.0,
                vy_ms=0.0,
                vz_ms=0.0,
                yawrate_deg_s=0.0,
                target_z_m=self._target_z_m,
                state=WatchdogState.HOVER_TIMEOUT,
                reason="Dropped non-finite command -> hover",
            )

        # Inference / command freshness watchdog
        if cmd_age_s > self.safety.inference_timeout_s:
            self._consecutive_misses += 1
            if self._consecutive_misses >= self.safety.max_consecutive_misses:
                self.trigger_auto_land(
                    f"Command timeout ({cmd_age_s * 1000:.0f} ms) x{self._consecutive_misses}"
                )
                return self.guard_body_command(0.0, 0.0, 0.0, 0.0, dt_s, 0.0, current_z_m)
            return SafeBodyCommand(
                vx_ms=0.0,
                vy_ms=0.0,
                vz_ms=0.0,
                yawrate_deg_s=0.0,
                target_z_m=self._target_z_m,
                state=WatchdogState.HOVER_TIMEOUT,
                reason=f"Command stale ({cmd_age_s * 1000:.0f} ms) -> hover",
            )

        self._consecutive_misses = 0

        # Velocity clamps (in LiteWing body frame)
        clamped_vx = _clamp(body_vx, -self.safety.max_vx_ms, self.safety.max_vx_ms)
        clamped_vy = _clamp(body_vy, -self.safety.max_vy_ms, self.safety.max_vy_ms)
        clamped_vz = _clamp(body_vz, -self.safety.max_vz_ms, self.safety.max_vz_ms)
        if self.safety.yaw_locked:
            clamped_vyaw_rad_s = 0.0
        else:
            clamped_vyaw_rad_s = _clamp(
                body_vyaw_rad_s, -self.safety.max_vyaw_rad_s, self.safety.max_vyaw_rad_s
            )

        # Integrate target hover height for send_hover_setpoint() within altitude geofence
        next_z = self._target_z_m + clamped_vz * max(dt_s, 0.0)
        if current_z_m is not None and math.isfinite(current_z_m):
            if current_z_m >= self.safety.max_z_m and clamped_vz > 0.0:
                clamped_vz = 0.0
                next_z = min(next_z, self.safety.max_z_m)
            elif current_z_m <= self.safety.min_z_m and clamped_vz < 0.0:
                clamped_vz = 0.0
                next_z = max(next_z, self.safety.min_z_m)
        self._target_z_m = _clamp(next_z, self.safety.min_z_m, self.safety.max_z_m)

        return SafeBodyCommand(
            vx_ms=clamped_vx,
            vy_ms=clamped_vy,
            vz_ms=clamped_vz,
            yawrate_deg_s=math.degrees(clamped_vyaw_rad_s),
            target_z_m=self._target_z_m,
            state=WatchdogState.OK,
        )

    def guard_vla_command(
        self,
        vla_vx: float,
        vla_vy: float,
        vla_vz: float,
        vla_vyaw_rad_s: float,
        dt_s: float,
        cmd_age_s: float = 0.0,
        current_z_m: float | None = None,
    ) -> SafeBodyCommand:
        """Transform VLA camera-world velocity to LiteWing body frame and apply all safety guards."""
        if not _all_finite(vla_vx, vla_vy, vla_vz, vla_vyaw_rad_s):
            return self.guard_body_command(
                float("nan"), 0.0, 0.0, 0.0, dt_s, cmd_age_s, current_z_m
            )
        b_vx, b_vy, b_vz, b_vyaw = vla_to_body_velocity(
            vla_vx, vla_vy, vla_vz, vla_vyaw_rad_s, self.cal
        )
        return self.guard_body_command(
            b_vx, b_vy, b_vz, b_vyaw, dt_s, cmd_age_s, current_z_m
        )
