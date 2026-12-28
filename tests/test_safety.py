"""Unit tests for Phase 4B LiteWing safety watchdog, frame mapping, and ESP UDP checksum."""

from __future__ import annotations

import math

from deploy.litewing_transport import (
    decode_esp_udp_packet,
    encode_esp_udp_packet,
    normalize_udp_uri,
)
from deploy.safety import (
    CalibrationConfig,
    SafetyConfig,
    SafetyWatchdog,
    WatchdogState,
    load_litewing_config,
    vla_to_body_velocity,
)


def test_load_litewing_config() -> None:
    conn, safety, cal = load_litewing_config("configs/litewing_calibration.yaml")
    assert conn["uri"].startswith("udp://")
    assert safety.max_vx_ms <= 0.25
    assert safety.max_vy_ms <= 0.25
    assert cal.body_vx_from_vla_vy == 1.0
    assert cal.body_vy_from_vla_vx == -1.0


def test_vla_to_body_frame_mapping() -> None:
    cal = CalibrationConfig()
    # VLA +X (right in image) -> LiteWing body -Y (right of nose facing away from camera)
    # VLA +Y (away from camera) -> LiteWing body +X (nose forward)
    b_vx, b_vy, b_vz, b_vyaw = vla_to_body_velocity(0.2, 0.3, 0.1, 0.0, cal)
    assert math.isclose(b_vx, 0.3)
    assert math.isclose(b_vy, -0.2)
    assert math.isclose(b_vz, 0.1)
    assert math.isclose(b_vyaw, 0.0)


def test_safety_velocity_clamp_and_yaw_lock() -> None:
    wd = SafetyWatchdog(SafetyConfig(max_vx_ms=0.20, max_vy_ms=0.20, max_vz_ms=0.15, yaw_locked=True), CalibrationConfig())
    cmd = wd.guard_vla_command(0.50, -0.50, 0.40, 0.50, dt_s=1.0 / 30.0)
    assert cmd.state == WatchdogState.OK
    assert math.isclose(cmd.vx_ms, -0.20)
    assert math.isclose(cmd.vy_ms, -0.20)
    assert math.isclose(cmd.vz_ms, 0.15)
    assert cmd.yawrate_deg_s == 0.0


def test_safety_nan_and_timeout_escalate_to_auto_land() -> None:
    wd = SafetyWatchdog(SafetyConfig(inference_timeout_s=0.25, max_consecutive_misses=3), CalibrationConfig())
    c1 = wd.guard_vla_command(float("nan"), 0.0, 0.0, 0.0, dt_s=0.033)
    assert c1.state == WatchdogState.HOVER_TIMEOUT and c1.vx_ms == 0.0
    c2 = wd.guard_vla_command(0.1, 0.1, 0.0, 0.0, dt_s=0.033, cmd_age_s=0.40)
    assert c2.state == WatchdogState.HOVER_TIMEOUT and c2.vx_ms == 0.0
    c3 = wd.guard_vla_command(0.1, 0.1, 0.0, 0.0, dt_s=0.033, cmd_age_s=0.40)
    assert c3.state == WatchdogState.AUTO_LAND and c3.vz_ms < 0.0


def test_kill_switch_is_latched() -> None:
    wd = SafetyWatchdog(SafetyConfig(), CalibrationConfig())
    wd.trigger_kill("test stop")
    cmd = wd.guard_vla_command(0.2, 0.2, 0.1, 0.0, dt_s=0.033)
    assert cmd.state == WatchdogState.KILLED
    assert cmd.vx_ms == 0.0 and cmd.vy_ms == 0.0 and cmd.target_z_m == 0.0


def test_battery_guards() -> None:
    wd = SafetyWatchdog(
        SafetyConfig(
            min_preflight_battery_v=3.70,
            critical_battery_v=3.05,
            critical_battery_hold_s=1.0,
        ),
        CalibrationConfig(),
    )
    ok, _ = wd.check_preflight_battery(3.60)
    assert not ok
    ok2, _ = wd.check_preflight_battery(3.95)
    assert ok2
    # Brief 0.2s takeoff sag should warn, NOT immediately abort
    wd.update_battery(2.98, dt_s=0.2)
    assert not wd.is_auto_landing
    # Recovery resets accumulator
    wd.update_battery(3.50, dt_s=0.1)
    assert not wd.is_auto_landing
    # Sustained critical sag >= 1.0s latches auto-land
    for _ in range(11):
        wd.update_battery(2.95, dt_s=0.1)
    assert wd.is_auto_landing


def test_esp_udp_checksum_roundtrip_and_corruption() -> None:
    pkt = encode_esp_udp_packet(0x30, b"\x01\x02\x03\x04")
    decoded = decode_esp_udp_packet(pkt)
    assert decoded == (0x30, b"\x01\x02\x03\x04")
    corrupted = pkt[:-1] + bytes(((pkt[-1] + 1) & 0xFF,))
    assert decode_esp_udp_packet(corrupted) is None


def test_asymmetric_xy_clamp_and_z_geofence() -> None:
    wd = SafetyWatchdog(
        SafetyConfig(max_vx_ms=0.10, max_vy_ms=0.25, max_vz_ms=0.15, min_z_m=0.20, max_z_m=0.80),
        CalibrationConfig(),
    )
    cmd = wd.guard_body_command(0.50, -0.50, 0.20, 0.0, dt_s=0.1, current_z_m=0.85)
    assert math.isclose(cmd.vx_ms, 0.10)
    assert math.isclose(cmd.vy_ms, -0.25)
    assert cmd.vz_ms == 0.0  # Blocked above max_z_m geofence
    assert cmd.target_z_m <= 0.80


def test_normalize_udp_uri() -> None:
    assert normalize_udp_uri("udp://192.168.43.42") == "udp://192.168.43.42:2390"
    assert normalize_udp_uri("udp://192.168.43.42:2390") == "udp://192.168.43.42:2390"
