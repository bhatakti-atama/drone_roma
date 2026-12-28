"""Phase 4B: Safe, progressive LiteWing calibration & slow-motion flight CLI.

Modes (always start with `probe` before spinning propellers):
  1. `probe`  — 100% UNARMED (zero motor spin). Connects over UDP, dumps firmware
                TOC (estimator, positioning deck, PID params), measures flat-floor
                IMU level + ToF ground offset, and verifies Optical Flow response
                while you move the drone by hand. Saves calibration to YAML.
  2. `hover`  — Gentle 0.35 m height-hold hover with instant SPACE / Ctrl+C kill
                switch, `l` auto-land, and live ±0.01 m/s drift-trim tuning
                (w/s/a/d or D-Pad). Saves calibrated hover trim on manual `Y`/`p`.
  3. `teleop` — Ultra-gentle keyboard flight (0.15 m/s default clamp — much calmer
                than the phone app!) with instant SPACE kill and `l` auto-land.

Usage:
  .venv/bin/python -m deploy.calibrate_litewing --mode probe
  .venv/bin/python -m deploy.calibrate_litewing --mode hover --height 0.35
  .venv/bin/python -m deploy.calibrate_litewing --mode teleop --speed 0.15
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import select
import sys
import termios
import time
import tty
from pathlib import Path
from typing import Any

import yaml

from deploy.gamepad import LinuxGamepad
from deploy.litewing_transport import LiteWingClient
from deploy.safety import SafetyWatchdog, WatchdogState, load_litewing_config


class _NonBlockingKeys:
    """Raw terminal key reader for instant Spacebar kill-switch and trim nudges."""

    def __init__(self) -> None:
        self._fd = sys.stdin.fileno()
        self._old: Any = None

    def __enter__(self) -> "_NonBlockingKeys":
        if sys.stdin.isatty():
            self._old = termios.tcgetattr(self._fd)
            tty.setcbreak(self._fd)
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self._old is not None:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)

    def read_key(self) -> str | None:
        if not sys.stdin.isatty():
            return None
        ready, _, _ = select.select([sys.stdin], [], [], 0.0)
        if not ready:
            return None
        return sys.stdin.read(1)


def _save_calibration_updates(config_path: Path, updates: dict[str, Any]) -> None:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cal = raw.setdefault("calibration", {})
    for key, val in updates.items():
        if isinstance(val, dict) and isinstance(cal.get(key), dict):
            cal[key].update(val)
        else:
            cal[key] = val
    cal["calibrated_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    print(f"[CALIBRATION] Saved updates to {config_path}")


def _record_stable_hover_snapshot(
    config_path: Path,
    trim_vx: float,
    trim_vy: float,
    telem: Any,
    target_z_m: float,
) -> None:
    """Immediately persist a stable-hover snapshot to calibration YAML + JSONL log."""
    rounded_thrust = int(round(telem.thrust / 500.0) * 500) if telem.thrust > 10000 else None
    updates: dict[str, Any] = {
        "hover_trim_ms": {"body_vx": round(trim_vx, 3), "body_vy": round(trim_vy, 3)},
    }
    if rounded_thrust is not None:
        updates["calibrated_hover_thrust"] = rounded_thrust
    _save_calibration_updates(config_path, updates)

    log_path = Path("outputs/litewing_hover_snapshots.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "trim_body_vx_ms": round(trim_vx, 3),
        "trim_body_vy_ms": round(trim_vy, 3),
        "thrust": round(float(telem.thrust), 1),
        "calibrated_hover_thrust": rounded_thrust,
        "vbat": round(float(telem.vbat), 3) if math.isfinite(telem.vbat) else None,
        "est_z_m": round(float(telem.est_z_m), 3) if math.isfinite(telem.est_z_m) else None,
        "target_z_m": round(float(target_z_m), 3),
        "roll_deg": round(float(telem.roll_deg), 2) if math.isfinite(telem.roll_deg) else None,
        "pitch_deg": round(float(telem.pitch_deg), 2) if math.isfinite(telem.pitch_deg) else None,
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(
        f"\n[RECORDED] Stable hover saved! trim=({trim_vx:+.2f},{trim_vy:+.2f}) "
        f"thr={telem.thrust:.0f} z={telem.est_z_m:.2f}m vbat={telem.vbat:.2f}V -> {log_path}"
    )


def run_probe(client: LiteWingClient, config_path: Path, duration_s: float) -> None:
    """Mode 1: 100% unarmed TOC inspection + IMU/ToF/Optical-Flow verification."""
    print("\n=== MODE: PROBE (100% UNARMED — MOTORS WILL NOT SPIN) ===")
    log_vars = client.available_log_vars()
    params = client.available_params()

    key_logs = [
        "pm.vbat",
        "stabilizer.roll",
        "stabilizer.pitch",
        "stabilizer.yaw",
        "range.zrange",
        "motion.deltaX",
        "motion.deltaY",
        "stateEstimate.x",
        "stateEstimate.y",
        "stateEstimate.z",
    ]
    print("\n[TOC] Key telemetry variables:")
    for var in key_logs:
        status = "OK" if var in log_vars else "MISSING"
        print(f"  {var:20s} : {status}")

    print("\n[TOC] Relevant parameter groups:")
    for grp in ("stabilizer", "kalman", "deck", "posCtlPid", "velCtlPid", "pid_attitude", "flightmode"):
        if grp in params:
            print(f"  {grp}: {', '.join(params[grp][:12])}" + (" ..." if len(params[grp]) > 12 else ""))

    for p in ("stabilizer.estimator", "stabilizer.controller", "deck.bcFlow2", "deck.bcZRanger2", "deck.bcZRanger"):
        val = client.get_param(p)
        if val is not None:
            print(f"  param {p} = {val}")

    print("\n[STEP 1/2] Place LiteWing FLAT and STILL on the floor for 3 seconds...")
    time.sleep(1.0)
    rolls, pitches, zranges, vbats = [], [], [], []
    t_end = time.monotonic() + 3.0
    while time.monotonic() < t_end:
        t = client.get_telemetry()
        if math.isfinite(t.roll_deg):
            rolls.append(t.roll_deg)
        if math.isfinite(t.pitch_deg):
            pitches.append(t.pitch_deg)
        if math.isfinite(t.zrange_m):
            zranges.append(t.zrange_m)
        if math.isfinite(t.vbat):
            vbats.append(t.vbat)
        time.sleep(0.05)

    mean_roll = sum(rolls) / len(rolls) if rolls else 0.0
    mean_pitch = sum(pitches) / len(pitches) if pitches else 0.0
    mean_z = sum(zranges) / len(zranges) if zranges else 0.0
    mean_vbat = sum(vbats) / len(vbats) if vbats else float("nan")
    print(
        f"  Flat baseline -> vbat={mean_vbat:.2f}V | "
        f"roll={mean_roll:+.2f} deg | pitch={mean_pitch:+.2f} deg | ToF={mean_z:.3f} m"
    )

    print(
        f"\n[STEP 2/2] Hand-test for {duration_s:.0f}s (press Ctrl+C to finish early):\n"
        "  1. Lift LiteWing ~30-50 cm -> verify ToF (zrange) & est_z increase.\n"
        "  2. Move it slowly FORWARD / LEFT over textured floor -> verify flow dx/dy react.\n"
    )
    max_flow_mag = 0
    max_z = mean_z
    t_end = time.monotonic() + duration_s
    try:
        while time.monotonic() < t_end:
            t = client.get_telemetry()
            max_flow_mag = max(max_flow_mag, abs(t.flow_dx), abs(t.flow_dy))
            if math.isfinite(t.zrange_m):
                max_z = max(max_z, t.zrange_m)
            print(
                f"\r  vbat={t.vbat:4.2f}V | rpy=({t.roll_deg:+5.1f},{t.pitch_deg:+5.1f},{t.yaw_deg:+6.1f}) | "
                f"ToF={t.zrange_m:5.3f}m | est=({t.est_x_m:+5.2f},{t.est_y_m:+5.2f},{t.est_z_m:4.2f}) | "
                f"flow=({t.flow_dx:+4d},{t.flow_dy:+4d})   ",
                end="",
                flush=True,
            )
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    print()

    flow_ok = max_flow_mag >= 5
    tof_ok = (max_z - mean_z) >= 0.10
    print(
        f"\n[SUMMARY] ToF height response: {'PASS' if tof_ok else 'CHECK'} (max={max_z:.3f}m) | "
        f"Optical Flow response: {'PASS' if flow_ok else 'CHECK'} (peak |d|={max_flow_mag})"
    )
    _save_calibration_updates(
        config_path,
        {
            "imu_level_offset_deg": {"roll": round(mean_roll, 3), "pitch": round(mean_pitch, 3)},
            "tof_ground_offset_m": round(mean_z, 4),
            "flow_verified": bool(flow_ok and tof_ok),
        },
    )


def run_hover_or_teleop(
    client: LiteWingClient,
    config_path: Path,
    mode: str,
    target_height_m: float,
    teleop_speed_ms: float,
    control_hz: float,
    thrust_base: int | None = None,
    gamepad_device: str | None = "/dev/input/js0",
    trim_step: float = 0.01,
) -> None:
    """Modes 2 & 3: Capped hover/trim check or slow-motion keyboard/gamepad flight."""
    _conn, safety_cfg, cal_cfg = load_litewing_config(config_path)
    watchdog = SafetyWatchdog(safety_cfg, cal_cfg)
    watchdog.set_target_z(target_height_m)

    gamepad: LinuxGamepad | None = None
    if gamepad_device:
        gp = LinuxGamepad(device=gamepad_device)
        if gp.start():
            gamepad = gp
            print(f"[GAMEPAD] Active: {gp.name} ({gamepad_device})")
        else:
            print(f"[GAMEPAD] Not detected at {gamepad_device} (keyboard-only mode).")

    # Wait briefly for battery & readiness reading
    time.sleep(0.4)
    telem = client.get_telemetry()
    ok, bat_msg = watchdog.check_preflight_battery(telem.vbat)
    print(f"[PREFLIGHT] {bat_msg} | armed={telem.armed}")
    if not ok:
        raise RuntimeError(bat_msg)
    if telem.armed == 0:
        raise RuntimeError(
            "LiteWing reports sys.armed=0. Power-cycle flat on the floor for 3 seconds and retry."
        )

    print("[PREFLIGHT] Applying conservative firmware tilt/velocity caps...")
    effective_thrust_base = (
        thrust_base if thrust_base is not None else safety_cfg.firmware_thrust_base
    )
    applied = client.apply_firmware_safety_limits(
        rp_limit_deg=safety_cfg.firmware_rp_limit_deg,
        xy_vel_max_ms=safety_cfg.firmware_xy_vel_max_ms,
        z_vel_max_ms=safety_cfg.firmware_z_vel_max_ms,
        vel_xy_ki=safety_cfg.firmware_vel_xy_ki,
        thrust_base=effective_thrust_base,
    )
    print(f"[PREFLIGHT] Firmware caps active: {applied}")

    print("[PREFLIGHT] Resetting Kalman estimator (keep drone still on floor)...")
    client.reset_kalman(settle_s=0.8)

    if mode == "hover":
        print(
            f"\n=== MODE: CAPPED HOVER & TRIM (height={watchdog.target_z_m:.2f}m) ===\n"
            "  KILL      : SPACE / k  (or Gamepad L1 / R1 / Right face btn 'A')\n"
            "  AUTO-LAND : l          (or Gamepad Bottom face btn 'B')\n"
            f"  TRIM      : w/s/a/d    (or Gamepad D-Pad, ±{trim_step:.2f} m/s)\n"
            "  RECORD    : p          (or Gamepad Left face btn 'Y' -> save stable hover!)\n"
            "  ZERO TRIM : r          (or Gamepad Top face btn 'X')\n"
            "  Press ENTER (or Gamepad START) to arm and take off smoothly, or Ctrl+C to abort..."
        )
    else:
        print(
            f"\n=== MODE: SLOW-MOTION TELEOP (speed={teleop_speed_ms:.2f} m/s, height={watchdog.target_z_m:.2f}m) ===\n"
            "  KILL      : SPACE / k  (or Gamepad L1 / R1 / Right face btn 'A')\n"
            "  AUTO-LAND : l          (or Gamepad Bottom face btn 'B')\n"
            "  FLY X/Y   : w/s/a/d    (or Gamepad Right Stick)\n"
            "  HEIGHT Z  : u/j        (or Gamepad Left Stick Up/Down)\n"
            f"  TRIM      : Gamepad D-Pad (±{trim_step:.2f} m/s) | Top face btn 'X' zeros trim\n"
            "  RECORD    : p or Gamepad Left face btn 'Y' (save stable hover!)\n"
            "  Press ENTER (or Gamepad START) to arm and take off smoothly, or Ctrl+C to abort..."
        )

    # Wait for either keyboard ENTER or Gamepad START (so you can stand away from wired keyboard)
    with _NonBlockingKeys() as wait_keys:
        while True:
            k = wait_keys.read_key()
            if k in ("\n", "\r"):
                break
            if k in (" ", "k", "K"):
                if gamepad:
                    gamepad.stop()
                print("[ABORT] Aborted before takeoff.")
                return
            if gamepad is not None:
                gs = gamepad.poll()
                if gs.start_pressed:
                    print("[GAMEPAD] START pressed — arming!")
                    break
                if gs.kill_pressed:
                    gamepad.stop()
                    print("[ABORT] Gamepad kill pressed before takeoff.")
                    return
            time.sleep(0.03)

    client.unlock_motors()
    client.soft_spool_up(
        max_thrust=26000,
        duration_s=0.5,
        roll_deg=cal_cfg.imu_roll_offset_deg,
        pitch_deg=cal_cfg.imu_pitch_offset_deg,
    )
    dt_s = 1.0 / control_hz
    trim_vx = cal_cfg.trim_body_vx_ms
    trim_vy = cal_cfg.trim_body_vy_ms

    # Gentle ramp from 0.10 m -> target_height_m over 1.2s
    ramp_steps = max(1, int(1.2 * control_hz))
    cmd_vx = 0.0
    cmd_vy = 0.0
    pulse_until = 0.0
    step = 0

    log_dir = Path("outputs/flight_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    ts_str = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    flight_log_path = log_dir / f"flight_{mode}_{ts_str}.csv"
    flight_t0 = time.monotonic()
    log_rows: list[dict[str, Any]] = []

    with _NonBlockingKeys() as keys:
        try:
            while True:
                t0 = time.monotonic()
                key = keys.read_key()
                record_now = False
                if key in (" ", "k", "K"):
                    watchdog.trigger_kill("User pressed emergency kill")
                elif key in ("l", "L"):
                    watchdog.trigger_auto_land("User requested controlled landing")
                elif key in ("p", "P"):
                    record_now = True
                elif mode == "hover" and key is not None:
                    if key == "w":
                        trim_vx = round(trim_vx + trim_step, 3)
                    elif key == "s":
                        trim_vx = round(trim_vx - trim_step, 3)
                    elif key == "a":
                        trim_vy = round(trim_vy + trim_step, 3)
                    elif key == "d":
                        trim_vy = round(trim_vy - trim_step, 3)
                    elif key == "r":
                        trim_vx, trim_vy = 0.0, 0.0
                elif mode == "teleop" and key is not None:
                    pulse_until = t0 + 0.35
                    if key == "w":
                        cmd_vx, cmd_vy = teleop_speed_ms, 0.0
                    elif key == "s":
                        cmd_vx, cmd_vy = -teleop_speed_ms, 0.0
                    elif key == "a":
                        cmd_vx, cmd_vy = 0.0, teleop_speed_ms
                    elif key == "d":
                        cmd_vx, cmd_vy = 0.0, -teleop_speed_ms
                    elif key == "u":
                        watchdog.set_target_z(watchdog.target_z_m + 0.05)
                    elif key == "j":
                        watchdog.set_target_z(watchdog.target_z_m - 0.05)

                if mode == "teleop" and t0 > pulse_until:
                    cmd_vx, cmd_vy = 0.0, 0.0

                cmd_vz = 0.0
                if gamepad is not None:
                    gs = gamepad.poll()
                    if not gs.connected:
                        watchdog.trigger_auto_land(gs.disconnected_error or "Gamepad disconnected")
                    elif gs.kill_pressed:
                        watchdog.trigger_kill("Gamepad emergency kill")
                    elif gs.land_pressed:
                        watchdog.trigger_auto_land("Gamepad requested controlled landing")
                    else:
                        if gs.record_pressed:
                            record_now = True
                        if gs.trim_reset_pressed:
                            trim_vx, trim_vy = 0.0, 0.0
                        if gs.dpad_vx_nudge:
                            trim_vx = round(trim_vx + trim_step * gs.dpad_vx_nudge, 3)
                        if gs.dpad_vy_nudge:
                            trim_vy = round(trim_vy + trim_step * gs.dpad_vy_nudge, 3)
                        if mode == "teleop":
                            if abs(gs.vx_norm) > 0.0 or abs(gs.vy_norm) > 0.0:
                                cmd_vx = gs.vx_norm * teleop_speed_ms
                                cmd_vy = gs.vy_norm * teleop_speed_ms
                            cmd_vz = gs.vz_norm * safety_cfg.max_vz_ms

                telem = client.get_telemetry()
                if record_now:
                    _record_stable_hover_snapshot(
                        config_path, trim_vx, trim_vy, telem, watchdog.target_z_m
                    )
                bat_warn = watchdog.update_battery(telem.vbat, dt_s=dt_s)

                # Smooth takeoff height ramp
                if step < ramp_steps and not watchdog.is_auto_landing and not watchdog.is_killed:
                    frac = (step + 1) / ramp_steps
                    ramp_z = 0.10 + frac * (target_height_m - 0.10)
                    watchdog.set_target_z(max(safety_cfg.min_z_m, ramp_z))

                req_vx = trim_vx if mode == "hover" else (cmd_vx + trim_vx)
                req_vy = trim_vy if mode == "hover" else (cmd_vy + trim_vy)
                safe_cmd = watchdog.guard_body_command(
                    body_vx=req_vx,
                    body_vy=req_vy,
                    body_vz=cmd_vz,
                    body_vyaw_rad_s=0.0,
                    dt_s=dt_s,
                    cmd_age_s=0.0,
                    current_z_m=telem.est_z_m if math.isfinite(telem.est_z_m) else telem.zrange_m,
                )
                client.send_safe_hover(safe_cmd)

                log_rows.append(
                    {
                        "t_s": round(t0 - flight_t0, 4),
                        "step": step,
                        "state": safe_cmd.state.value,
                        "vbat": round(telem.vbat, 3) if math.isfinite(telem.vbat) else "",
                        "thrust": round(telem.thrust, 1),
                        "roll_deg": round(telem.roll_deg, 2) if math.isfinite(telem.roll_deg) else "",
                        "pitch_deg": round(telem.pitch_deg, 2) if math.isfinite(telem.pitch_deg) else "",
                        "yaw_deg": round(telem.yaw_deg, 2) if math.isfinite(telem.yaw_deg) else "",
                        "zrange_m": round(telem.zrange_m, 3) if math.isfinite(telem.zrange_m) else "",
                        "est_x_m": round(telem.est_x_m, 3) if math.isfinite(telem.est_x_m) else "",
                        "est_y_m": round(telem.est_y_m, 3) if math.isfinite(telem.est_y_m) else "",
                        "est_z_m": round(telem.est_z_m, 3) if math.isfinite(telem.est_z_m) else "",
                        "est_vx_ms": round(telem.est_vx_ms, 3) if math.isfinite(telem.est_vx_ms) else "",
                        "est_vy_ms": round(telem.est_vy_ms, 3) if math.isfinite(telem.est_vy_ms) else "",
                        "flow_dx": telem.flow_dx,
                        "flow_dy": telem.flow_dy,
                        "cmd_vx": round(safe_cmd.vx_ms, 3),
                        "cmd_vy": round(safe_cmd.vy_ms, 3),
                        "cmd_vz": round(safe_cmd.vz_ms, 3),
                        "target_z_m": round(safe_cmd.target_z_m, 3),
                        "trim_vx": round(trim_vx, 3),
                        "trim_vy": round(trim_vy, 3),
                    }
                )

                if step % 3 == 0:
                    warn_txt = f" | {bat_warn}" if bat_warn else ""
                    print(
                        f"\r  [{safe_cmd.state.value:10s}] vbat={telem.vbat:4.2f}V | "
                        f"thr={telem.thrust:5.0f} | "
                        f"z={telem.est_z_m:4.2f}m | "
                        f"vel=({telem.est_vx_ms:+.2f},{telem.est_vy_ms:+.2f}) | "
                        f"trim=({trim_vx:+.2f},{trim_vy:+.2f}){warn_txt}   ",
                        end="",
                        flush=True,
                    )

                if safe_cmd.state == WatchdogState.KILLED:
                    print(f"\n[KILL] {safe_cmd.reason}")
                    break
                if safe_cmd.state == WatchdogState.AUTO_LAND and safe_cmd.target_z_m <= 0.04:
                    client.emergency_stop()
                    print(f"\n[LANDED] {safe_cmd.reason}")
                    break

                step += 1
                elapsed = time.monotonic() - t0
                if elapsed < dt_s:
                    time.sleep(dt_s - elapsed)
        finally:
            client.emergency_stop()
            if gamepad is not None:
                gamepad.stop()
            if log_rows:
                with flight_log_path.open("w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(log_rows)
                print(f"[FLIGHT LOG] Saved {len(log_rows)} samples -> {flight_log_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LiteWing safe calibration & slow-motion flight tool.")
    p.add_argument(
        "--mode",
        choices=["probe", "hover", "teleop"],
        default="probe",
        help="probe (unarmed sensors), hover (0.35m trim), teleop (slow keyboard flight).",
    )
    p.add_argument("--config", type=Path, default=Path("configs/litewing_calibration.yaml"))
    p.add_argument("--uri", type=str, default=None, help="Override LiteWing UDP URI.")
    p.add_argument("--no-esp-checksum", action="store_true", help="Disable ESP-Drone UDP checksum shim.")
    p.add_argument("--probe-duration", type=float, default=15.0, help="Seconds for hand-test in probe mode.")
    p.add_argument("--height", type=float, default=0.35, help="Target hover height in meters.")
    p.add_argument("--speed", type=float, default=0.15, help="Teleop pulse speed in m/s (<=0.20 recommended).")
    p.add_argument("--thrust-base", type=int, default=None, help="Override posCtlPid.thrustBase (e.g. 42000 for heavy flow deck).")
    p.add_argument("--gamepad", type=str, default="/dev/input/js0", help="Linux joystick device (e.g. /dev/input/js0 for 8BitDo Pro 2).")
    p.add_argument("--no-gamepad", action="store_true", help="Disable gamepad input.")
    p.add_argument("--trim-step", type=float, default=0.01, help="D-Pad trim increment in m/s (default 0.01 for fine tuning).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    conn_cfg, _safety_cfg, _cal_cfg = load_litewing_config(args.config)
    uri = args.uri or str(conn_cfg.get("uri", "udp://192.168.43.42:2390"))
    use_cksum = (not args.no_esp_checksum) and bool(conn_cfg.get("esp_udp_checksum", True))
    control_hz = float(conn_cfg.get("control_rate_hz", 30))

    client = LiteWingClient(uri=uri, esp_udp_checksum=use_cksum)
    print(f"[CONNECT] Connecting to LiteWing at {uri} (esp_udp_checksum={use_cksum})...")
    try:
        client.connect(timeout_s=8.0)
        print("[CONNECT] Connected!")
        if args.mode == "probe":
            run_probe(client, args.config, args.probe_duration)
        else:
            run_hover_or_teleop(
                client,
                args.config,
                mode=args.mode,
                target_height_m=args.height,
                teleop_speed_ms=args.speed,
                control_hz=control_hz,
                thrust_base=args.thrust_base,
                gamepad_device=None if args.no_gamepad else args.gamepad,
                trim_step=args.trim_step,
            )
    finally:
        client.disconnect()
        print("[DISCONNECT] Link closed safely.")


if __name__ == "__main__":
    main()
