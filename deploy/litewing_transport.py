"""Phase 4B: LiteWing ESP32-S3 CRTP/UDP transport with ESP-Drone checksum shim.

Standard upstream `cflib.crtp.udpdriver.UdpDriver` omits the trailing modulo-256
checksum byte expected by ESP-Drone / LiteWing firmware (causing `udp packet cksum
unmatched` drops). This module patches `UdpDriver` cleanly in memory at runtime
without modifying `site-packages`, and wraps `Crazyflie` with defensive TOC-aware
telemetry logging and guaranteed motor-stop teardown.
"""

from __future__ import annotations

import logging
import signal
import socket
import threading
import time
import warnings
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from deploy.safety import SafeBodyCommand, WatchdogState

logger = logging.getLogger(__name__)

_PATCH_APPLIED = False


def normalize_udp_uri(uri: str, default_port: int = 2390) -> str:
    """Ensure udp:// URIs always include an explicit port (required by cflib UdpDriver)."""
    parsed = urlparse(uri)
    if parsed.scheme == "udp" and parsed.port is None and parsed.hostname:
        return f"udp://{parsed.hostname}:{default_port}"
    return uri


def encode_esp_udp_packet(header: int, payload: bytes | bytearray | tuple[int, ...]) -> bytes:
    """Pack a CRTP packet with the trailing ESP-Drone/LiteWing mod-256 checksum byte."""
    raw = bytes((header & 0xFF,)) + bytes(payload)
    cksum = sum(raw) & 0xFF
    return raw + bytes((cksum,))


def decode_esp_udp_packet(packet: bytes) -> tuple[int, bytes] | None:
    """Validate and strip the trailing mod-256 checksum byte. Returns (header, data) or None."""
    if len(packet) < 2:
        return None
    if (sum(packet[:-1]) & 0xFF) != packet[-1]:
        return None
    return packet[0], packet[1:-1]


def install_esp_udp_checksum_patch() -> None:
    """Patch `cflib.crtp.udpdriver` in-memory to append/verify ESP-Drone UDP checksums."""
    global _PATCH_APPLIED
    if _PATCH_APPLIED:
        return

    from cflib.crtp import udpdriver
    from cflib.crtp.crtpstack import CRTPPacket

    def _patched_send_packet(self: Any, pk: Any) -> None:
        if self.socket is None:
            return
        try:
            data = encode_esp_udp_packet(pk.header, pk.data)
            self.socket.send(data)
        except Exception as exc:
            if self.link_error_callback:
                self.link_error_callback(
                    f"UdpDriver: Could not send packet to LiteWing\nException: {exc}"
                )

    recv_cls = getattr(udpdriver, "_UdpReceiveThread", None)
    if recv_cls is not None:
        def _patched_run(self: Any) -> None:
            self._socket.settimeout(1.0)
            while not self._sp:
                try:
                    packet = self._socket.recv(1024)
                    decoded = decode_esp_udp_packet(packet)
                    if decoded is not None:
                        header, data = decoded
                        self._in_queue.put(CRTPPacket(header=header, data=data))
                except socket.timeout:
                    pass
                except OSError:
                    if self._sp:
                        break
                    raise

        recv_cls.run = _patched_run

    udpdriver.UdpDriver.send_packet = _patched_send_packet
    _PATCH_APPLIED = True


@dataclass
class LiteWingTelemetry:
    """Latest telemetry snapshot from LiteWing (NaN when variable is unavailable)."""

    timestamp_s: float = 0.0
    vbat: float = float("nan")
    roll_deg: float = float("nan")
    pitch_deg: float = float("nan")
    yaw_deg: float = float("nan")
    zrange_m: float = float("nan")
    est_x_m: float = float("nan")
    est_y_m: float = float("nan")
    est_z_m: float = float("nan")
    est_vx_ms: float = float("nan")
    est_vy_ms: float = float("nan")
    flow_dx: int = 0
    flow_dy: int = 0
    flow_samples: int = 0
    thrust: float = 0.0
    canfly: int = -1
    armed: int = -1


class LiteWingClient:
    """Safe CRTP/UDP wrapper for LiteWing ESP32-S3 with TOC-aware logging."""

    def __init__(
        self,
        uri: str = "udp://192.168.43.42:2390",
        esp_udp_checksum: bool = True,
        rw_cache: str | None = None,
    ) -> None:
        self.uri = normalize_udp_uri(uri)
        self.esp_udp_checksum = esp_udp_checksum
        self.rw_cache = rw_cache
        self._cf: Any = None
        self._connected_evt = threading.Event()
        self._failed_msg: str | None = None
        self._lock = threading.Lock()
        self._telemetry = LiteWingTelemetry()
        self._log_confs: list[Any] = []
        self._prev_sigint: Any = None
        self._prev_sigterm: Any = None

    @property
    def is_connected(self) -> bool:
        return self._connected_evt.is_set() and self._cf is not None

    def get_telemetry(self) -> LiteWingTelemetry:
        with self._lock:
            return LiteWingTelemetry(**self._telemetry.__dict__)

    def connect(self, timeout_s: float = 8.0) -> None:
        import cflib.crtp
        from cflib.crazyflie import Crazyflie

        if self.esp_udp_checksum:
            install_esp_udp_checksum_patch()
        cflib.crtp.init_drivers()

        self._connected_evt.clear()
        self._failed_msg = None
        self._cf = Crazyflie(rw_cache=self.rw_cache)

        def _on_connected(_uri: str) -> None:
            self._connected_evt.set()

        def _on_failed(_uri: str, msg: str) -> None:
            self._failed_msg = msg
            self._connected_evt.set()

        def _on_disconnected(_uri: str) -> None:
            self._connected_evt.clear()

        self._cf.fully_connected.add_callback(_on_connected)
        self._cf.connection_failed.add_callback(_on_failed)
        self._cf.disconnected.add_callback(_on_disconnected)

        self._install_signal_handlers()
        self._cf.open_link(self.uri)

        if not self._connected_evt.wait(timeout=timeout_s):
            self.disconnect()
            raise TimeoutError(
                f"Timed out after {timeout_s:.1f}s connecting to LiteWing at {self.uri}. "
                "Check that your PC Wi-Fi is connected to the LiteWing AP (192.168.43.42)."
            )
        if self._failed_msg:
            msg = self._failed_msg
            self.disconnect()
            raise ConnectionError(f"Failed to connect to {self.uri}: {msg}")

        self._start_telemetry_logs()

    def _install_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return

        def _handle_sig(_signum: int, _frame: Any) -> None:
            self.emergency_stop()
            raise KeyboardInterrupt("Emergency stop triggered by signal")

        self._prev_sigint = signal.getsignal(signal.SIGINT)
        self._prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _handle_sig)
        signal.signal(signal.SIGTERM, _handle_sig)

    def _restore_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        if self._prev_sigint is not None:
            signal.signal(signal.SIGINT, self._prev_sigint)
            self._prev_sigint = None
        if self._prev_sigterm is not None:
            signal.signal(signal.SIGTERM, self._prev_sigterm)
            self._prev_sigterm = None

    def available_log_vars(self) -> set[str]:
        if self._cf is None:
            return set()
        names: set[str] = set()
        for group, members in self._cf.log.toc.toc.items():
            for name in members:
                names.add(f"{group}.{name}")
        return names

    def available_params(self) -> dict[str, list[str]]:
        if self._cf is None:
            return {}
        return {
            group: sorted(members.keys())
            for group, members in sorted(self._cf.param.toc.toc.items())
        }

    def get_param(self, full_name: str) -> str | None:
        if self._cf is None:
            return None
        try:
            return str(self._cf.param.get_value(full_name))
        except Exception:
            return None

    def set_param(self, full_name: str, value: Any) -> bool:
        if self._cf is None:
            return False
        try:
            self._cf.param.set_value(full_name, str(value))
            return True
        except Exception as exc:
            logger.warning("Failed to set param %s=%s: %s", full_name, value, exc)
            return False

    def reset_kalman(self, settle_s: float = 0.8) -> bool:
        """Reset onboard Kalman state estimator while stationary on the floor."""
        if "kalman" not in self.available_params():
            return False
        ok1 = self.set_param("kalman.resetEstimation", 1)
        time.sleep(0.15)
        ok2 = self.set_param("kalman.resetEstimation", 0)
        time.sleep(settle_s)
        return ok1 and ok2

    def apply_firmware_safety_limits(
        self,
        rp_limit_deg: float = 8.0,
        xy_vel_max_ms: float = 0.30,
        z_vel_max_ms: float = 0.30,
        vel_xy_ki: float | None = 3.0,
        thrust_base: int | None = None,
    ) -> dict[str, str | None]:
        """Cap onboard Crazyflie/ESP-Drone tilt & velocity limits in RAM for calm indoor flight."""
        targets: dict[str, Any] = {
            "posCtlPid.rpLimit": rp_limit_deg,
            "posCtlPid.xyVelMax": xy_vel_max_ms,
            "posCtlPid.zVelMax": z_vel_max_ms,
        }
        if vel_xy_ki is not None:
            targets["velCtlPid.vxKi"] = float(vel_xy_ki)
            targets["velCtlPid.vyKi"] = float(vel_xy_ki)
        if thrust_base is not None:
            targets["posCtlPid.thrustBase"] = int(thrust_base)
        applied: dict[str, str | None] = {}
        for name, val in targets.items():
            self.set_param(name, val)
        time.sleep(0.1)
        for name in targets:
            applied[name] = self.get_param(name)
        return applied

    def _start_telemetry_logs(self) -> None:
        from cflib.crazyflie.log import LogConfig

        toc = self.available_log_vars()

        # Group 1: Attitude + Battery + Flight Readiness (20 Hz)
        g1_vars = [
            ("pm.vbat", "float"),
            ("stabilizer.roll", "float"),
            ("stabilizer.pitch", "float"),
            ("stabilizer.yaw", "float"),
            ("stabilizer.thrust", "float"),
            ("sys.armed", "uint8_t"),
        ]
        self._add_log_group("LW_AttBat", 50, g1_vars, toc, self._cb_att_bat)

        # Group 2: Positioning — ToF + Kalman state + Velocity + Optical Flow (20 Hz, 26 B max)
        g2_vars = [
            ("range.zrange", "uint16_t"),
            ("stateEstimate.x", "float"),
            ("stateEstimate.y", "float"),
            ("stateEstimate.z", "float"),
            ("stateEstimate.vx", "float"),
            ("stateEstimate.vy", "float"),
            ("motion.deltaX", "int16_t"),
            ("motion.deltaY", "int16_t"),
        ]
        self._add_log_group("LW_PosFlow", 50, g2_vars, toc, self._cb_pos_flow)

    def _add_log_group(
        self,
        name: str,
        period_ms: int,
        candidates: list[tuple[str, str]],
        toc: set[str],
        callback: Any,
    ) -> None:
        from cflib.crazyflie.log import LogConfig

        present = [(v, t) for v, t in candidates if v in toc]
        if not present:
            return
        conf = LogConfig(name=name, period_in_ms=period_ms)
        for var_name, ctype in present:
            conf.add_variable(var_name, ctype)
        try:
            self._cf.log.add_config(conf)
            conf.data_received_cb.add_callback(callback)
            conf.start()
            self._log_confs.append(conf)
        except Exception as exc:
            logger.warning("Could not start log group %s: %s", name, exc)

    def _cb_att_bat(self, _ts: int, data: dict[str, Any], _conf: Any) -> None:
        with self._lock:
            self._telemetry.timestamp_s = time.monotonic()
            if "pm.vbat" in data:
                self._telemetry.vbat = float(data["pm.vbat"])
            if "stabilizer.roll" in data:
                self._telemetry.roll_deg = float(data["stabilizer.roll"])
            if "stabilizer.pitch" in data:
                self._telemetry.pitch_deg = float(data["stabilizer.pitch"])
            if "stabilizer.yaw" in data:
                self._telemetry.yaw_deg = float(data["stabilizer.yaw"])
            if "stabilizer.thrust" in data:
                self._telemetry.thrust = float(data["stabilizer.thrust"])
            if "sys.canfly" in data:
                self._telemetry.canfly = int(data["sys.canfly"])
            if "sys.armed" in data:
                self._telemetry.armed = int(data["sys.armed"])

    def _cb_pos_flow(self, _ts: int, data: dict[str, Any], _conf: Any) -> None:
        with self._lock:
            self._telemetry.timestamp_s = time.monotonic()
            if "range.zrange" in data:
                # VL53L1X reports millimeters
                self._telemetry.zrange_m = float(data["range.zrange"]) / 1000.0
            if "stateEstimate.x" in data:
                self._telemetry.est_x_m = float(data["stateEstimate.x"])
            if "stateEstimate.y" in data:
                self._telemetry.est_y_m = float(data["stateEstimate.y"])
            if "stateEstimate.z" in data:
                self._telemetry.est_z_m = float(data["stateEstimate.z"])
            if "stateEstimate.vx" in data:
                self._telemetry.est_vx_ms = float(data["stateEstimate.vx"])
            if "stateEstimate.vy" in data:
                self._telemetry.est_vy_ms = float(data["stateEstimate.vy"])
            if "motion.deltaX" in data:
                self._telemetry.flow_dx = int(data["motion.deltaX"])
                self._telemetry.flow_samples += 1
            if "motion.deltaY" in data:
                self._telemetry.flow_dy = int(data["motion.deltaY"])

    def unlock_motors(self) -> None:
        """Send zero setpoint packets required by CRTP commander to unlock thrust."""
        if self._cf is None:
            return
        for _ in range(5):
            self._cf.commander.send_setpoint(0.0, 0.0, 0.0, 0)
            time.sleep(0.02)

    def soft_spool_up(
        self,
        max_thrust: int = 26000,
        duration_s: float = 0.5,
        roll_deg: float = 0.0,
        pitch_deg: float = 0.0,
    ) -> None:
        """Gradually spool up motors from idle to reduce 1S LiPo inrush sag / brownouts.

        Passes measured flat-floor roll/pitch offsets so the drone stays physically level
        during spool-up instead of tilting sideways from static IMU mounting bias.
        """
        if self._cf is None:
            return
        steps = max(5, int(duration_s * 30))
        for i in range(1, steps + 1):
            thrust = int(8000 + (max_thrust - 8000) * (i / steps))
            self._cf.commander.send_setpoint(float(roll_deg), float(pitch_deg), 0.0, thrust)
            time.sleep(duration_s / steps)

    def send_safe_hover(self, cmd: SafeBodyCommand) -> None:
        """Dispatch a SafetyWatchdog-approved body command over CRTP."""
        if self._cf is None:
            return
        if cmd.state == WatchdogState.KILLED or cmd.target_z_m <= 0.02:
            self.emergency_stop()
            return
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning, message=".*TYPE_HOVER_LEGACY.*")
            self._cf.commander.send_hover_setpoint(
                float(cmd.vx_ms),
                float(cmd.vy_ms),
                float(cmd.yawrate_deg_s),
                float(cmd.target_z_m),
            )

    def emergency_stop(self) -> None:
        """Immediately cut motor thrust (redundant stop + zero setpoint)."""
        if self._cf is None:
            return
        for _ in range(3):
            try:
                self._cf.commander.send_stop_setpoint()
                self._cf.commander.send_setpoint(0.0, 0.0, 0.0, 0)
            except Exception:
                pass

    def disconnect(self) -> None:
        self.emergency_stop()
        for conf in self._log_confs:
            try:
                conf.stop()
            except Exception:
                pass
        self._log_confs.clear()
        if self._cf is not None:
            try:
                self._cf.close_link()
            except Exception:
                pass
            self._cf = None
        self._connected_evt.clear()
        self._restore_signal_handlers()
