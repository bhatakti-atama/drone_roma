"""Phase 4B: Zero-dependency Linux gamepad driver (/dev/input/js0) for 8BitDo Pro 2.

Reads the Linux kernel joystick API (`struct js_event`: 8 bytes, `<IhBB`) in a
dedicated daemon thread so Bluetooth controllers (8BitDo Pro 2 in X-Input mode,
Xbox, PS4/PS5, etc.) provide:
  - Smooth deadzone + quadratic-expo velocity commands (Right Stick X/Y, Left Stick Y)
  - Edge-triggered D-Pad trim nudges (±0.01 m/s default)
  - Instant EMERGENCY KILL (Right face button / L1 / R1)
  - Smooth Auto-Land (Bottom face button) and Arm/Takeoff (Start)
  - Automatic disconnect detection -> triggers controlled auto-land in SafetyWatchdog

Run standalone to verify your controller's exact axis/button indices before flight:
  .venv/bin/python -m deploy.gamepad
"""

from __future__ import annotations

import argparse
import fcntl
import os
import select
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

# Linux joystick API constants (<linux/joystick.h>)
JS_EVENT_BUTTON = 0x01
JS_EVENT_AXIS = 0x02
JS_EVENT_INIT = 0x80
JSIOCGNAME_128 = 0x80806A13  # _IOC(_IOC_READ, 'j', 0x13, 128)


@dataclass(frozen=True)
class GamepadMapping:
    """Axis & button mapping (default: 8BitDo Pro 2 in X-Input mode on Linux)."""

    left_x: int = 0
    left_y: int = 1
    right_x: int = 3
    right_y: int = 4
    dpad_x: int = 6
    dpad_y: int = 7

    btn_land: int = 0       # Bottom face button (Xbox A / 8BitDo B)
    btn_kill: int = 1       # Right face button  (Xbox B / 8BitDo A)
    btn_record: int = 2     # Left face button   (Xbox X / 8BitDo Y) -> save stable hover snapshot
    btn_trim_reset: int = 3 # Top face button    (Xbox Y / 8BitDo X)
    btn_lb_kill: int = 4    # L1 / LB (secondary instant kill)
    btn_rb_kill: int = 5    # R1 / RB (secondary instant kill)
    btn_start: int = 7      # Start / + (arm & takeoff)

    deadzone: float = 0.12
    expo: float = 2.0       # Quadratic expo for ultra-fine low-speed control


@dataclass
class GamepadSnapshot:
    connected: bool = False
    disconnected_error: str | None = None
    name: str = ""
    # Normalized [-1, 1] after deadzone + expo
    vx_norm: float = 0.0    # Body +X forward (Right Stick Up = +1)
    vy_norm: float = 0.0    # Body +Y left    (Right Stick Left = +1)
    vz_norm: float = 0.0    # Up/down         (Left Stick Up = +1)
    yaw_norm: float = 0.0   # CCW             (Left Stick Left = +1)
    kill_pressed: bool = False
    land_pressed: bool = False
    start_pressed: bool = False
    trim_reset_pressed: bool = False
    record_pressed: bool = False  # Edge-triggered one-shot when Left face button is pressed
    # Consumed one-shot D-pad nudge deltas in (-1, 0, +1)
    dpad_vx_nudge: int = 0
    dpad_vy_nudge: int = 0
    raw_axes: dict[int, float] = field(default_factory=dict)
    raw_buttons: dict[int, int] = field(default_factory=dict)


def apply_deadzone_expo(raw: float, deadzone: float = 0.12, expo: float = 2.0) -> float:
    """Map raw [-1, 1] stick axis through symmetric deadzone and power-law expo."""
    raw = max(-1.0, min(1.0, raw))
    mag = abs(raw)
    if mag <= deadzone:
        return 0.0
    scaled = (mag - deadzone) / (1.0 - deadzone)
    shaped = scaled ** expo
    return shaped if raw >= 0.0 else -shaped


def _read_device_name(fd: int) -> str:
    try:
        buf = bytearray(128)
        fcntl.ioctl(fd, JSIOCGNAME_128, buf)
        return buf.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
    except OSError:
        return "Linux Joystick"


class LinuxGamepad:
    """Non-blocking background reader for `/dev/input/js*`."""

    def __init__(
        self,
        device: str | Path = "/dev/input/js0",
        mapping: GamepadMapping | None = None,
    ) -> None:
        self.device = Path(device)
        self.mapping = mapping or GamepadMapping()
        self._fd: int | None = None
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._axes: dict[int, float] = {}
        self._buttons: dict[int, int] = {}
        self._name = ""
        self._connected = False
        self._disconnect_err: str | None = None
        self._prev_dpad_x = 0
        self._prev_dpad_y = 0
        self._pending_dpad_vx = 0
        self._pending_dpad_vy = 0
        self._pending_record = False
        self._pending_kill = False
        self._pending_land = False

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def name(self) -> str:
        with self._lock:
            return self._name

    def start(self) -> bool:
        """Open joystick device and start reader thread. Returns False if device not present."""
        if not self.device.exists():
            return False
        fd = os.open(str(self.device), os.O_RDONLY | os.O_NONBLOCK)
        self._fd = fd
        with self._lock:
            self._name = _read_device_name(fd)
            self._connected = True
            self._disconnect_err = None
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._run, name="LinuxGamepad", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None
        with self._lock:
            self._connected = False

    def _run(self) -> None:
        assert self._fd is not None
        while not self._stop_evt.is_set():
            try:
                ready, _, _ = select.select([self._fd], [], [], 0.1)
                if not ready:
                    continue
                data = os.read(self._fd, 8)
                if len(data) < 8:
                    raise OSError("Gamepad EOF (disconnected)")
                _ts_ms, value, ev_type, number = struct.unpack("<IhBB", data)
                is_init = bool(ev_type & JS_EVENT_INIT)
                base_type = ev_type & ~JS_EVENT_INIT
                self._handle_event(base_type, number, value, is_init=is_init)
            except BlockingIOError:
                continue
            except OSError as exc:
                with self._lock:
                    self._connected = False
                    self._disconnect_err = f"Gamepad disconnected: {exc}"
                break

    def _handle_event(
        self, base_type: int, number: int, value: int, is_init: bool = False
    ) -> None:
        m = self.mapping
        with self._lock:
            if base_type == JS_EVENT_AXIS:
                norm = max(-1.0, min(1.0, value / 32767.0))
                self._axes[number] = norm
                if number == m.dpad_y:
                    cur = -1 if norm < -0.5 else (1 if norm > 0.5 else 0)
                    # D-Pad Up is -1 -> +vx (forward); Down is +1 -> -vx (back)
                    if not is_init and cur != 0 and cur != self._prev_dpad_y:
                        self._pending_dpad_vx += -cur
                    self._prev_dpad_y = cur
                elif number == m.dpad_x:
                    cur = -1 if norm < -0.5 else (1 if norm > 0.5 else 0)
                    # D-Pad Left is -1 -> +vy (left); Right is +1 -> -vy (right)
                    if not is_init and cur != 0 and cur != self._prev_dpad_x:
                        self._pending_dpad_vy += -cur
                    self._prev_dpad_x = cur
            elif base_type == JS_EVENT_BUTTON:
                prev = self._buttons.get(number, 0)
                cur = int(value != 0)
                self._buttons[number] = cur
                if not is_init and cur == 1 and prev == 0:
                    if number == m.btn_record:
                        self._pending_record = True
                    elif number in (m.btn_kill, m.btn_lb_kill, m.btn_rb_kill):
                        self._pending_kill = True
                    elif number == m.btn_land:
                        self._pending_land = True

    def poll(self) -> GamepadSnapshot:
        """Return latest state snapshot and consume any pending D-Pad trim nudges."""
        m = self.mapping
        with self._lock:
            rx = self._axes.get(m.right_x, 0.0)
            ry = self._axes.get(m.right_y, 0.0)
            lx = self._axes.get(m.left_x, 0.0)
            ly = self._axes.get(m.left_y, 0.0)

            # Up on joystick is negative -> invert for +vx (forward) and +vz (up)
            # Left on joystick is negative -> invert for +vy (body left) and +yaw (CCW)
            vx_norm = apply_deadzone_expo(-ry, m.deadzone, m.expo)
            vy_norm = apply_deadzone_expo(-rx, m.deadzone, m.expo)
            vz_norm = apply_deadzone_expo(-ly, m.deadzone, m.expo)
            yaw_norm = apply_deadzone_expo(-lx, m.deadzone, m.expo)

            kill = bool(
                self._pending_kill
                or self._buttons.get(m.btn_kill, 0)
                or self._buttons.get(m.btn_lb_kill, 0)
                or self._buttons.get(m.btn_rb_kill, 0)
            )
            land = bool(self._pending_land or self._buttons.get(m.btn_land, 0))
            snap = GamepadSnapshot(
                connected=self._connected,
                disconnected_error=self._disconnect_err,
                name=self._name,
                vx_norm=vx_norm,
                vy_norm=vy_norm,
                vz_norm=vz_norm,
                yaw_norm=yaw_norm,
                kill_pressed=kill,
                land_pressed=land,
                start_pressed=bool(self._buttons.get(m.btn_start, 0)),
                trim_reset_pressed=bool(self._buttons.get(m.btn_trim_reset, 0)),
                record_pressed=self._pending_record,
                dpad_vx_nudge=self._pending_dpad_vx,
                dpad_vy_nudge=self._pending_dpad_vy,
                raw_axes=dict(self._axes),
                raw_buttons=dict(self._buttons),
            )
            self._pending_dpad_vx = 0
            self._pending_dpad_vy = 0
            self._pending_record = False
            self._pending_kill = False
            self._pending_land = False
            return snap


def main() -> None:
    p = argparse.ArgumentParser(description="Test 8BitDo Pro 2 / Linux gamepad mapping.")
    p.add_argument("--device", type=str, default="/dev/input/js0")
    args = p.parse_args()

    gp = LinuxGamepad(device=args.device)
    if not gp.start():
        print(
            f"[GAMEPAD] No joystick found at {args.device}.\n"
            "  For 8BitDo Pro 2: flip the back switch to 'X' (X-Input), hold Pair, "
            "and connect in Pop!_OS Bluetooth settings."
        )
        return

    print(f"[GAMEPAD] Connected: {gp.name} ({args.device}) — move sticks/press buttons (Ctrl+C to quit)")
    try:
        while True:
            s = gp.poll()
            if not s.connected:
                print(f"\n[GAMEPAD] {s.disconnected_error}")
                break
            pressed = [k for k, v in sorted(s.raw_buttons.items()) if v]
            active_axes = {k: round(v, 2) for k, v in sorted(s.raw_axes.items()) if abs(v) > 0.15}
            print(
                f"\r  vel=({s.vx_norm:+.2f},{s.vy_norm:+.2f},{s.vz_norm:+.2f}) | "
                f"kill={int(s.kill_pressed)} land={int(s.land_pressed)} start={int(s.start_pressed)} | "
                f"btns={pressed} axes={active_axes}        ",
                end="",
                flush=True,
            )
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\n[GAMEPAD] Done.")
    finally:
        gp.stop()


if __name__ == "__main__":
    main()
