"""Unit tests for LinuxGamepad deadzone/expo, D-Pad trim edges, and kill-switch mapping."""

from __future__ import annotations

import math

from deploy.gamepad import (
    JS_EVENT_AXIS,
    JS_EVENT_BUTTON,
    GamepadMapping,
    LinuxGamepad,
    apply_deadzone_expo,
)


def test_deadzone_and_expo() -> None:
    assert apply_deadzone_expo(0.05, deadzone=0.12, expo=2.0) == 0.0
    assert apply_deadzone_expo(-0.11, deadzone=0.12, expo=2.0) == 0.0
    assert math.isclose(apply_deadzone_expo(1.0, deadzone=0.12, expo=2.0), 1.0)
    assert math.isclose(apply_deadzone_expo(-1.0, deadzone=0.12, expo=2.0), -1.0)
    # Halfway past deadzone should be smaller than linear (0.5**2 = 0.25)
    mid = apply_deadzone_expo(0.56, deadzone=0.12, expo=2.0)
    assert math.isclose(mid, 0.25, abs_tol=1e-6)


def test_gamepad_stick_signs_and_kill_buttons() -> None:
    gp = LinuxGamepad(mapping=GamepadMapping())
    # Right stick UP (axis 4 = -32767) -> body +X forward (+1.0)
    gp._handle_event(JS_EVENT_AXIS, 4, -32767)
    # Right stick RIGHT (axis 3 = +32767) -> body -Y right (-1.0)
    gp._handle_event(JS_EVENT_AXIS, 3, 32767)
    # Left stick UP (axis 1 = -32767) -> +Z up (+1.0)
    gp._handle_event(JS_EVENT_AXIS, 1, -32767)
    # R1 / RB (button 5) -> instant kill
    gp._handle_event(JS_EVENT_BUTTON, 5, 1)

    snap = gp.poll()
    assert math.isclose(snap.vx_norm, 1.0)
    assert math.isclose(snap.vy_norm, -1.0)
    assert math.isclose(snap.vz_norm, 1.0)
    assert snap.kill_pressed is True


def test_dpad_edge_triggered_trim_nudges() -> None:
    gp = LinuxGamepad(mapping=GamepadMapping())
    # Press D-Pad Right (axis 6 = +32767 -> body_vy nudge -1)
    gp._handle_event(JS_EVENT_AXIS, 6, 32767)
    snap1 = gp.poll()
    assert snap1.dpad_vy_nudge == -1
    # Holding it does NOT double-trigger
    gp._handle_event(JS_EVENT_AXIS, 6, 32767)
    snap2 = gp.poll()
    assert snap2.dpad_vy_nudge == 0
    # Release and press again -> triggers once more
    gp._handle_event(JS_EVENT_AXIS, 6, 0)
    gp._handle_event(JS_EVENT_AXIS, 6, 32767)
    snap3 = gp.poll()
    assert snap3.dpad_vy_nudge == -1


def test_record_button_is_edge_triggered() -> None:
    gp = LinuxGamepad(mapping=GamepadMapping())
    gp._handle_event(JS_EVENT_BUTTON, 2, 1)
    assert gp.poll().record_pressed is True
    # Still held -> does not re-trigger
    assert gp.poll().record_pressed is False
    # Release and press again -> triggers once
    gp._handle_event(JS_EVENT_BUTTON, 2, 0)
    gp._handle_event(JS_EVENT_BUTTON, 2, 1)
    assert gp.poll().record_pressed is True


def test_brief_kill_and_land_taps_latch_until_poll() -> None:
    gp = LinuxGamepad(mapping=GamepadMapping())
    # Fast tap (<33 ms): press AND release R1 kill before poll()
    gp._handle_event(JS_EVENT_BUTTON, 5, 1)
    gp._handle_event(JS_EVENT_BUTTON, 5, 0)
    assert gp.poll().kill_pressed is True
    assert gp.poll().kill_pressed is False
    # Fast tap on land button (button 0)
    gp._handle_event(JS_EVENT_BUTTON, 0, 1)
    gp._handle_event(JS_EVENT_BUTTON, 0, 0)
    assert gp.poll().land_pressed is True
    # Startup JS_EVENT_INIT should NOT fire a spurious edge latch
    gp._handle_event(JS_EVENT_BUTTON, 2, 1, is_init=True)
    assert gp.poll().record_pressed is False
