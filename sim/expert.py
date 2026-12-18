"""Privileged waypoint expert & event-driven telegraphic <think> generator.

Anti-mode-averaging design:
  Obstacle detours are chosen deterministically by clearance/path score (ties break
  right/+X) and announced via <think> *before* turning, so SFT never averages left+right.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from sim.tasks import TaskMonitor, TaskSpec


def _dir_phrase(delta_xy: np.ndarray) -> str:
    """Compact camera-frame direction phrase (+X right, +Y forward/back-of-room)."""
    dx, dy = float(delta_xy[0]), float(delta_xy[1])
    parts: list[str] = []
    if abs(dy) > 0.15:
        parts.append("forward" if dy > 0 else "back")
    if abs(dx) > 0.15:
        parts.append("right" if dx > 0 else "left")
    return "-".join(parts) if parts else "ahead"


def _segment_hits_box_2d(
    p0: np.ndarray,
    p1: np.ndarray,
    box_center: np.ndarray,
    box_half: np.ndarray,
    margin: float,
) -> bool:
    """Slab intersection test between 2D segment [p0, p1] and inflated AABB."""
    bmin = box_center - (box_half + margin)
    bmax = box_center + (box_half + margin)
    d = p1 - p0
    tmin, tmax = 0.0, 1.0
    for axis in (0, 1):
        if abs(d[axis]) < 1e-8:
            if p0[axis] < bmin[axis] or p0[axis] > bmax[axis]:
                return False
        else:
            inv_d = 1.0 / d[axis]
            t1 = (bmin[axis] - p0[axis]) * inv_d
            t2 = (bmax[axis] - p0[axis]) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False
    return True


def plan_leg_waypoints(
    start_xy: np.ndarray,
    goal_xy: np.ndarray,
    obstacles: list[tuple[np.ndarray, np.ndarray]],
    hover_z: float = 0.50,
    arena_bound: float = 0.90,
    clearance: float = 0.25,
) -> tuple[list[np.ndarray], str | None]:
    """Plan deterministic 3D waypoints for one leg. Returns (waypoints, detour_side)."""
    blocking_obs: tuple[np.ndarray, np.ndarray] | None = None
    best_dist = float("inf")
    for obs_pos, obs_half in obstacles:
        if _segment_hits_box_2d(start_xy, goal_xy, obs_pos[:2], obs_half[:2], margin=clearance):
            d = float(np.linalg.norm(obs_pos[:2] - start_xy))
            if d < best_dist:
                best_dist = d
                blocking_obs = (obs_pos, obs_half)

    goal_3d = np.array([goal_xy[0], goal_xy[1], hover_z], dtype=np.float64)
    if blocking_obs is None:
        return [goal_3d], None

    obs_pos, obs_half = blocking_obs
    obs_xy = obs_pos[:2]
    obs_rad = float(np.hypot(obs_half[0], obs_half[1]))
    offset = obs_rad + clearance + 0.08

    seg = goal_xy - start_xy
    seg_dir = seg / max(float(np.linalg.norm(seg)), 1e-6)
    # Right-hand perpendicular in camera frame (+X right, +Y forward)
    right_perp = np.array([seg_dir[1], -seg_dir[0]], dtype=np.float64)
    left_perp = -right_perp

    # Prefer side that stays inside arena and has shorter path; ties break deterministically right
    candidates: list[tuple[str, np.ndarray, float]] = []
    for side, perp in (("right", right_perp), ("left", left_perp)):
        wp_xy = obs_xy + perp * offset
        in_bounds = abs(wp_xy[0]) <= arena_bound and abs(wp_xy[1]) <= arena_bound
        # Penalize out-of-bounds or hitting another obstacle
        penalty = 0.0 if in_bounds else 10.0
        for other_pos, other_half in obstacles:
            if other_pos is obs_pos:
                continue
            if np.linalg.norm(wp_xy - other_pos[:2]) < (np.hypot(other_half[0], other_half[1]) + clearance):
                penalty += 5.0
        path_len = float(np.linalg.norm(wp_xy - start_xy) + np.linalg.norm(goal_xy - wp_xy))
        # Slight 0.05 m deterministic tie-break bias toward "right"
        tie_bias = -0.05 if side == "right" else 0.0
        candidates.append((side, np.clip(wp_xy, -arena_bound, arena_bound), path_len + penalty + tie_bias))

    candidates.sort(key=lambda item: item[2])
    chosen_side, chosen_xy, _ = candidates[0]
    detour_3d = np.array([chosen_xy[0], chosen_xy[1], hover_z], dtype=np.float64)
    return [detour_3d, goal_3d], chosen_side


class PrivilegedExpert:
    """Smooth 5-step lookahead waypoint expert with telegraphic <think> annotations."""

    def __init__(self, cfg: dict[str, Any], task: TaskSpec) -> None:
        self.cfg = cfg
        self.task = task
        self.chunk_size = int(cfg["physics"]["chunk_size"])
        self.dt_action = 1.0 / float(cfg["physics"]["action_rate_hz"])
        lim = cfg["action_limits"]
        self.limits = np.array([lim["vx"], lim["vy"], lim["vz"], lim["vyaw"]], dtype=np.float64)

        self.waypoints: list[np.ndarray] = []
        self.wp_idx = 0
        self.detour_side: str | None = None
        self.announced_detour_clear = False
        self.announced_arrival = False
        self._last_subgoal_idx = -1
        self._pending_recovery_think: str | None = None

    def notify_perturbation(self, dv: np.ndarray) -> None:
        """Record a mid-flight impulse so the next step emits a recovery <think>."""
        drift = _dir_phrase(dv[:2])
        opp = _dir_phrase(-dv[:2])
        self._pending_recovery_think = f"Drifted {drift}; correcting {opp}."

    def _plan_for_subgoal(self, pos: np.ndarray, monitor: TaskMonitor) -> None:
        goal_xy = monitor.active_pad_pos[:2]
        self.waypoints, self.detour_side = plan_leg_waypoints(
            start_xy=pos[:2],
            goal_xy=goal_xy,
            obstacles=self.task.layout.obstacles,
            hover_z=self.task.target_hover_z,
        )
        self.wp_idx = 0
        self.announced_detour_clear = False
        self.announced_arrival = False
        self._last_subgoal_idx = monitor.subgoal_idx

    def act(
        self,
        state: dict[str, np.ndarray],
        monitor: TaskMonitor,
        step_idx: int,
    ) -> tuple[np.ndarray, str | None]:
        """Compute (chunk (5, 4), optional_think_str) for the current 6 Hz step."""
        pos = state["pos"].copy()
        think: str | None = None

        # Plan on step 0 or whenever subgoal advances
        switched = monitor.subgoal_idx != self._last_subgoal_idx
        if switched:
            prev_color = (
                self.task.target_colors[monitor.subgoal_idx - 1]
                if monitor.subgoal_idx > 0
                else None
            )
            self._plan_for_subgoal(pos, monitor)
            cur_color = monitor.active_color
            delta = monitor.active_pad_pos[:2] - pos[:2]
            dstr = _dir_phrase(delta)
            if step_idx == 0:
                if self.detour_side is not None:
                    think = f"Box blocks {cur_color}; detour {self.detour_side}."
                else:
                    think = f"Go {cur_color} pad {dstr}."
            elif prev_color is not None:
                think = f"{prev_color.capitalize()} done; go {cur_color} {dstr}."

        # Advance intermediate detour waypoint smoothly once close
        if self.wp_idx < len(self.waypoints) - 1:
            if float(np.linalg.norm(pos[:2] - self.waypoints[self.wp_idx][:2])) < 0.18:
                self.wp_idx += 1
                if not self.announced_detour_clear and think is None:
                    think = f"Cleared box; head to {monitor.active_color} pad."
                    self.announced_detour_clear = True

        # Recovery <think> takes priority if a perturbation just occurred
        if self._pending_recovery_think is not None:
            think = self._pending_recovery_think
            self._pending_recovery_think = None

        target_wp = self.waypoints[self.wp_idx]
        is_final_wp = self.wp_idx == len(self.waypoints) - 1
        xy_dist = float(np.linalg.norm(pos[:2] - target_wp[:2]))

        # Arrival / hover confirmation <think> on final pad
        if (
            is_final_wp
            and monitor.subgoal_idx == len(self.task.target_colors) - 1
            and xy_dist < 0.14
            and not self.announced_arrival
            and think is None
        ):
            think = f"Over {monitor.active_color} pad; holding hover."
            self.announced_arrival = True

        # Smooth 5-step kinematic lookahead chunk @ 30 Hz
        chunk = np.zeros((self.chunk_size, 4), dtype=np.float64)
        p_sim = pos.copy()
        kp_xy = 1.65
        kp_z = 1.80

        for i in range(self.chunk_size):
            err = target_wp - p_sim
            v_xy = kp_xy * err[:2]
            speed_xy = float(np.linalg.norm(v_xy))
            max_xy = float(self.limits[0])
            if speed_xy > max_xy:
                v_xy = v_xy * (max_xy / speed_xy)
            vz = float(np.clip(kp_z * err[2], -self.limits[2], self.limits[2]))

            cmd = np.array([v_xy[0], v_xy[1], vz, 0.0], dtype=np.float64)
            chunk[i] = np.clip(cmd, -self.limits, self.limits)
            p_sim = p_sim + cmd[:3] * self.dt_action

        return chunk, think
