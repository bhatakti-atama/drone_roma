"""3-family indoor drone task suite and episode progress monitor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sim.scene_builder import PAD_COLORS, SceneLayout

COLOR_LIST = tuple(PAD_COLORS.keys())

GO_TO_PAD_TEMPLATES = (
    "Fly to the {c1} landing pad and hover above it.",
    "Go to the {c1} pad and hold hover.",
    "Navigate to the {c1} pad and hover steadily.",
)

OBSTACLE_AVOID_TEMPLATES = (
    "Fly around the obstacle to the {c1} landing pad and hover.",
    "Avoid the pillar and hover above the {c1} pad.",
    "Detour around the obstacle to reach the {c1} pad.",
)

SEQUENTIAL_2PAD_TEMPLATES = (
    "Fly to the {c1} pad first, then fly to the {c2} pad and hover.",
    "Visit the {c1} landing pad, then go to the {c2} pad.",
    "First hover over the {c1} pad, then move to the {c2} pad.",
)


@dataclass
class TaskSpec:
    task_type: str  # "go_to_pad" | "obstacle_avoid" | "sequential_2pad"
    instruction: str
    target_colors: list[str]
    layout: SceneLayout
    target_hover_z: float = 0.50


def _sample_non_overlapping_pads(
    rng: np.random.Generator,
    num_pads: int = 4,
    xy_bound: float = 0.78,
    min_dist: float = 0.52,
) -> dict[str, np.ndarray]:
    chosen_colors = list(rng.choice(COLOR_LIST, size=num_pads, replace=False))
    positions: dict[str, np.ndarray] = {}
    pts: list[np.ndarray] = []

    for color in chosen_colors:
        for _ in range(200):
            cand = rng.uniform(-xy_bound, xy_bound, size=2)
            if all(np.linalg.norm(cand - p) >= min_dist for p in pts):
                pts.append(cand)
                positions[str(color)] = np.array([cand[0], cand[1], 0.0], dtype=np.float64)
                break
        else:
            # Deterministic grid fallback if random rejection gets tight
            idx = len(pts)
            gx = -0.55 if idx % 2 == 0 else 0.55
            gy = 0.55 if idx < 2 else -0.55
            cand = np.array([gx, gy], dtype=np.float64)
            pts.append(cand)
            positions[str(color)] = np.array([gx, gy, 0.0], dtype=np.float64)

    return positions


def _sample_drone_start(
    rng: np.random.Generator,
    first_pad_xy: np.ndarray,
    xy_bound: float = 0.75,
    min_dist_to_target: float = 0.65,
) -> np.ndarray:
    z0 = float(rng.uniform(0.42, 0.62))
    for _ in range(200):
        xy = rng.uniform(-xy_bound, xy_bound, size=2)
        if np.linalg.norm(xy - first_pad_xy) >= min_dist_to_target:
            return np.array([xy[0], xy[1], z0], dtype=np.float64)
    # Fallback opposite corner
    xy = np.clip(-first_pad_xy, -xy_bound, xy_bound)
    return np.array([xy[0], xy[1], z0], dtype=np.float64)


def sample_task(
    cfg: dict[str, Any],
    rng: np.random.Generator,
    task_type: str | None = None,
) -> TaskSpec:
    """Sample a randomized TaskSpec from the 3-family Tier 1 suite."""
    if task_type is None:
        weights = cfg["tasks"]["weights"]
        families = ["go_to_pad", "obstacle_avoid", "sequential_2pad"]
        probs = np.array([weights[f] for f in families], dtype=np.float64)
        probs = probs / probs.sum()
        task_type = str(rng.choice(families, p=probs))

    num_pads = int(rng.choice([3, 4]))
    pad_positions = _sample_non_overlapping_pads(rng, num_pads=num_pads)
    available_colors = list(pad_positions.keys())

    obstacles: list[tuple[np.ndarray, np.ndarray]] = []

    if task_type == "go_to_pad":
        c1 = str(rng.choice(available_colors))
        target_colors = [c1]
        drone_start = _sample_drone_start(rng, pad_positions[c1][:2])
        tmpl = str(rng.choice(GO_TO_PAD_TEMPLATES))
        instruction = tmpl.format(c1=c1)

    elif task_type == "obstacle_avoid":
        c1 = str(rng.choice(available_colors))
        target_colors = [c1]
        pad_xy = pad_positions[c1][:2]
        # Need enough distance (>= 0.90 m) to place a pillar cleanly in between
        drone_start = _sample_drone_start(rng, pad_xy, min_dist_to_target=0.90)
        start_xy = drone_start[:2]
        seg = pad_xy - start_xy
        seg_len = float(np.linalg.norm(seg))
        seg_dir = seg / max(seg_len, 1e-6)
        perp = np.array([-seg_dir[1], seg_dir[0]], dtype=np.float64)

        # Place main blocking pillar near midpoint with slight lateral offset
        t_frac = float(rng.uniform(0.42, 0.58))
        lat_off = float(rng.uniform(-0.07, 0.07))
        obs_xy = start_xy + t_frac * seg + lat_off * perp
        obs_xy = np.clip(obs_xy, -0.60, 0.60)
        hx = float(rng.uniform(0.10, 0.13))
        hy = float(rng.uniform(0.10, 0.13))
        hz = 0.55
        obstacles.append(
            (
                np.array([obs_xy[0], obs_xy[1], hz], dtype=np.float64),
                np.array([hx, hy, hz], dtype=np.float64),
            )
        )

        # Optional 2nd non-blocking background obstacle (30% chance)
        if rng.random() < 0.30:
            for _ in range(50):
                o2 = rng.uniform(-0.75, 0.75, size=2)
                if (
                    np.linalg.norm(o2 - start_xy) > 0.45
                    and np.linalg.norm(o2 - pad_xy) > 0.45
                    and np.linalg.norm(o2 - obs_xy) > 0.55
                ):
                    obstacles.append(
                        (
                            np.array([o2[0], o2[1], 0.50], dtype=np.float64),
                            np.array([0.11, 0.11, 0.50], dtype=np.float64),
                        )
                    )
                    break

        tmpl = str(rng.choice(OBSTACLE_AVOID_TEMPLATES))
        instruction = tmpl.format(c1=c1)

    elif task_type == "sequential_2pad":
        pair = rng.choice(available_colors, size=2, replace=False)
        c1, c2 = str(pair[0]), str(pair[1])
        target_colors = [c1, c2]
        drone_start = _sample_drone_start(rng, pad_positions[c1][:2], min_dist_to_target=0.55)
        tmpl = str(rng.choice(SEQUENTIAL_2PAD_TEMPLATES))
        instruction = tmpl.format(c1=c1, c2=c2)

    else:
        raise ValueError(f"Unknown task_type: {task_type}")

    layout = SceneLayout(
        drone_start_pos=drone_start,
        pad_positions=pad_positions,
        obstacles=obstacles,
    )
    return TaskSpec(
        task_type=task_type,
        instruction=instruction,
        target_colors=target_colors,
        layout=layout,
        target_hover_z=0.50,
    )


class TaskMonitor:
    """Evaluates sub-goal progression, hover dwell, success, and failure."""

    def __init__(self, cfg: dict[str, Any], task: TaskSpec) -> None:
        t = cfg["tasks"]
        self.task = task
        self.xy_tol = float(t["hover_xy_tol_m"])
        self.z_min, self.z_max = float(t["hover_z_range_m"][0]), float(t["hover_z_range_m"][1])
        self.speed_tol = float(t["hover_speed_tol_ms"])
        self.final_dwell = int(t["hover_dwell_steps"])
        self.subgoal_dwell = int(t["subgoal_dwell_steps"])
        self.max_steps = int(t["max_policy_steps"])

        self.subgoal_idx = 0
        self.dwell_count = 0
        self.steps = 0
        self.succeeded = False
        self.failed = False
        self.fail_reason: str | None = None

    @property
    def active_color(self) -> str:
        idx = min(self.subgoal_idx, len(self.task.target_colors) - 1)
        return self.task.target_colors[idx]

    @property
    def active_pad_pos(self) -> np.ndarray:
        return self.task.layout.pad_positions[self.active_color]

    def update(self, state: dict[str, np.ndarray], env_info: dict[str, Any]) -> dict[str, Any]:
        """Advance monitor by 1 policy step (6 Hz). Returns status dict."""
        self.steps += 1
        subgoal_switched = False

        if env_info.get("collided", False):
            self.failed = True
            self.fail_reason = "collision"
        elif env_info.get("out_of_bounds", False):
            self.failed = True
            self.fail_reason = "out_of_bounds"

        if not self.failed and not self.succeeded:
            pos = state["pos"]
            vel = state["vel"]
            pad_xy = self.active_pad_pos[:2]
            xy_dist = float(np.linalg.norm(pos[:2] - pad_xy))
            speed = float(np.linalg.norm(vel))
            in_zone = (
                xy_dist <= self.xy_tol
                and self.z_min <= pos[2] <= self.z_max
                and speed <= self.speed_tol
            )

            if in_zone:
                self.dwell_count += 1
            else:
                self.dwell_count = 0

            is_last = self.subgoal_idx == len(self.task.target_colors) - 1
            req_dwell = self.final_dwell if is_last else self.subgoal_dwell

            if self.dwell_count >= req_dwell:
                if is_last:
                    self.succeeded = True
                else:
                    self.subgoal_idx += 1
                    self.dwell_count = 0
                    subgoal_switched = True

            if not self.succeeded and self.steps >= self.max_steps:
                self.failed = True
                self.fail_reason = "timeout"

        return {
            "done": self.succeeded or self.failed,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "fail_reason": self.fail_reason,
            "subgoal_idx": self.subgoal_idx,
            "subgoal_switched": subgoal_switched,
            "dwell_count": self.dwell_count,
        }
