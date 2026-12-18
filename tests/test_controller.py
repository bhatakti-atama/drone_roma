"""Checkpoint 1 & 2 verification tests: 240 Hz PID stability, velocity tracking, and rendering."""

from __future__ import annotations

import copy
import numpy as np

from sim.env import DroneRoomEnv, load_sim_config
from sim.scene_builder import SceneLayout


def _no_dr_cfg() -> dict:
    cfg = copy.deepcopy(load_sim_config())
    cfg["domain_randomization"]["enabled"] = False
    return cfg


def test_exact_6hz_timing_and_hover_stability() -> None:
    cfg = _no_dr_cfg()
    start_pos = np.array([0.0, 0.0, 0.60], dtype=np.float64)
    layout = SceneLayout(drone_start_pos=start_pos, pad_positions={}, obstacles=[])

    with DroneRoomEnv(cfg=cfg, enable_rendering=False, seed=0) as env:
        obs = env.reset(layout=layout)
        zero_chunk = np.zeros((5, 4), dtype=np.float64)
        for _ in range(30):  # 30 chunks @ 6 Hz = 5.0 s
            obs, info = env.step_chunk(zero_chunk)
            assert not info["collided"]
            assert not info["out_of_bounds"]

        assert abs(obs["time_s"] - 5.0) < 1e-6, f"Expected exact 5.0 s, got {obs['time_s']}"
        drift = float(np.linalg.norm(obs["state"]["pos"] - start_pos))
        assert drift < 0.02, f"Hover drift too large: {drift:.4f} m"


def test_velocity_step_tracking() -> None:
    cfg = _no_dr_cfg()
    targets = [
        np.array([0.40, 0.0, 0.0, 0.0]),
        np.array([0.0, 0.40, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.25, 0.0]),
    ]
    for target in targets:
        layout = SceneLayout(
            drone_start_pos=np.array([-0.2, -0.2, 0.50], dtype=np.float64),
            pad_positions={},
            obstacles=[],
        )
        with DroneRoomEnv(cfg=cfg, enable_rendering=False, seed=0) as env:
            env.reset(layout=layout)
            chunk = np.tile(target, (5, 1))
            for _ in range(9):  # 1.5 s @ 6 Hz
                obs, _ = env.step_chunk(chunk)
            vel_err = float(np.linalg.norm(obs["state"]["vel"] - target[:3]))
            assert vel_err < 0.05, f"Target {target[:3]}: steady-state vel err {vel_err:.4f} m/s"


def test_headless_render_448x252() -> None:
    cfg = _no_dr_cfg()
    with DroneRoomEnv(cfg=cfg, enable_rendering=True, seed=0) as env:
        obs = env.reset()
        rgb = obs["rgb"]
        assert rgb is not None
        assert rgb.shape == (252, 448, 3)
        assert rgb.dtype == np.uint8
        assert rgb.std() > 5.0, "Rendered image looks blank/flat"
