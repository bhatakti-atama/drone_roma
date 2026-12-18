"""Checkpoint 3 verification: privileged expert >= 95% success across all 3 task families."""

from __future__ import annotations

import numpy as np

from sim.env import DroneRoomEnv, load_sim_config
from sim.expert import PrivilegedExpert
from sim.tasks import TaskMonitor, sample_task


def test_privileged_expert_all_three_families() -> None:
    cfg = load_sim_config()
    families = ["go_to_pad", "obstacle_avoid", "sequential_2pad"]
    episodes_per_family = 10

    with DroneRoomEnv(cfg=cfg, enable_rendering=False, seed=100) as env:
        total_ok = 0
        total_eps = 0
        for fam_idx, fam in enumerate(families):
            fam_ok = 0
            for ep in range(episodes_per_family):
                ep_seed = 1000 + fam_idx * 100 + ep
                rng = np.random.default_rng(ep_seed)
                task = sample_task(cfg, rng, task_type=fam)
                obs = env.reset(layout=task.layout, seed=ep_seed)
                monitor = TaskMonitor(cfg, task)
                expert = PrivilegedExpert(cfg, task)

                # Schedule mid-flight perturbation on ~35% of episodes
                perturb_step = int(rng.integers(10, 26)) if rng.random() < 0.35 else -1

                for step_idx in range(cfg["tasks"]["max_policy_steps"]):
                    if step_idx == perturb_step:
                        ang = float(rng.uniform(0.0, 2.0 * np.pi))
                        mag = float(rng.uniform(0.25, 0.40))
                        dv = np.array([mag * np.cos(ang), mag * np.sin(ang), 0.0], dtype=np.float64)
                        env.apply_velocity_impulse(dv)
                        expert.notify_perturbation(dv)

                    chunk, think = expert.act(obs["state"], monitor, step_idx)
                    if think is not None:
                        # Telegraphic <think> budget: <= 15 whitespace-separated words
                        assert len(think.split()) <= 12, f"Think too long: {think}"

                    obs, info = env.step_chunk(chunk)
                    status = monitor.update(obs["state"], info)
                    if status["done"]:
                        break

                if monitor.succeeded:
                    fam_ok += 1
                    total_ok += 1
                total_eps += 1

            fam_rate = fam_ok / episodes_per_family
            assert fam_rate >= 0.90, f"Family {fam} success rate too low: {fam_ok}/{episodes_per_family}"

        overall_rate = total_ok / total_eps
        assert overall_rate >= 0.95, f"Overall expert success rate {overall_rate:.2%} < 95%"
