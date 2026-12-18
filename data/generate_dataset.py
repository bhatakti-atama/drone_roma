"""Parallel headless MuJoCo (EGL) WebDataset generator for Drone ROMA.

Each worker process initializes one DroneRoomEnv + mujoco.Renderer and writes
100-episode WebDataset .tar shards with 448x252 JPEGs (quality=92, subsampling=0).

Usage:
  uv run python -m data.generate_dataset --num-episodes 30 --workers 2 --out-dir data_local/smoke
"""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image


def _encode_jpeg(rgb: np.ndarray, quality: int = 92, subsampling: int = 0) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    return buf.getvalue()


def _generate_shard(task_args: tuple[int, int, int, str, str | None, int]) -> dict[str, Any]:
    """Worker entrypoint: generate one WebDataset shard of `shard_size` valid episodes."""
    shard_idx, start_ep_id, shard_size, out_dir_str, cfg_path, base_seed = task_args

    # Ensure MUJOCO_GL is set before importing mujoco in spawned workers
    if "MUJOCO_GL" not in os.environ and "DISPLAY" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"

    from sim.env import DroneRoomEnv, load_sim_config
    from sim.expert import PrivilegedExpert
    from sim.tasks import TaskMonitor, sample_task

    cfg = load_sim_config(cfg_path)
    out_dir = Path(out_dir_str)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_name = f"shard_{shard_idx:04d}.tar"
    shard_path = shards_dir / shard_name

    jpeg_q = int(cfg["camera"]["jpeg_quality"])
    jpeg_sub = int(cfg["camera"]["jpeg_subsampling"])
    max_steps = int(cfg["tasks"]["max_policy_steps"])
    perturb_prob = float(cfg["tasks"]["perturbation_prob"])
    p_lo, p_hi = cfg["tasks"]["perturbation_vel_range_ms"]

    records: list[dict[str, Any]] = []
    attempts = 0
    failures = 0

    with (
        DroneRoomEnv(cfg=cfg, enable_rendering=True, seed=base_seed + shard_idx) as env,
        tarfile.open(shard_path, "w") as tar,
    ):
        ep_offset = 0
        seed_cursor = base_seed + shard_idx * 100_000
        while ep_offset < shard_size:
            attempts += 1
            ep_seed = seed_cursor
            seed_cursor += 1
            rng = np.random.default_rng(ep_seed)

            task = sample_task(cfg, rng)
            obs = env.reset(layout=task.layout, seed=ep_seed)
            monitor = TaskMonitor(cfg, task)
            expert = PrivilegedExpert(cfg, task)

            will_perturb = bool(rng.random() < perturb_prob)
            perturb_step = int(rng.integers(10, 28)) if will_perturb else -1
            perturbed_flag = False

            frames_jpeg: list[bytes] = []
            steps_meta: list[dict[str, Any]] = []

            for step_idx in range(max_steps):
                if step_idx == perturb_step:
                    ang = float(rng.uniform(0.0, 2.0 * np.pi))
                    mag = float(rng.uniform(p_lo, p_hi))
                    dv = np.array([mag * np.cos(ang), mag * np.sin(ang), 0.0], dtype=np.float64)
                    env.apply_velocity_impulse(dv)
                    expert.notify_perturbation(dv)
                    perturbed_flag = True

                rgb = obs["rgb"]
                assert rgb is not None
                frames_jpeg.append(_encode_jpeg(rgb, quality=jpeg_q, subsampling=jpeg_sub))

                chunk, think = expert.act(obs["state"], monitor, step_idx)
                next_obs, info = env.step_chunk(chunk)
                status = monitor.update(next_obs["state"], info)

                steps_meta.append(
                    {
                        "step": step_idx,
                        "time_s": round(float(obs["time_s"]), 6),
                        "pos": [round(float(x), 5) for x in obs["state"]["pos"]],
                        "vel": [round(float(x), 5) for x in obs["state"]["vel"]],
                        "action_chunk": np.round(chunk, 5).tolist(),
                        "think": think,
                        "done": bool(status["succeeded"]),
                    }
                )
                obs = next_obs
                if status["done"]:
                    break

            if not monitor.succeeded:
                failures += 1
                if attempts > shard_size * 3 and failures > shard_size:
                    raise RuntimeError(
                        f"Shard {shard_idx}: expert failure rate too high ({failures}/{attempts})"
                    )
                continue

            ep_id = start_ep_id + ep_offset
            # Deterministic episode-level 95/5 train/val split (zero leakage)
            split = "val" if (ep_id % 20 == 0) else "train"
            ep_key = f"ep_{ep_id:06d}"

            ep_payload = {
                "episode_id": ep_id,
                "seed": ep_seed,
                "split": split,
                "task_type": task.task_type,
                "instruction": task.instruction,
                "target_colors": task.target_colors,
                "num_steps": len(steps_meta),
                "perturbed": perturbed_flag,
                "dr_info": env.dr_info,
                "steps": steps_meta,
            }
            json_bytes = json.dumps(ep_payload).encode("utf-8")
            jinfo = tarfile.TarInfo(name=f"{ep_key}.json")
            jinfo.size = len(json_bytes)
            tar.addfile(jinfo, io.BytesIO(json_bytes))

            for t_idx, jpg_bytes in enumerate(frames_jpeg):
                finfo = tarfile.TarInfo(name=f"{ep_key}_t{t_idx:03d}.jpg")
                finfo.size = len(jpg_bytes)
                tar.addfile(finfo, io.BytesIO(jpg_bytes))

            records.append(
                {
                    "episode_id": ep_id,
                    "shard": shard_name,
                    "split": split,
                    "task_type": task.task_type,
                    "instruction": task.instruction,
                    "num_steps": len(steps_meta),
                    "num_thinks": sum(1 for s in steps_meta if s["think"] is not None),
                    "perturbed": perturbed_flag,
                    "seed": ep_seed,
                    "succeeded": True,
                }
            )
            ep_offset += 1

    return {
        "shard_idx": shard_idx,
        "shard_name": shard_name,
        "records": records,
        "attempts": attempts,
        "failures": failures,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MuJoCo Drone ROMA WebDataset shards.")
    parser.add_argument("--num-episodes", type=int, default=5000)
    parser.add_argument("--shard-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Plan shards
    tasks: list[tuple[int, int, int, str, str | None, int]] = []
    ep_cursor = 0
    shard_idx = 0
    while ep_cursor < args.num_episodes:
        sz = min(args.shard_size, args.num_episodes - ep_cursor)
        tasks.append((shard_idx, ep_cursor, sz, str(out_dir), args.config, args.seed))
        ep_cursor += sz
        shard_idx += 1

    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    num_workers = max(1, min(args.workers, len(tasks)))
    print(
        f"Generating {args.num_episodes} episodes across {len(tasks)} shard(s) "
        f"with {num_workers} worker(s) -> {out_dir}"
    )

    all_records: list[dict[str, Any]] = []
    total_attempts = 0
    total_failures = 0

    if num_workers == 1:
        results = [_generate_shard(t) for t in tasks]
    else:
        with ctx.Pool(processes=num_workers) as pool:
            results = list(pool.imap_unordered(_generate_shard, tasks))

    for res in sorted(results, key=lambda r: r["shard_idx"]):
        all_records.extend(res["records"])
        total_attempts += res["attempts"]
        total_failures += res["failures"]

    all_records.sort(key=lambda r: r["episode_id"])
    table = pa.Table.from_pylist(all_records)
    parquet_path = out_dir / "episodes.parquet"
    pq.write_table(table, parquet_path)

    elapsed = time.perf_counter() - t0
    drop_rate = total_failures / max(total_attempts, 1)
    total_frames = sum(r["num_steps"] for r in all_records)
    print(
        f"Done in {elapsed:.1f}s: {len(all_records)} valid episodes ({total_frames} frames), "
        f"drop_rate={drop_rate:.2%} ({total_failures}/{total_attempts}), "
        f"throughput={total_frames / max(elapsed, 1e-6):.1f} frames/s"
    )
    if drop_rate > 0.05:
        print(f"WARNING: Expert drop rate {drop_rate:.2%} exceeds 5% threshold!")


if __name__ == "__main__":
    main()
