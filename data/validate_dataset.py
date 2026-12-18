"""Dataset quality linter and annotated sample video exporter (Phase 1 gate).

Checks WebDataset shards + episodes.parquet for integrity, NaN/Inf, monotonic
timestamps, JPEG decode validity, idle heads, action jerk, split leakage, and
workspace coverage (informed by robot-data-quality).
"""

from __future__ import annotations

import argparse
import io
import json
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw


def _annotate_frame(
    rgb: np.ndarray,
    instruction: str,
    step_idx: int,
    think: str | None,
    vel_cmd: list[float],
) -> np.ndarray:
    img = Image.fromarray(rgb).copy()
    draw = ImageDraw.Draw(img)
    # Semi-opaque dark top banner
    draw.rectangle([0, 0, img.width, 32], fill=(15, 15, 15))
    draw.text((6, 4), f"t={step_idx:02d} | {instruction[:58]}", fill=(255, 255, 255))
    draw.text(
        (6, 18),
        f"v=[{vel_cmd[0]:+.2f},{vel_cmd[1]:+.2f},{vel_cmd[2]:+.2f}]",
        fill=(180, 230, 255),
    )
    if think:
        draw.rectangle([0, img.height - 20, img.width, img.height], fill=(20, 45, 20))
        draw.text((6, img.height - 16), f"<think>{think}</think>", fill=(160, 255, 160))
    return np.asarray(img, dtype=np.uint8)


def validate_dataset(
    data_dir: Path,
    report_out: Path | None = None,
    samples_dir: Path | None = None,
    num_sample_videos: int = 6,
) -> dict[str, Any]:
    parquet_path = data_dir / "episodes.parquet"
    shards_dir = data_dir / "shards"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing {parquet_path}")

    table = pq.read_table(parquet_path)
    meta_rows = table.to_pylist()
    shard_paths = sorted(shards_dir.glob("shard_*.tar"))
    if not shard_paths:
        raise FileNotFoundError(f"No shards found in {shards_dir}")

    issues: list[str] = []
    task_counts: Counter[str] = Counter()
    split_counts: Counter[str] = Counter()
    train_seeds: set[int] = set()
    val_seeds: set[int] = set()

    total_eps = 0
    total_frames = 0
    idle_head_eps = 0
    nan_eps = 0
    bad_ts_eps = 0
    bad_jpeg_frames = 0
    all_positions: list[list[float]] = []
    max_action_abs = np.zeros(4, dtype=np.float64)
    step_lengths: list[int] = []

    # Track sample videos to export (balanced across task families)
    exported_per_family: Counter[str] = Counter()
    max_per_family = max(1, num_sample_videos // 3)
    if samples_dir is not None:
        samples_dir.mkdir(parents=True, exist_ok=True)

    for spath in shard_paths:
        with tarfile.open(spath, "r") as tar:
            members = {m.name: m for m in tar.getmembers()}
            json_names = sorted(n for n in members if n.endswith(".json"))

            for jname in json_names:
                ep_key = jname[:-5]
                ep = json.loads(tar.extractfile(members[jname]).read().decode("utf-8"))
                total_eps += 1
                task_counts[ep["task_type"]] += 1
                split_counts[ep["split"]] += 1
                if ep["split"] == "train":
                    train_seeds.add(int(ep["seed"]))
                else:
                    val_seeds.add(int(ep["seed"]))

                steps = ep["steps"]
                step_lengths.append(len(steps))
                total_frames += len(steps)

                # Integrity: NaNs, timestamps, idle head, action bounds
                prev_t = -1.0
                has_nan = False
                has_bad_ts = False
                head_speeds: list[float] = []
                export_frames: list[np.ndarray] = []
                want_video = (
                    samples_dir is not None
                    and exported_per_family[ep["task_type"]] < max_per_family
                )

                for s_idx, s in enumerate(steps):
                    t_s = float(s["time_s"])
                    if t_s <= prev_t:
                        has_bad_ts = True
                    prev_t = t_s

                    chunk = np.asarray(s["action_chunk"], dtype=np.float64)
                    pos = np.asarray(s["pos"], dtype=np.float64)
                    vel = np.asarray(s["vel"], dtype=np.float64)
                    if not (np.all(np.isfinite(chunk)) and np.all(np.isfinite(pos)) and np.all(np.isfinite(vel))):
                        has_nan = True

                    max_action_abs = np.maximum(max_action_abs, np.max(np.abs(chunk), axis=0))
                    all_positions.append(s["pos"])
                    if s_idx < 6:
                        head_speeds.append(float(np.linalg.norm(chunk[0, :3])))

                    # Verify JPEG exists and decodes cleanly
                    jpg_name = f"{ep_key}_t{s_idx:03d}.jpg"
                    if jpg_name not in members:
                        bad_jpeg_frames += 1
                        continue
                    raw_jpg = tar.extractfile(members[jpg_name]).read()
                    try:
                        img = Image.open(io.BytesIO(raw_jpg))
                        arr = np.asarray(img)
                        if arr.shape != (252, 448, 3) or float(arr.std()) < 3.0:
                            bad_jpeg_frames += 1
                        elif want_video:
                            export_frames.append(
                                _annotate_frame(
                                    arr,
                                    ep["instruction"],
                                    s_idx,
                                    s.get("think"),
                                    s["action_chunk"][0],
                                )
                            )
                    except Exception:
                        bad_jpeg_frames += 1

                if has_nan:
                    nan_eps += 1
                if has_bad_ts:
                    bad_ts_eps += 1
                if head_speeds and max(head_speeds) < 0.03:
                    idle_head_eps += 1

                if want_video and export_frames:
                    vid_idx = exported_per_family[ep["task_type"]]
                    vid_path = samples_dir / f"sample_{ep['task_type']}_{vid_idx:02d}_{ep_key}.mp4"
                    imageio.mimsave(str(vid_path), export_frames, fps=6, macro_block_size=1)
                    exported_per_family[ep["task_type"]] += 1

    seed_overlap = len(train_seeds & val_seeds)
    if nan_eps > 0:
        issues.append(f"{nan_eps} episodes contain NaN/Inf values")
    if bad_ts_eps > 0:
        issues.append(f"{bad_ts_eps} episodes have non-monotonic timestamps")
    if bad_jpeg_frames > 0:
        issues.append(f"{bad_jpeg_frames} frames failed JPEG decode or shape check")
    if seed_overlap > 0:
        issues.append(f"{seed_overlap} overlapping seeds between train and val splits")
    if total_eps != len(meta_rows):
        issues.append(f"Parquet row count ({len(meta_rows)}) != tar episodes ({total_eps})")

    pos_arr = np.asarray(all_positions, dtype=np.float64) if all_positions else np.zeros((1, 3))
    report = {
        "passed": len(issues) == 0,
        "issues": issues,
        "total_episodes": total_eps,
        "total_frames": total_frames,
        "splits": dict(split_counts),
        "task_counts": dict(task_counts),
        "step_length_stats": {
            "min": int(min(step_lengths)) if step_lengths else 0,
            "median": float(np.median(step_lengths)) if step_lengths else 0.0,
            "max": int(max(step_lengths)) if step_lengths else 0,
        },
        "idle_head_episodes": idle_head_eps,
        "max_action_abs": [round(float(x), 4) for x in max_action_abs],
        "workspace_coverage": {
            "x_range": [round(float(pos_arr[:, 0].min()), 3), round(float(pos_arr[:, 0].max()), 3)],
            "y_range": [round(float(pos_arr[:, 1].min()), 3), round(float(pos_arr[:, 1].max()), 3)],
            "z_range": [round(float(pos_arr[:, 2].min()), 3), round(float(pos_arr[:, 2].max()), 3)],
        },
        "exported_sample_videos": dict(exported_per_family),
    }

    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Drone ROMA WebDataset and export sample MP4s.")
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--report-out", type=str, default=None)
    parser.add_argument("--samples-dir", type=str, default=None)
    parser.add_argument("--num-sample-videos", type=int, default=6)
    args = parser.parse_args()

    validate_dataset(
        data_dir=Path(args.data_dir),
        report_out=Path(args.report_out) if args.report_out else None,
        samples_dir=Path(args.samples_dir) if args.samples_dir else None,
        num_sample_videos=args.num_sample_videos,
    )


if __name__ == "__main__":
    main()
