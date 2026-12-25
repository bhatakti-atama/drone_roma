"""Round-1 Synthetic DAgger collector: policy rollouts relabeled by PrivilegedExpert.

Rolls out the current VLM policy in MuJoCo across all 3 task families (using the
fixed Z-PID controller and milestone-only Memory:), queries PrivilegedExpert at
every visited state (including overshoots & drifts), and saves corrective
trajectories in the exact Phase 1 WebDataset .tar + episodes.parquet format.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import tarfile
import time
from pathlib import Path
from typing import Any

if "MUJOCO_GL" not in os.environ and "DISPLAY" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    StoppingCriteriaList,
)

from data.tokenizer import SYSTEM_PROMPT, MuLawActionTokenizer, load_tokenizer_config
from data.window_dataset import build_window_prompt_ids, extract_memory_milestone
from eval.eval_closed_loop import _StopOnSubsequence, resolve_model_dir
from eval.parser import parse_generated_step
from sim.env import DroneRoomEnv, load_sim_config
from sim.expert import PrivilegedExpert, _dir_phrase
from sim.tasks import TaskMonitor, sample_task


def _encode_jpeg(rgb: np.ndarray, quality: int = 92, subsampling: int = 0) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    return buf.getvalue()


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Round-1 Synthetic DAgger episodes in MuJoCo.")
    parser.add_argument("--model-repo", type=str, default="bhataktiAtama/drone-roma-qwen25vl-3b")
    parser.add_argument("--subdir", type=str, default="merged_bf16_v2")
    parser.add_argument("--cache-dir", type=str, default="checkpoints/dagger_policy")
    parser.add_argument("--sim-config", type=str, default="configs/sim_default.yaml")
    parser.add_argument("--out-dir", type=str, default="data_dagger")
    parser.add_argument("--episodes-per-family", type=int, default=40)
    parser.add_argument(
        "--family-counts",
        type=str,
        default=None,
        help="Optional per-family counts, e.g. 'go_to_pad:10,obstacle_avoid:35,sequential_2pad:35'",
    )
    parser.add_argument("--expert-mix-prob", type=float, default=0.15, help="Beta probability of stepping expert")
    parser.add_argument("--backend", type=str, choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    parser.add_argument("--seed-base", type=int, default=500_000)
    args = parser.parse_args()

    model_dir = resolve_model_dir(args.model_repo, args.subdir, Path(args.cache_dir))
    tok_cfg_path = model_dir / "tokenizer.yaml"
    action_tok = MuLawActionTokenizer(
        load_tokenizer_config(tok_cfg_path) if tok_cfg_path.exists() else None
    )
    sim_cfg = load_sim_config(args.sim_config)
    train_w = int(sim_cfg["camera"]["train_width"])
    train_h = int(sim_cfg["camera"]["train_height"])
    jpeg_q = int(sim_cfg["camera"]["jpeg_quality"])
    jpeg_sub = int(sim_cfg["camera"]["jpeg_subsampling"])
    max_steps = int(sim_cfg["tasks"]["max_policy_steps"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading DAgger rollout policy from {model_dir} on {device} (backend={args.backend})...")
    vllm_sampling = None
    if args.backend == "vllm":
        from vllm import LLM, SamplingParams

        processor = None
        model = LLM(
            model=str(model_dir),
            dtype=args.dtype,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=512,
            max_num_seqs=1,
            limit_mm_per_prompt={"image": 2},
            mm_processor_kwargs={"min_pixels": 28 * 28, "max_pixels": train_w * train_h},
            trust_remote_code=False,
        )
        vllm_sampling = SamplingParams(
            temperature=0.0,
            max_tokens=56,
            stop=["</act>"],
            include_stop_str_in_output=True,
        )
        tokenizer = model.get_tokenizer()
        merge_sq = 4
    else:
        processor = AutoProcessor.from_pretrained(str(model_dir))
        try:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(model_dir),
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                use_kernels=False,
            )
        except TypeError:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                str(model_dir),
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
        if hasattr(model, "use_kernels"):
            model.use_kernels = False
        model.to(device)
        model.eval()
        tokenizer = processor.tokenizer
        merge_sq = int(getattr(processor.image_processor, "merge_size", 2)) ** 2

    vision_start_id = int(tokenizer.convert_tokens_to_ids("<|vision_start|>"))
    image_pad_id = int(tokenizer.convert_tokens_to_ids("<|image_pad|>"))
    vision_end_id = int(tokenizer.convert_tokens_to_ids("<|vision_end|>"))
    stop_act_end = list(tokenizer.encode("</act>", add_special_tokens=False))

    out_dir = Path(args.out_dir)
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_name = "shard_0000.tar"
    shard_path = shards_dir / shard_name

    if args.family_counts:
        family_plan: list[tuple[str, int]] = []
        for item in args.family_counts.split(","):
            name, cnt = item.strip().split(":")
            family_plan.append((name.strip(), int(cnt.strip())))
    else:
        family_plan = [
            ("go_to_pad", args.episodes_per_family),
            ("obstacle_avoid", args.episodes_per_family),
            ("sequential_2pad", args.episodes_per_family),
        ]

    records: list[dict[str, Any]] = []
    ep_id = 0
    total_frames = 0
    t0 = time.perf_counter()

    with (
        DroneRoomEnv(cfg=sim_cfg, enable_rendering=True, seed=args.seed_base) as env,
        tarfile.open(shard_path, "w") as tar,
    ):
        for fam_idx, (fam, fam_eps) in enumerate(family_plan):
            for ep_i in range(fam_eps):
                ep_seed = args.seed_base + fam_idx * 10_000 + ep_i
                rng = np.random.default_rng(ep_seed)
                task = sample_task(sim_cfg, rng, task_type=fam)
                obs = env.reset(layout=task.layout, seed=ep_seed)
                monitor = TaskMonitor(sim_cfg, task)
                expert = PrivilegedExpert(sim_cfg, task)

                policy_milestones: list[str] = []
                stuck_after_subgoal = 0
                prev_pil: Image.Image | None = None
                frames_jpeg: list[bytes] = []
                steps_meta: list[dict[str, Any]] = []

                for step_idx in range(max_steps):
                    rgb = obs["rgb"]
                    assert rgb is not None
                    pil_im = Image.fromarray(rgb).resize((train_w, train_h), Image.Resampling.BILINEAR)

                    # Snapshot the EXACT Memory: seen by the policy at this state
                    prompt_milestones = list(policy_milestones)

                    # 1. Query privileged expert at the ACTUAL visited state (DAgger label!)
                    expert_chunk, expert_think = expert.act(obs["state"], monitor, step_idx)
                    label_think = expert_think

                    # If Pad 1 is done but policy never emitted "<Color> pad done.",
                    # supervise the EXACT stuck state with the milestone transition <think>!
                    missing_subgoal_ms: str | None = None
                    if monitor.subgoal_idx > 0:
                        prev_color = task.target_colors[monitor.subgoal_idx - 1]
                        expected_ms = f"{prev_color.capitalize()} pad done."
                        if expected_ms not in policy_milestones:
                            missing_subgoal_ms = expected_ms
                            delta_xy = monitor.active_pad_pos[:2] - obs["state"]["pos"][:2]
                            label_think = (
                                f"{prev_color.capitalize()} done; "
                                f"go {monitor.active_color} {_dir_phrase(delta_xy)}."
                            )

                    # 2. Query VLM policy to drive state visitation (with beta expert mixing)
                    if float(rng.random()) < args.expert_mix_prob:
                        exec_chunk = expert_chunk
                        ms_ex = extract_memory_milestone(label_think)
                        if ms_ex and (not policy_milestones or policy_milestones[-1] != ms_ex):
                            policy_milestones.append(ms_ex)
                    else:
                        frames_pair = [prev_pil if prev_pil is not None else pil_im, pil_im]
                        if args.backend == "vllm":
                            mem_str = " | ".join(prompt_milestones[-3:]) if prompt_milestones else "None"
                            prompt_str = (
                                f"{SYSTEM_PROMPT}\nTask: {task.instruction}\nMemory: {mem_str}\n"
                                "<|vision_start|><|image_pad|><|vision_end|>"
                                "<|vision_start|><|image_pad|><|vision_end|>"
                            )
                            outputs = model.generate(
                                {"prompt": prompt_str, "multi_modal_data": {"image": frames_pair}},
                                sampling_params=vllm_sampling,
                                use_tqdm=False,
                            )
                            gen_ids = list(outputs[0].outputs[0].token_ids)
                        else:
                            vis = processor.image_processor(images=frames_pair, return_tensors="pt")
                            pv = vis["pixel_values"].to(device=device, dtype=torch.bfloat16)
                            grid = vis["image_grid_thw"].to(device=device)
                            tpf = int(int(grid[0, 0]) * int(grid[0, 1]) * int(grid[0, 2])) // merge_sq
                            vision_ids = [vision_start_id] + [image_pad_id] * tpf + [vision_end_id]
                            prompt_ids = build_window_prompt_ids(
                                instruction=task.instruction,
                                past_milestones=prompt_milestones,
                                encode_text=lambda s: list(tokenizer.encode(s, add_special_tokens=False)),
                                vision_placeholder_ids=vision_ids,
                            )
                            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                            prompt_len = int(input_ids.shape[1])
                            out_ids = model.generate(
                                input_ids=input_ids,
                                pixel_values=pv,
                                image_grid_thw=grid,
                                max_new_tokens=56,
                                do_sample=False,
                                use_cache=True,
                                stopping_criteria=StoppingCriteriaList([_StopOnSubsequence(stop_act_end, prompt_len)]),
                                pad_token_id=int(tokenizer.eos_token_id),
                            )
                            gen_ids = out_ids[0, prompt_len:].tolist()
                        parsed = parse_generated_step(
                            gen_ids,
                            decode_text=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
                            action_tok=action_tok,
                        )
                        exec_chunk = parsed.chunk
                        ms_pol = extract_memory_milestone(parsed.think)
                        if ms_pol and (not policy_milestones or policy_milestones[-1] != ms_pol):
                            policy_milestones.append(ms_pol)

                    prev_pil = pil_im

                    # After 3 stuck steps over Pad 1, sync milestone so rollout also explores leg 2!
                    if missing_subgoal_ms is not None and missing_subgoal_ms not in policy_milestones:
                        stuck_after_subgoal += 1
                        if stuck_after_subgoal >= 3:
                            policy_milestones.append(missing_subgoal_ms)
                            stuck_after_subgoal = 0
                    else:
                        stuck_after_subgoal = 0

                    # Record frame + EXACT prompt Memory: + EXPERT corrective label
                    frames_jpeg.append(_encode_jpeg(rgb, quality=jpeg_q, subsampling=jpeg_sub))
                    next_obs, info = env.step_chunk(exec_chunk)
                    status = monitor.update(next_obs["state"], info)

                    steps_meta.append(
                        {
                            "step": step_idx,
                            "time_s": round(float(obs["time_s"]), 6),
                            "pos": [round(float(x), 5) for x in obs["state"]["pos"]],
                            "vel": [round(float(x), 5) for x in obs["state"]["vel"]],
                            "past_milestones": prompt_milestones,
                            "action_chunk": np.round(expert_chunk, 5).tolist(),
                            "think": label_think,
                            "done": bool(status["succeeded"]),
                        }
                    )

                    obs = next_obs
                    if status["done"]:
                        break

                # Save episode into DAgger WebDataset shard (even failed rollouts contain priceless recovery labels!)
                if len(steps_meta) < 3:
                    continue
                ep_key = f"ep_{ep_id:06d}"
                ep_payload = {
                    "episode_id": ep_id,
                    "seed": ep_seed,
                    "split": "train",
                    "task_type": task.task_type,
                    "instruction": task.instruction,
                    "target_colors": task.target_colors,
                    "num_steps": len(steps_meta),
                    "perturbed": False,
                    "dr_info": env.dr_info,
                    "steps": steps_meta,
                }
                jb = json.dumps(ep_payload).encode("utf-8")
                ji = tarfile.TarInfo(name=f"{ep_key}.json")
                ji.size = len(jb)
                tar.addfile(ji, io.BytesIO(jb))
                for t_idx, jpg in enumerate(frames_jpeg):
                    fi = tarfile.TarInfo(name=f"{ep_key}_t{t_idx:03d}.jpg")
                    fi.size = len(jpg)
                    tar.addfile(fi, io.BytesIO(jpg))

                records.append(
                    {
                        "episode_id": ep_id,
                        "shard": shard_name,
                        "split": "train",
                        "task_type": task.task_type,
                        "instruction": task.instruction,
                        "num_steps": len(steps_meta),
                        "num_thinks": sum(1 for s in steps_meta if s["think"] is not None),
                        "perturbed": False,
                        "seed": ep_seed,
                        "succeeded": bool(monitor.succeeded),
                    }
                )
                ep_id += 1
                total_frames += len(steps_meta)

                if (ep_i + 1) % 10 == 0 or (ep_i + 1) == fam_eps:
                    print(
                        f"[DAgger {fam} {ep_i + 1:2d}/{fam_eps}] "
                        f"collected_eps={ep_id} total_frames={total_frames} "
                        f"elapsed={time.perf_counter() - t0:.1f}s"
                    )

    pq.write_table(pa.Table.from_pylist(records), out_dir / "episodes.parquet")
    print(
        f"DAgger collection complete: {ep_id} episodes ({total_frames} corrective steps) "
        f"in {time.perf_counter() - t0:.1f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
