"""Closed-loop MuJoCo evaluation harness for trained Drone ROMA Qwen2.5-VL-3B policy.

Runs held-out randomized episodes across all 3 task families (go_to_pad,
obstacle_avoid, sequential_2pad) with mid-flight velocity perturbations, measures
closed-loop success rate (with 95% Wilson CIs), failure breakdown, and 6 Hz
KV-cached inference latency, and exports annotated rollout MP4 videos.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

# Set headless EGL before importing mujoco
if "MUJOCO_GL" not in os.environ and "DISPLAY" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import imageio.v2 as imageio
import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, StoppingCriteria, StoppingCriteriaList

from data.tokenizer import SYSTEM_PROMPT, MuLawActionTokenizer, load_tokenizer_config
from data.window_dataset import build_window_prompt_ids, extract_memory_milestone
from eval.parser import parse_generated_step, wilson_ci
from sim.env import DroneRoomEnv, load_sim_config
from sim.tasks import TaskMonitor, sample_task


class _StopOnSubsequence(StoppingCriteria):
    """Stop autoregressive decoding as soon as </act> is emitted."""

    def __init__(self, stop_ids: list[int], prompt_len: int) -> None:
        super().__init__()
        self.stop_ids = stop_ids
        self.prompt_len = prompt_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        gen_len = int(input_ids.shape[1]) - self.prompt_len
        if gen_len < len(self.stop_ids):
            return False
        tail = input_ids[0, -len(self.stop_ids) :].tolist()
        return tail == self.stop_ids


def _annotate_frame(
    rgb: np.ndarray,
    instruction: str,
    step_idx: int,
    think: str | None,
    vel_cmd: np.ndarray,
    latency_ms: float,
    status_tag: str = "",
) -> np.ndarray:
    img = Image.fromarray(rgb).copy()
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, img.width, 32], fill=(15, 15, 15))
    draw.text((6, 4), f"t={step_idx:02d} ({latency_ms:.0f}ms) | {instruction[:50]}", fill=(255, 255, 255))
    draw.text(
        (6, 18),
        f"v=[{vel_cmd[0]:+.2f},{vel_cmd[1]:+.2f},{vel_cmd[2]:+.2f}] {status_tag}",
        fill=(180, 230, 255),
    )
    if think:
        draw.rectangle([0, img.height - 20, img.width, img.height], fill=(20, 45, 20))
        draw.text((6, img.height - 16), f"<think>{think}</think>", fill=(160, 255, 160))
    return np.asarray(img, dtype=np.uint8)


def resolve_model_dir(model_ref: str, subdir: str, cache_dir: Path) -> Path:
    """Resolve either a local directory or download a subfolder from HF Hub."""
    local = Path(model_ref)
    if local.exists():
        cand = local / subdir if (local / subdir).exists() else local
        return cand

    token = os.environ.get("HF_TOKEN")
    print(f"Downloading hf://{model_ref} ({subdir}/*) -> {cache_dir} ...")
    snapshot_download(
        repo_id=model_ref,
        repo_type="model",
        allow_patterns=[f"{subdir}/*"],
        local_dir=str(cache_dir),
        token=token,
    )
    return cache_dir / subdir


@torch.no_grad()
def run_closed_loop_episode(
    model: Any,
    processor: Any,
    action_tok: MuLawActionTokenizer,
    env: DroneRoomEnv,
    cfg: dict[str, Any],
    task_type: str,
    ep_seed: int,
    train_w: int,
    train_h: int,
    device: torch.device,
    mode: str = "window2",
    backend: str = "transformers",
    vllm_sampling: Any = None,
    record_video: bool = False,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    rng = np.random.default_rng(ep_seed)
    task = sample_task(cfg, rng, task_type=task_type)
    obs = env.reset(layout=task.layout, seed=ep_seed)
    monitor = TaskMonitor(cfg, task)

    tokenizer = model.get_tokenizer() if backend == "vllm" else processor.tokenizer
    vision_start_id = int(tokenizer.convert_tokens_to_ids("<|vision_start|>"))
    image_pad_id = int(tokenizer.convert_tokens_to_ids("<|image_pad|>"))
    vision_end_id = int(tokenizer.convert_tokens_to_ids("<|vision_end|>"))
    stop_act_end = list(tokenizer.encode("</act>", add_special_tokens=False))
    merge_sq = (
        int(getattr(processor.image_processor, "merge_size", 2)) ** 2
        if processor is not None
        else 4
    )

    # Initialize interleaved token stream or 2-frame + <think>-memory state
    history_ids: list[int] = list(
        tokenizer.encode(f"{SYSTEM_PROMPT}\nTask: {task.instruction}\n", add_special_tokens=False)
    )
    history_pixels: list[torch.Tensor] = []
    history_grids: list[torch.Tensor] = []
    past_thinks: list[str] = []
    prev_pil: Image.Image | None = None

    max_steps = int(cfg["tasks"]["max_policy_steps"])
    perturb_prob = float(cfg["tasks"]["perturbation_prob"])
    p_lo, p_hi = cfg["tasks"]["perturbation_vel_range_ms"]
    will_perturb = bool(rng.random() < perturb_prob)
    perturb_step = int(rng.integers(10, 26)) if will_perturb else -1
    perturbed = False

    latencies_ms: list[float] = []
    think_count = 0
    malformed_count = 0
    video_frames: list[np.ndarray] = []

    for step_idx in range(max_steps):
        if step_idx == perturb_step:
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            mag = float(rng.uniform(p_lo, p_hi))
            dv = np.array([mag * np.cos(ang), mag * np.sin(ang), 0.0], dtype=np.float64)
            env.apply_velocity_impulse(dv)
            perturbed = True

        rgb = obs["rgb"]
        assert rgb is not None

        t0 = time.perf_counter()
        pil_im = Image.fromarray(rgb).resize((train_w, train_h), Image.Resampling.BILINEAR)

        if backend == "vllm":
            frames_pair = [prev_pil if prev_pil is not None else pil_im, pil_im]
            mem_str = " | ".join(past_thinks[-3:]) if past_thinks else "None"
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
            prev_pil = pil_im
        else:
            if mode == "window2":
                frames_pair = [prev_pil if prev_pil is not None else pil_im, pil_im]
                vis = processor.image_processor(images=frames_pair, return_tensors="pt")
                pixel_values = vis["pixel_values"].to(device=device, dtype=torch.bfloat16)
                image_grid_thw = vis["image_grid_thw"].to(device=device)
                tokens_per_frame = int(
                    int(image_grid_thw[0, 0]) * int(image_grid_thw[0, 1]) * int(image_grid_thw[0, 2])
                ) // merge_sq
                vision_ids = [vision_start_id] + [image_pad_id] * tokens_per_frame + [vision_end_id]
                prompt_ids = build_window_prompt_ids(
                    instruction=task.instruction,
                    past_milestones=past_thinks,
                    encode_text=lambda s: list(tokenizer.encode(s, add_special_tokens=False)),
                    vision_placeholder_ids=vision_ids,
                )
                input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                prev_pil = pil_im
            else:
                vis = processor.image_processor(images=[pil_im], return_tensors="pt")
                pv = vis["pixel_values"]
                grid = vis["image_grid_thw"]
                tokens_per_frame = int(int(grid[0, 0]) * int(grid[0, 1]) * int(grid[0, 2])) // merge_sq
                history_pixels.append(pv)
                history_grids.append(grid)
                history_ids.extend([vision_start_id] + [image_pad_id] * tokens_per_frame + [vision_end_id])
                input_ids = torch.tensor([history_ids], dtype=torch.long, device=device)
                pixel_values = torch.cat(history_pixels, dim=0).to(device=device, dtype=torch.bfloat16)
                image_grid_thw = torch.cat(history_grids, dim=0).to(device=device)

            prompt_len = int(input_ids.shape[1])
            stopping = StoppingCriteriaList([_StopOnSubsequence(stop_act_end, prompt_len)])
            out_ids = model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                max_new_tokens=56,
                do_sample=False,
                use_cache=True,
                stopping_criteria=stopping,
                pad_token_id=int(tokenizer.eos_token_id),
            )
            gen_ids = out_ids[0, prompt_len:].tolist()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(latency_ms)

        parsed = parse_generated_step(
            gen_ids,
            decode_text=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
            action_tok=action_tok,
        )
        if parsed.think:
            think_count += 1
            ms = extract_memory_milestone(parsed.think)
            if ms and (not past_thinks or past_thinks[-1] != ms):
                past_thinks.append(ms)
        if parsed.malformed:
            malformed_count += 1

        if mode != "window2":
            history_ids.extend(gen_ids)

        next_obs, env_info = env.step_chunk(parsed.chunk)
        status = monitor.update(next_obs["state"], env_info)

        if record_video:
            tag = "OK" if status["succeeded"] else (status["fail_reason"] or "")
            if perturbed and step_idx == perturb_step:
                tag = "IMPULSE!"
            video_frames.append(
                _annotate_frame(
                    rgb,
                    task.instruction,
                    step_idx,
                    parsed.think,
                    parsed.chunk[0],
                    latency_ms,
                    status_tag=tag,
                )
            )

        obs = next_obs
        if status["done"]:
            break

    result = {
        "seed": ep_seed,
        "task_type": task_type,
        "instruction": task.instruction,
        "succeeded": bool(monitor.succeeded),
        "fail_reason": monitor.fail_reason,
        "steps": int(monitor.steps),
        "subgoal_reached": int(monitor.subgoal_idx),
        "perturbed": perturbed,
        "think_steps": think_count,
        "malformed_steps": malformed_count,
        "latency_p50_ms": round(float(np.median(latencies_ms)), 1) if latencies_ms else 0.0,
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 1) if latencies_ms else 0.0,
    }
    return result, video_frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop MuJoCo evaluation for Drone ROMA VLA.")
    parser.add_argument("--model-repo", type=str, default="bhataktiAtama/drone-roma-qwen25vl-3b")
    parser.add_argument("--subdir", type=str, default="merged_bf16_v2")
    parser.add_argument("--mode", type=str, choices=["window2", "full"], default="window2")
    parser.add_argument("--backend", type=str, choices=["transformers", "vllm"], default="transformers")
    parser.add_argument("--dtype", type=str, default="auto", help="vLLM dtype (auto/half/bfloat16)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    parser.add_argument(
        "--think-logit-bias",
        type=float,
        default=1.0,
        help="vLLM logit bias on '<th' (13708) to compensate for vLLM vs SDPA shift",
    )
    parser.add_argument("--sim-config", type=str, default=None, help="Override sim_default.yaml")
    parser.add_argument("--cache-dir", type=str, default="checkpoints/eval_model")
    parser.add_argument("--episodes-per-family", type=int, default=30)
    parser.add_argument("--seed-base", type=int, default=900_000)
    parser.add_argument("--report-out", type=str, default="outputs/phase3_eval_report.json")
    parser.add_argument("--videos-dir", type=str, default="outputs/phase3_eval_videos")
    parser.add_argument("--max-videos-per-family", type=int, default=3)
    args = parser.parse_args()

    model_dir = resolve_model_dir(args.model_repo, args.subdir, Path(args.cache_dir))

    # Load bundled tokenizer.yaml from checkpoint; allow --sim-config override for controller fixes
    tok_cfg_path = model_dir / "tokenizer.yaml"
    sim_cfg_path = Path(args.sim_config) if args.sim_config else (model_dir / "sim_default.yaml")
    action_tok = MuLawActionTokenizer(
        load_tokenizer_config(tok_cfg_path) if tok_cfg_path.exists() else None
    )
    sim_cfg = load_sim_config(sim_cfg_path if sim_cfg_path.exists() else None)
    train_w = int(sim_cfg["camera"]["train_width"])
    train_h = int(sim_cfg["camera"]["train_height"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading merged model from {model_dir} on {device} (backend={args.backend}, res={train_w}x{train_h})...")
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
            logit_bias={13708: args.think_logit_bias} if args.think_logit_bias != 0.0 else None,
        )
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

    videos_dir = Path(args.videos_dir)
    videos_dir.mkdir(parents=True, exist_ok=True)
    families = ["go_to_pad", "obstacle_avoid", "sequential_2pad"]

    all_results: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    with DroneRoomEnv(cfg=sim_cfg, enable_rendering=True, seed=args.seed_base) as env:
        for fam_idx, fam in enumerate(families):
            saved_ok = 0
            saved_fail = 0
            for ep_i in range(args.episodes_per_family):
                ep_seed = args.seed_base + fam_idx * 1000 + ep_i
                # Record video on first few episodes (capturing both successes and failures)
                want_vid = (saved_ok + saved_fail) < args.max_videos_per_family
                res, frames = run_closed_loop_episode(
                    model=model,
                    processor=processor,
                    action_tok=action_tok,
                    env=env,
                    cfg=sim_cfg,
                    task_type=fam,
                    ep_seed=ep_seed,
                    train_w=train_w,
                    train_h=train_h,
                    device=device,
                    mode=args.mode,
                    backend=args.backend,
                    vllm_sampling=vllm_sampling,
                    record_video=want_vid,
                )
                all_results.append(res)

                if want_vid and frames:
                    outcome = "ok" if res["succeeded"] else f"fail_{res['fail_reason']}"
                    vid_path = videos_dir / f"eval_{fam}_{ep_i:02d}_{outcome}.mp4"
                    imageio.mimsave(str(vid_path), frames, fps=6, macro_block_size=1)
                    if res["succeeded"]:
                        saved_ok += 1
                    else:
                        saved_fail += 1

                if (ep_i + 1) % 10 == 0 or ep_i == 0:
                    fam_so_far = [r for r in all_results if r["task_type"] == fam]
                    ok_cnt = sum(1 for r in fam_so_far if r["succeeded"])
                    print(
                        f"[{fam} {ep_i + 1:2d}/{args.episodes_per_family}] "
                        f"success={ok_cnt}/{len(fam_so_far)} ({ok_cnt / len(fam_so_far):.1%}) "
                        f"last_p50={res['latency_p50_ms']:.0f}ms steps={res['steps']} "
                        f"status={'OK' if res['succeeded'] else res['fail_reason']}"
                    )

    # Aggregate statistics with 95% Wilson confidence intervals
    total_ok = sum(1 for r in all_results if r["succeeded"])
    ov_rate, ov_lo, ov_hi = wilson_ci(total_ok, len(all_results))
    fail_reasons = Counter(r["fail_reason"] for r in all_results if not r["succeeded"])

    per_family: dict[str, Any] = {}
    for fam in families:
        sub = [r for r in all_results if r["task_type"] == fam]
        ok = sum(1 for r in sub if r["succeeded"])
        rate, lo, hi = wilson_ci(ok, len(sub))
        per_family[fam] = {
            "succeeded": ok,
            "total": len(sub),
            "success_rate": round(rate, 4),
            "wilson_95_ci": [round(lo, 4), round(hi, 4)],
            "failures": dict(Counter(r["fail_reason"] for r in sub if not r["succeeded"])),
        }

    pert = [r for r in all_results if r["perturbed"]]
    pert_ok = sum(1 for r in pert if r["succeeded"])
    p_rate, p_lo, p_hi = wilson_ci(pert_ok, len(pert))

    report = {
        "model": f"{args.model_repo}/{args.subdir}",
        "total_episodes": len(all_results),
        "overall_success_rate": round(ov_rate, 4),
        "overall_wilson_95_ci": [round(ov_lo, 4), round(ov_hi, 4)],
        "per_family": per_family,
        "perturbation_recovery": {
            "succeeded": pert_ok,
            "total": len(pert),
            "rate": round(p_rate, 4),
            "wilson_95_ci": [round(p_lo, 4), round(p_hi, 4)],
        },
        "failure_breakdown": dict(fail_reasons),
        "malformed_steps_total": sum(r["malformed_steps"] for r in all_results),
        "latency_p50_ms": round(float(np.median([r["latency_p50_ms"] for r in all_results])), 1),
        "latency_p95_ms": round(float(np.percentile([r["latency_p95_ms"] for r in all_results], 95)), 1),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "episodes": all_results,
    }

    report_out = Path(args.report_out)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Print compact summary (without full per-episode list)
    summary = {k: v for k, v in report.items() if k != "episodes"}
    print("\n=== PHASE 3 CLOSED-LOOP EVAL SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
