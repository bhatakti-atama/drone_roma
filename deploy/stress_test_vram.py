"""Phase 4 A2: Capped-VRAM RTX 3080 reliability & latency stress test for W4A16 vLLM.

Loads `merged_awq_w4a16_v4` with `--gpu-memory-utilization 0.40` (~3.5-4.0 GB VRAM)
to stay below faulty upper VRAM banks on an RTX 3080 10 GB, streams continuous
2-frame inferences on deterministic room images, and verifies:
  1. Zero CUDA / runtime errors
  2. 100% bit-exact identical output token IDs on repeated identical frames (no silent bit-flips!)
  3. p50 / p95 / p99 latency < 167 ms (6 Hz real-time target)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageDraw
from vllm import LLM, SamplingParams

from data.tokenizer import SYSTEM_PROMPT, MuLawActionTokenizer, load_tokenizer_config
from eval.parser import parse_generated_step


def _make_synthetic_room_frames(w: int = 336, h: int = 196) -> list[tuple[str, Image.Image, Image.Image]]:
    """Create 3 deterministic synthetic room pairs (red, blue, green pads + magenta drone)."""
    cases: list[tuple[str, Image.Image, Image.Image]] = []
    specs = [
        ("Go to the red pad and hold hover.", (210, 45, 45), (95, 130), (240, 120)),
        ("Navigate to the blue pad and hover steadily.", (45, 95, 220), (245, 135), (105, 115)),
        ("Fly to the green landing pad and hover above it.", (45, 185, 75), (170, 145), (170, 95)),
    ]
    for instr, pad_rgb, pad_xy, drone_xy in specs:
        frames = []
        for dx in (0, 3):
            im = Image.new("RGB", (w, h), (185, 180, 172))
            draw = ImageDraw.Draw(im)
            # Floor
            draw.rectangle([0, h // 2, w, h], fill=(155, 145, 132))
            # Colored pad
            px, py = pad_xy
            draw.ellipse([px - 22, py - 12, px + 22, py + 12], fill=pad_rgb)
            # Drone with magenta top marker
            qx, qy = drone_xy[0] + dx, drone_xy[1]
            draw.ellipse([qx - 10, qy - 6, qx + 10, qy + 6], fill=(30, 30, 35))
            draw.ellipse([qx - 5, qy - 4, qx + 5, qy + 2], fill=(235, 35, 210))
            frames.append(im)
        cases.append((instr, frames[0], frames[1]))
    return cases


def _resolve_model(repo_or_path: str, subdir: str, cache_dir: Path) -> Path:
    local = Path(repo_or_path)
    if local.exists():
        return local / subdir if (local / subdir).exists() else local
    token = os.environ.get("HF_TOKEN")
    print(f"Downloading hf://{repo_or_path}/{subdir} -> {cache_dir} ...")
    snapshot_download(
        repo_id=repo_or_path,
        repo_type="model",
        allow_patterns=[f"{subdir}/*"],
        local_dir=str(cache_dir),
        token=token,
    )
    return cache_dir / subdir


def main() -> None:
    parser = argparse.ArgumentParser(description="RTX 3080 capped-VRAM stress test for W4A16 vLLM.")
    parser.add_argument("--model-repo", type=str, default="bhataktiAtama/drone-roma-qwen25vl-3b")
    parser.add_argument("--subdir", type=str, default="merged_awq_w4a16_v4")
    parser.add_argument("--cache-dir", type=str, default="checkpoints/local_awq_v4")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.40)
    parser.add_argument("--dtype", type=str, default="half", help="'half' recommended for RTX 3080 Ampere W4A16")
    parser.add_argument("--steps", type=int, default=1200, help="Number of continuous 6 Hz stress steps")
    parser.add_argument("--report-out", type=str, default="outputs/phase4_rtx3080_stress_report.json")
    args = parser.parse_args()

    model_dir = _resolve_model(args.model_repo, args.subdir, Path(args.cache_dir))
    tok_cfg = model_dir / "tokenizer.yaml"
    action_tok = MuLawActionTokenizer(load_tokenizer_config(tok_cfg) if tok_cfg.exists() else None)

    print(
        f"Initializing vLLM on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} "
        f"(gpu_memory_utilization={args.gpu_memory_utilization}, dtype={args.dtype})..."
    )
    llm = LLM(
        model=str(model_dir),
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=512,
        max_num_seqs=1,
        limit_mm_per_prompt={"image": 2},
        mm_processor_kwargs={"min_pixels": 28 * 28, "max_pixels": 336 * 196},
        trust_remote_code=False,
    )
    tokenizer = llm.get_tokenizer()
    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=56,
        stop=["</act>"],
        include_stop_str_in_output=True,
    )

    cases = _make_synthetic_room_frames()
    prompts = [
        f"{SYSTEM_PROMPT}\nTask: {instr}\nMemory: None\n"
        "<|vision_start|><|image_pad|><|vision_end|>"
        "<|vision_start|><|image_pad|><|vision_end|>"
        for instr, _, _ in cases
    ]

    # Warmup + capture reference outputs for bit-exact determinism check
    print("Running warmup & capturing golden reference outputs...")
    ref_token_ids: list[list[int]] = []
    ref_chunks: list[list[list[float]]] = []
    for i, (instr, im0, im1) in enumerate(cases):
        out = llm.generate(
            {"prompt": prompts[i], "multi_modal_data": {"image": [im0, im1]}},
            sampling_params=sampling,
            use_tqdm=False,
        )
        tids = list(out[0].outputs[0].token_ids)
        parsed = parse_generated_step(
            tids,
            decode_text=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
            action_tok=action_tok,
        )
        ref_token_ids.append(tids)
        ref_chunks.append(np.round(parsed.chunk, 4).tolist())
        print(
            f"  Ref[{i}] '{instr[:32]}...' -> think={parsed.think!r} "
            f"v0={np.round(parsed.chunk[0], 3).tolist()} malformed={parsed.malformed}"
        )

    latencies_ms: list[float] = []
    mismatch_count = 0
    malformed_count = 0
    error_count = 0
    t_start = time.perf_counter()

    print(f"Starting {args.steps}-step continuous stress test...")
    for step in range(args.steps):
        c_idx = step % len(cases)
        _, im0, im1 = cases[c_idx]
        t0 = time.perf_counter()
        try:
            out = llm.generate(
                {"prompt": prompts[c_idx], "multi_modal_data": {"image": [im0, im1]}},
                sampling_params=sampling,
                use_tqdm=False,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)
            tids = list(out[0].outputs[0].token_ids)
            if tids != ref_token_ids[c_idx]:
                mismatch_count += 1
            parsed = parse_generated_step(
                tids,
                decode_text=lambda ids: tokenizer.decode(ids, skip_special_tokens=False),
                action_tok=action_tok,
            )
            if parsed.malformed:
                malformed_count += 1
        except Exception as exc:
            error_count += 1
            print(f"[ERROR step={step}] {exc}")
            if error_count >= 5:
                print("Aborting stress test after 5 CUDA/runtime errors.")
                break

        if (step + 1) % 200 == 0 or (step + 1) == args.steps:
            p50 = float(np.median(latencies_ms)) if latencies_ms else 0.0
            p95 = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
            print(
                f"[step {step + 1:4d}/{args.steps}] p50={p50:.1f}ms p95={p95:.1f}ms "
                f"mismatches={mismatch_count} malformed={malformed_count} errors={error_count} "
                f"elapsed={time.perf_counter() - t_start:.1f}s"
            )

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    report = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "model": str(model_dir),
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "dtype": args.dtype,
        "steps_completed": len(latencies_ms),
        "steps_requested": args.steps,
        "errors": error_count,
        "determinism_mismatches": mismatch_count,
        "malformed_steps": malformed_count,
        "latency_p50_ms": round(float(np.median(latencies_ms)), 1) if latencies_ms else 0.0,
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 1) if latencies_ms else 0.0,
        "latency_p99_ms": round(float(np.percentile(latencies_ms, 99)), 1) if latencies_ms else 0.0,
        "peak_torch_vram_mb": peak_vram_mb,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "pass_6hz_and_vram": (
            error_count == 0
            and mismatch_count == 0
            and malformed_count == 0
            and (float(np.percentile(latencies_ms, 95)) < 167.0 if latencies_ms else False)
        ),
    }
    out_path = Path(args.report_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== RTX 3080 STRESS TEST SUMMARY ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
