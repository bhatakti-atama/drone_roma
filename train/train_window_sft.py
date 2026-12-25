"""Warm-start 2-frame + <think>-memory (action-free) SFT trainer (Phase 3 anti-copycat).

Warm-starts from Phase 2's merged_bf16 checkpoint, trains 1 epoch on stratified
2-frame + <think>-memory samples (~215 tokens/sample, batch_size=4) so the
policy MUST read the current visual frames to brake, hover, and avoid obstacles,
then merges and uploads merged_bf16_v2 to Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import HfApi, snapshot_download
from peft import LoraConfig, get_peft_model
from torch.utils.data import ConcatDataset, DataLoader
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)

from data.dataset import DroneEpisodeCollator
from data.tokenizer import MuLawActionTokenizer
from data.window_dataset import DroneWindowDataset
from train.train_sft import evaluate_open_loop, set_seed

REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_base(model_repo: str, subdir: str, cache_dir: Path) -> Path:
    local = Path(model_repo)
    if local.exists():
        return local / subdir if (local / subdir).exists() else local
    token = os.environ.get("HF_TOKEN")
    print(f"Downloading warm-start base hf://{model_repo}/{subdir} -> {cache_dir} ...")
    snapshot_download(
        repo_id=model_repo,
        repo_type="model",
        allow_patterns=[f"{subdir}/*"],
        local_dir=str(cache_dir),
        token=token,
    )
    return cache_dir / subdir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train anti-copycat 2-frame + <think>-memory VLA.")
    parser.add_argument("--base-repo", type=str, default="bhataktiAtama/drone-roma-qwen25vl-3b")
    parser.add_argument("--base-subdir", type=str, default="merged_bf16")
    parser.add_argument("--data-dir", type=str, default="data_v1")
    parser.add_argument("--dagger-dir", type=str, default=None, help="Optional Round-1 DAgger dataset dir")
    parser.add_argument("--dagger-repeat", type=int, default=6, help="Upsample factor for DAgger recovery steps")
    parser.add_argument("--out-dir", type=str, default="checkpoints/window_v2")
    parser.add_argument("--metrics-out", type=str, default="outputs/phase3_retrain_metrics.json")
    parser.add_argument("--push-repo", type=str, default="bhataktiAtama/drone-roma-qwen25vl-3b")
    parser.add_argument("--push-subdir", type=str, default="merged_bf16_v2")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=None, help="Hard cap on optimizer steps")
    parser.add_argument("--no-grad-ckpt", action="store_true", help="Disable grad ckpt for faster 2-frame batches")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--cruise-keep-prob", type=float, default=0.25)
    parser.add_argument("--milestone-repeat", type=int, default=1, help="Upsample factor for transition milestones")
    parser.add_argument("--visual-aug", action="store_true", help="Apply consistent real-webcam visual augmentations")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_dir = _resolve_base(args.base_repo, args.base_subdir, Path("checkpoints/base_cache"))
    print(f"Loading warm-start model from {base_dir} on {device}...")
    processor = AutoProcessor.from_pretrained(str(base_dir))
    action_tok = MuLawActionTokenizer()

    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(base_dir),
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_kernels=False,
        )
    except TypeError:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(base_dir),
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
    if hasattr(model, "use_kernels"):
        model.use_kernels = False

    # Freeze vision encoder
    visual = getattr(model, "visual", None) or getattr(getattr(model, "model", None), "visual", None)
    if visual is not None:
        for p in visual.parameters():
            p.requires_grad = False

    model.config.use_cache = False
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    lora_kwargs: dict[str, Any] = {
        "r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "modules_to_save": ["embed_tokens", "lm_head"],
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    try:
        lora_cfg = LoraConfig(ensure_weight_tying=True, **lora_kwargs)
    except TypeError:
        lora_cfg = LoraConfig(**lora_kwargs)
    model = get_peft_model(model, lora_cfg)
    model.to(device)
    model.print_trainable_parameters()

    print("Indexing stratified 2-frame + milestone-Memory samples...")
    base_train_ds = DroneWindowDataset(
        data_dir=args.data_dir,
        split="train",
        processor=processor,
        action_tokenizer=action_tok,
        cruise_keep_prob=args.cruise_keep_prob,
        milestone_repeat=args.milestone_repeat,
        visual_aug=args.visual_aug,
        seed=args.seed,
    )
    if args.dagger_dir and Path(args.dagger_dir).exists():
        dagger_ds = DroneWindowDataset(
            data_dir=args.dagger_dir,
            split="train",
            processor=processor,
            action_tokenizer=action_tok,
            cruise_keep_prob=1.0,  # Keep 100% of on-policy DAgger recovery steps!
            milestone_repeat=max(1, min(3, args.milestone_repeat)),
            visual_aug=args.visual_aug,
            seed=args.seed + 7,
        )
        print(
            f"Mixing DAgger dataset: {len(dagger_ds)} recovery samples x{args.dagger_repeat} "
            f"with {len(base_train_ds)} base samples."
        )
        train_ds: Any = ConcatDataset([base_train_ds] + [dagger_ds] * max(1, int(args.dagger_repeat)))
    else:
        train_ds = base_train_ds
    val_ds = DroneWindowDataset(
        data_dir=args.data_dir,
        split="val",
        processor=processor,
        action_tokenizer=action_tok,
        cruise_keep_prob=0.20,
        max_episodes=40,
        seed=args.seed + 1,
    )
    print(f"Indexed {len(train_ds)} train samples, {len(val_ds)} val samples.")

    raw_pad = processor.tokenizer.pad_token_id
    pad_id = int(raw_pad if raw_pad is not None else processor.tokenizer.eos_token_id)
    collator = DroneEpisodeCollator(pad_token_id=pad_id)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=collator,
    )

    emb_params, lora_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "embed_tokens" in name or "lm_head" in name:
            emb_params.append(param)
        else:
            lora_params.append(param)

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr, "weight_decay": 0.01},
            {"params": emb_params, "lr": args.lr * 0.5, "weight_decay": 0.0},
        ]
    )

    steps_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    total_opt_steps = (
        int(args.max_steps) if args.max_steps is not None else int(math.ceil(steps_per_epoch * args.epochs))
    )
    warmup_steps = max(1, int(total_opt_steps * 0.03))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    print(
        f"Starting 2-frame anti-copycat SFT: samples={len(train_ds)}, "
        f"bs={args.batch_size}x{args.grad_accum}, total_opt_steps={total_opt_steps}"
    )

    t0 = time.perf_counter()
    opt_step = 0
    micro_step = 0
    running_loss = 0.0
    history: list[dict[str, Any]] = []
    model.train()
    optimizer.zero_grad(set_to_none=True)

    eval_every = max(1, total_opt_steps // 2)

    while opt_step < total_opt_steps:
        for batch in train_loader:
            if opt_step >= total_opt_steps:
                break
            batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            outputs = model(**batch_dev)
            (outputs.loss / args.grad_accum).backward()
            running_loss += float(outputs.loss.item())
            micro_step += 1

            if micro_step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 50 == 0 or opt_step == 1:
                    avg_l = running_loss / max(micro_step, 1)
                    print(
                        f"[step {opt_step:4d}/{total_opt_steps}] "
                        f"train_loss={avg_l:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"elapsed={time.perf_counter() - t0:.1f}s"
                    )
                    running_loss = 0.0
                    micro_step = 0

                if opt_step % eval_every == 0 or opt_step == total_opt_steps:
                    ev = evaluate_open_loop(model, val_loader, action_tok, device, max_batches=60)
                    rec = {
                        "opt_step": opt_step,
                        "epoch": round(opt_step / steps_per_epoch, 3),
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                        **ev,
                    }
                    history.append(rec)
                    print(f"[EVAL step={opt_step}] {json.dumps(ev)}")

    # Merge LoRA & save standalone merged_bf16_v2
    out_dir = Path(args.out_dir) / args.push_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Merging and saving standalone model -> {out_dir}...")
    merged = model.merge_and_unload()
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    processor.save_pretrained(str(out_dir))
    for rel in ("configs/tokenizer.yaml", "configs/sim_default.yaml"):
        src = REPO_ROOT / rel
        if src.exists():
            shutil.copy2(src, out_dir / src.name)

    metrics = {
        "mode": "window2_anti_copycat_sft",
        "train_samples": len(train_ds),
        "total_opt_steps": opt_step,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "final_eval": history[-1] if history else {},
        "history": history,
    }
    metrics_out = Path(args.metrics_out)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "train_meta.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Push merged_bf16_v2 subfolder to HF Hub
    token = os.environ.get("HF_TOKEN")
    if token and args.push_repo:
        api = HfApi(token=token)
        api.create_repo(repo_id=args.push_repo, repo_type="model", private=True, exist_ok=True)
        print(f"Uploading {out_dir} -> hf://{args.push_repo}/{args.push_subdir} ...")
        api.upload_folder(
            repo_id=args.push_repo,
            repo_type="model",
            folder_path=str(out_dir),
            path_in_repo=args.push_subdir,
            commit_message=f"Upload Drone ROMA {args.push_subdir} (2-frame + milestone-Memory SFT)",
        )
        print(f"Upload complete: https://huggingface.co/{args.push_repo}")


if __name__ == "__main__":
    main()
