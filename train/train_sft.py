"""Qwen2.5-VL-3B-Instruct LoRA + Action-Token Embedding SFT trainer (Phase 2).

Supports both:
  - Gate 2: 10-episode overfit sanity check (--overfit-n 10 --max-steps 80)
  - Gate 3: Full 1.0-epoch SFT with multi-checkpoint saving (ckpt_ep0.5, ckpt_ep1.0)

Every checkpoint bundles configs/tokenizer.yaml and configs/sim_default.yaml so
Phase 3 eval and Phase 4 deployment never suffer normalization/resolution drift.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)

from data.dataset import DroneEpisodeCollator, DroneEpisodeDataset
from data.tokenizer import MuLawActionTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_CFG = REPO_ROOT / "configs" / "train_qwen25vl_3b.yaml"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def init_action_embeddings(
    model: Qwen2_5_VLForConditionalGeneration,
    base_vocab_len: int,
    start_id: int,
    end_id: int,
) -> None:
    """Initialize unused Qwen2.5-VL action token rows to mean(base embeddings) + 1e-3 noise."""
    with torch.no_grad():
        emb = model.get_input_embeddings().weight
        lm_head = model.get_output_embeddings().weight
        n_act = end_id - start_id + 1

        mean_emb = emb[:base_vocab_len].float().mean(dim=0, keepdim=True)
        noise_emb = torch.randn((n_act, emb.shape[1]), device=emb.device, dtype=torch.float32) * 1e-3
        emb[start_id : end_id + 1].copy_((mean_emb + noise_emb).to(emb.dtype))

        if lm_head is not emb:
            mean_lm = lm_head[:base_vocab_len].float().mean(dim=0, keepdim=True)
            noise_lm = (
                torch.randn((n_act, lm_head.shape[1]), device=lm_head.device, dtype=torch.float32)
                * 1e-3
            )
            lm_head[start_id : end_id + 1].copy_((mean_lm + noise_lm).to(lm_head.dtype))


@torch.no_grad()
def evaluate_open_loop(
    model: torch.nn.Module,
    loader: DataLoader,
    action_tok: MuLawActionTokenizer,
    device: torch.device,
    max_batches: int = 50,
) -> dict[str, float]:
    """Compute eval loss, exact action-token accuracy, and detokenized velocity MAE (m/s)."""
    model.eval()
    losses: list[float] = []
    total_act_tokens = 0
    correct_act_tokens = 0
    abs_vel_errors: list[np.ndarray] = []

    s_id = action_tok.token_id_start
    e_id = action_tok.token_id_end

    for b_idx, batch in enumerate(loader):
        if b_idx >= max_batches:
            break
        batch_dev = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch_dev)
        losses.append(float(outputs.loss.item()))

        # Shifted next-token prediction alignment
        shift_logits = outputs.logits[:, :-1, :]
        shift_labels = batch_dev["labels"][:, 1:]
        act_mask = (shift_labels >= s_id) & (shift_labels <= e_id)
        if not act_mask.any():
            continue

        gt_ids = shift_labels[act_mask]
        # Restrict argmax to the 256 action token IDs for physical velocity MAE
        act_logits = shift_logits[act_mask][:, s_id : e_id + 1]
        pred_bins = torch.argmax(act_logits, dim=-1)
        pred_ids = pred_bins + s_id

        total_act_tokens += int(gt_ids.numel())
        correct_act_tokens += int((pred_ids == gt_ids).sum().item())

        # Compute per-axis velocity MAE (tokens come in groups of 4: vx, vy, vz, vyaw)
        n_full = (int(gt_ids.numel()) // 4) * 4
        if n_full > 0:
            gt_bins_np = (gt_ids[:n_full] - s_id).cpu().numpy().reshape(-1, 4)
            pr_bins_np = pred_bins[:n_full].cpu().numpy().reshape(-1, 4)
            gt_vel = action_tok.decode_from_bins(gt_bins_np)
            pr_vel = action_tok.decode_from_bins(pr_bins_np)
            abs_vel_errors.append(np.abs(pr_vel - gt_vel))

    model.train()
    vel_mae = (
        float(np.concatenate(abs_vel_errors, axis=0).mean()) if abs_vel_errors else float("nan")
    )
    vel_mae_xyz = (
        float(np.concatenate(abs_vel_errors, axis=0)[:, :3].mean())
        if abs_vel_errors
        else float("nan")
    )
    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "action_token_acc": correct_act_tokens / max(total_act_tokens, 1),
        "vel_mae_ms": vel_mae,
        "vel_mae_xyz_ms": vel_mae_xyz,
        "num_eval_batches": min(len(loader), max_batches),
    }


def save_checkpoint(
    model: torch.nn.Module,
    processor: Any,
    ckpt_dir: Path,
    meta: dict[str, Any],
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    processor.save_pretrained(str(ckpt_dir))
    # Bundle tokenizer & sim configs inside every checkpoint to prevent deployment drift
    for rel in ("configs/tokenizer.yaml", "configs/sim_default.yaml"):
        src = REPO_ROOT / rel
        if src.exists():
            shutil.copy2(src, ckpt_dir / src.name)
    (ckpt_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved checkpoint -> {ckpt_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen2.5-VL-3B LoRA SFT on Drone ROMA.")
    parser.add_argument("--config", type=str, default=str(DEFAULT_TRAIN_CFG))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default="checkpoints/sft")
    parser.add_argument("--metrics-out", type=str, default="outputs/sft_metrics.json")
    parser.add_argument("--overfit-n", type=int, default=None, help="Gate 2: overfit on N episodes")
    parser.add_argument("--max-steps", type=int, default=None, help="Override total optimizer steps")
    parser.add_argument("--epochs", type=float, default=None, help="Override training epochs")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    set_seed(int(cfg["training"]["seed"]))

    data_dir = Path(args.data_dir or cfg["dataset"]["local_dir"])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_out = Path(args.metrics_out)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = cfg["model"]["model_id"]
    print(f"Loading processor & model: {model_id} on {device}...")

    processor = AutoProcessor.from_pretrained(model_id)
    action_tok = MuLawActionTokenizer()

    base_vocab_len = len(processor.tokenizer)
    load_kwargs: dict[str, Any] = {
        "torch_dtype": torch.bfloat16,
        "attn_implementation": cfg["model"].get("attn_implementation", "sdpa"),
    }
    # Disable transformers 5.x Hub kernel auto-fetcher (avoids HF 429 rate limits on model.train/eval)
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, use_kernels=False, **load_kwargs
        )
    except TypeError:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **load_kwargs)
    if hasattr(model, "use_kernels"):
        model.use_kernels = False

    # Hard verification of zero-resize vocab slots (compatible with transformers 4.x & 5.x)
    vocab_size = int(model.get_input_embeddings().weight.shape[0])
    if base_vocab_len > action_tok.token_id_start or vocab_size <= action_tok.token_id_end:
        raise RuntimeError(
            f"Vocab slot mismatch: len(tokenizer)={base_vocab_len}, "
            f"vocab_size={vocab_size}, action_ids=[{action_tok.token_id_start}..{action_tok.token_id_end}]"
        )
    print(
        f"Verified zero-resize action token slots [{action_tok.token_id_start}..{action_tok.token_id_end}] "
        f"(len(tokenizer)={base_vocab_len}, vocab_size={vocab_size})"
    )

    init_action_embeddings(
        model,
        base_vocab_len=base_vocab_len,
        start_id=action_tok.token_id_start,
        end_id=action_tok.token_id_end,
    )

    # Freeze vision encoder (handle both model.visual and model.model.visual)
    if cfg["model"].get("freeze_vision_encoder", True):
        visual = getattr(model, "visual", None) or getattr(getattr(model, "model", None), "visual", None)
        if visual is None:
            raise RuntimeError("Could not locate vision encoder module on Qwen2.5-VL model")
        for p in visual.parameters():
            p.requires_grad = False

    if cfg["model"].get("gradient_checkpointing", True):
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    lora_kwargs: dict[str, Any] = {
        "r": int(cfg["lora"]["r"]),
        "lora_alpha": int(cfg["lora"]["lora_alpha"]),
        "lora_dropout": float(cfg["lora"]["lora_dropout"]),
        "target_modules": list(cfg["lora"]["target_modules"]),
        "modules_to_save": list(cfg["lora"]["modules_to_save"]),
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

    # Datasets & Loaders
    tr_w = int(cfg["dataset"]["train_width"])
    tr_h = int(cfg["dataset"]["train_height"])
    train_ds = DroneEpisodeDataset(
        data_dir=data_dir,
        split="train",
        processor=processor,
        action_tokenizer=action_tok,
        train_width=tr_w,
        train_height=tr_h,
        max_episodes=args.overfit_n,
    )
    val_ds = (
        train_ds
        if args.overfit_n is not None
        else DroneEpisodeDataset(
            data_dir=data_dir,
            split="val",
            processor=processor,
            action_tokenizer=action_tok,
            train_width=tr_w,
            train_height=tr_h,
            max_episodes=int(cfg["dataset"].get("max_val_eval_episodes", 50)),
        )
    )

    raw_pad = processor.tokenizer.pad_token_id
    pad_id = int(raw_pad if raw_pad is not None else processor.tokenizer.eos_token_id)
    collator = DroneEpisodeCollator(pad_token_id=pad_id)

    batch_size = int(cfg["training"]["batch_size"])
    grad_accum = 2 if args.overfit_n is not None else int(cfg["training"]["grad_accum_steps"])
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=collator,
    )

    # Separate LR for LoRA weights vs embed_tokens/lm_head
    lr_lora = float(cfg["training"]["lr_lora"])
    lr_emb = float(cfg["training"]["lr_embeddings"])
    wd = float(cfg["training"]["weight_decay"])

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
            {"params": lora_params, "lr": lr_lora, "weight_decay": wd},
            {"params": emb_params, "lr": lr_emb, "weight_decay": 0.0},
        ]
    )

    epochs = float(args.epochs if args.epochs is not None else cfg["training"]["epochs"])
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_opt_steps = (
        int(args.max_steps) if args.max_steps is not None else int(math.ceil(steps_per_epoch * epochs))
    )
    warmup_steps = max(1, int(total_opt_steps * float(cfg["training"]["warmup_ratio"])))
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_opt_steps)

    eval_every_steps = (
        20
        if args.overfit_n is not None
        else max(1, int(round(steps_per_epoch * float(cfg["training"]["eval_every_epochs"]))))
    )
    log_every = int(cfg["training"]["log_every_steps"])
    max_grad_norm = float(cfg["training"]["max_grad_norm"])

    print(
        f"Starting training: mode={'OVERFIT(' + str(args.overfit_n) + ')' if args.overfit_n else 'FULL_SFT'}, "
        f"train_eps={len(train_ds)}, grad_accum={grad_accum}, total_opt_steps={total_opt_steps}, "
        f"eval_every={eval_every_steps}"
    )

    history: list[dict[str, Any]] = []
    opt_step = 0
    micro_step = 0
    running_loss = 0.0
    t0 = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)

    while opt_step < total_opt_steps:
        for batch in train_loader:
            if opt_step >= total_opt_steps:
                break
            batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            outputs = model(**batch_dev)
            loss = outputs.loss / grad_accum
            loss.backward()
            running_loss += float(outputs.loss.item())
            micro_step += 1

            if micro_step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % log_every == 0 or opt_step == 1:
                    avg_l = running_loss / max(micro_step, 1)
                    elapsed = time.perf_counter() - t0
                    print(
                        f"[step {opt_step:4d}/{total_opt_steps}] "
                        f"train_loss={avg_l:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"elapsed={elapsed:.1f}s"
                    )
                    running_loss = 0.0
                    micro_step = 0

                if opt_step % eval_every_steps == 0 or opt_step == total_opt_steps:
                    ep_prog = opt_step / max(steps_per_epoch, 1)
                    eval_res = evaluate_open_loop(
                        model,
                        val_loader,
                        action_tok,
                        device,
                        max_batches=len(val_ds),
                    )
                    rec = {
                        "opt_step": opt_step,
                        "epoch": round(ep_prog, 3),
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                        **eval_res,
                    }
                    history.append(rec)
                    print(f"[EVAL step={opt_step} ep={ep_prog:.2f}] {json.dumps(eval_res)}")

                    if args.overfit_n is None:
                        tag = f"ckpt_ep{ep_prog:.1f}"
                        save_checkpoint(model, processor, out_dir / tag, rec)

    if args.overfit_n is not None:
        save_checkpoint(model, processor, out_dir / "overfit_final", history[-1] if history else {})

    summary = {
        "mode": f"overfit_{args.overfit_n}" if args.overfit_n else "full_sft",
        "model_id": model_id,
        "train_episodes": len(train_ds),
        "total_opt_steps": opt_step,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "final_eval": history[-1] if history else {},
        "history": history,
    }
    metrics_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Training complete. Metrics written to {metrics_out}")

    # Enforce Gate 2 pass criteria automatically in overfit mode
    if args.overfit_n is not None and history:
        final = history[-1]
        if final["action_token_acc"] <= 0.92 or final["vel_mae_ms"] >= 0.015:
            raise SystemExit(
                f"GATE 2 FAILED: action_token_acc={final['action_token_acc']:.4f} (need >0.92), "
                f"vel_mae={final['vel_mae_ms']:.4f} m/s (need <0.015)"
            )
        print("GATE 2 PASSED: 10-episode overfit sanity check succeeded!")


if __name__ == "__main__":
    main()
