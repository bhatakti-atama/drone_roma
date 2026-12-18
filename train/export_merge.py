"""Merge LoRA + action embeddings into standalone bf16 model and push checkpoints to HF Hub."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parent.parent


def merge_lora_checkpoint(
    base_model_id: str,
    lora_dir: Path,
    merged_out_dir: Path,
) -> None:
    print(f"Merging {lora_dir} into {base_model_id} (bf16)...")
    try:
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_model_id,
            torch_dtype=torch.bfloat16,
            use_kernels=False,
        )
    except TypeError:
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_model_id,
            torch_dtype=torch.bfloat16,
        )
    peft_model = PeftModel.from_pretrained(base, str(lora_dir))
    merged = peft_model.merge_and_unload()

    merged_out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_out_dir), safe_serialization=True)

    processor = AutoProcessor.from_pretrained(str(lora_dir))
    processor.save_pretrained(str(merged_out_dir))

    for cfg_name in ("tokenizer.yaml", "sim_default.yaml", "train_meta.json"):
        src = lora_dir / cfg_name
        if src.exists():
            shutil.copy2(src, merged_out_dir / cfg_name)
    print(f"Merged bf16 model saved -> {merged_out_dir}")


def push_checkpoints_to_hf(
    checkpoints_root: Path,
    repo_id: str,
    private: bool = True,
) -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN environment variable is required to push checkpoints.")

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    print(f"Uploading {checkpoints_root} -> hf://{repo_id} (private={private})...")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(checkpoints_root),
        commit_message="Upload Drone ROMA Phase 2 SFT checkpoints (LoRA + merged bf16)",
    )
    print(f"Upload complete: https://huggingface.co/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Phase 2 LoRA checkpoint and push to HF Hub.")
    parser.add_argument("--base-model-id", type=str, default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--checkpoints-dir", type=str, default="checkpoints/sft")
    parser.add_argument("--merge-ckpt", type=str, default="ckpt_ep1.0")
    parser.add_argument("--repo-id", type=str, default="bhataktiAtama/drone-roma-qwen25vl-3b")
    parser.add_argument("--skip-push", action="store_true")
    args = parser.parse_args()

    ckpts_root = Path(args.checkpoints_dir)
    lora_dir = ckpts_root / args.merge_ckpt
    if not lora_dir.exists():
        raise FileNotFoundError(f"LoRA checkpoint not found: {lora_dir}")

    merged_dir = ckpts_root / "merged_bf16"
    merge_lora_checkpoint(args.base_model_id, lora_dir, merged_dir)

    if not args.skip_push:
        push_checkpoints_to_hf(ckpts_root, repo_id=args.repo_id, private=True)


if __name__ == "__main__":
    main()
