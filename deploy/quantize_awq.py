"""Quantize Drone ROMA Qwen2.5-VL-3B (merged_bf16_v4) to W4A16 (compressed-tensors) for vLLM.

Protects `lm_head`, `embed_tokens`, and the entire vision encoder (`re:.*visual.*`)
in bf16/fp16 so our 256 mu-law action bins [151665..151920] retain full precision,
while compressing LLM linear layers to INT4 (~3.0-3.5 GB VRAM in vLLM Marlin).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from data.dataset import DroneEpisodeCollator
from data.tokenizer import MuLawActionTokenizer
from data.window_dataset import DroneWindowDataset

REPO_ROOT = Path(__file__).resolve().parent.parent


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


def _build_calib_dataloader(
    data_dir: str,
    processor: Any,
    num_samples: int,
    seed: int = 42,
) -> torch.utils.data.DataLoader:
    action_tok = MuLawActionTokenizer()
    ds = DroneWindowDataset(
        data_dir=data_dir,
        split="val",
        processor=processor,
        action_tokenizer=action_tok,
        cruise_keep_prob=0.25,
        max_episodes=25,
        seed=seed,
    )
    if len(ds) > num_samples:
        step = max(1, len(ds) // num_samples)
        indices = list(range(0, len(ds), step))[:num_samples]
        ds = torch.utils.data.Subset(ds, indices)  # type: ignore[assignment]
    raw_pad = processor.tokenizer.pad_token_id
    pad_id = int(raw_pad if raw_pad is not None else processor.tokenizer.eos_token_id)
    collator = DroneEpisodeCollator(pad_token_id=pad_id)
    return torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collator)


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize Drone ROMA VLA to W4A16 for vLLM.")
    parser.add_argument("--base-repo", type=str, default="bhataktiAtama/drone-roma-qwen25vl-3b")
    parser.add_argument("--base-subdir", type=str, default="merged_bf16_v4")
    parser.add_argument("--scheme", type=str, choices=["W4A16", "W8A16"], default="W8A16")
    parser.add_argument("--data-dir", type=str, default="data_v1")
    parser.add_argument("--out-dir", type=str, default="checkpoints/quant/merged_w8a16_v5")
    parser.add_argument("--push-repo", type=str, default="bhataktiAtama/drone-roma-qwen25vl-3b")
    parser.add_argument("--push-subdir", type=str, default="merged_w8a16_v5")
    parser.add_argument("--num-calib", type=int, default=64)
    parser.add_argument("--metrics-out", type=str, default="outputs/phase4_quantize_metrics.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    model_dir = _resolve_model(args.base_repo, args.base_subdir, Path("checkpoints/quant_base"))
    print(f"Loading bf16 model from {model_dir}...")
    processor = AutoProcessor.from_pretrained(str(model_dir))
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_dir),
            torch_dtype=torch.bfloat16,
            device_map="auto",
            use_kernels=False,
        )
    except TypeError:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(model_dir),
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier

    ignore_list = ["lm_head", "re:.*visual.*", "re:.*embed_tokens.*"]
    method_used = f"awq_{args.scheme.lower()}"

    # For W8A16 (INT8 weights, 16-bit activations), data-free RTN QuantizationModifier
    # is fast (~30s) and preserves near-100% bf16 accuracy with vLLM Marlin INT8 kernels.
    # For W4A16, try calibrated AWQ first and fall back to data-free W4A16 if needed.
    awq_ok = False
    if args.scheme == "W4A16":
        try:
            try:
                from llmcompressor.modifiers.awq import AWQModifier
            except ImportError:
                from llmcompressor.modifiers.transform.awq import AWQModifier  # type: ignore[no-redef]

            if Path(args.data_dir).exists():
                calib_loader = _build_calib_dataloader(args.data_dir, processor, args.num_calib)
                print(f"Running calibrated AWQ W4A16 ({len(calib_loader)} 2-frame windows)...")
                recipe = [
                    AWQModifier(
                        ignore=ignore_list,
                        scheme="W4A16",
                        targets=["Linear"],
                    )
                ]
                oneshot(
                    model=model,
                    dataset=calib_loader,
                    recipe=recipe,
                    num_calibration_samples=len(calib_loader),
                    max_seq_length=512,
                )
                awq_ok = True
        except Exception as exc:
            print(f"AWQModifier path fell back to data-free W4A16 QuantizationModifier: {exc}")

    if not awq_ok:
        method_used = f"rtn_{args.scheme.lower()}"
        if args.scheme == "W4A16":
            try:
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    str(model_dir),
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                    use_kernels=False,
                )
            except TypeError:
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    str(model_dir),
                    torch_dtype=torch.bfloat16,
                    device_map="auto",
                )
        print(f"Running data-free {args.scheme} QuantizationModifier (compressed-tensors for vLLM Marlin)...")
        recipe = QuantizationModifier(
            targets="Linear",
            scheme=args.scheme,
            ignore=ignore_list,
        )
        oneshot(model=model, recipe=recipe)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving compressed {args.scheme} model ({method_used}) -> {out_dir} ...")
    model.save_pretrained(str(out_dir), save_compressed=True)
    processor.save_pretrained(str(out_dir))

    for cfg_name in ("tokenizer.yaml", "sim_default.yaml"):
        src = model_dir / cfg_name
        if not src.exists():
            src = REPO_ROOT / "configs" / cfg_name
        if src.exists():
            shutil.copy2(src, out_dir / cfg_name)

    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    elapsed = time.perf_counter() - t0
    meta = {
        "method": method_used,
        "base_subdir": args.base_subdir,
        "push_subdir": args.push_subdir,
        "ignore": ignore_list,
        "size_mb": round(total_bytes / (1024 * 1024), 1),
        "elapsed_s": round(elapsed, 1),
    }
    print(f"Quantization summary: {json.dumps(meta, indent=2)}")
    metrics_out = Path(args.metrics_out)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "quant_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    token = os.environ.get("HF_TOKEN")
    if token and args.push_repo:
        api = HfApi(token=token)
        print(f"Uploading {out_dir} -> hf://{args.push_repo}/{args.push_subdir} ...")
        api.upload_folder(
            repo_id=args.push_repo,
            repo_type="model",
            folder_path=str(out_dir),
            path_in_repo=args.push_subdir,
            commit_message=f"Upload Drone ROMA {args.scheme} ({method_used}) from {args.base_subdir}",
        )
        print(f"Upload complete: https://huggingface.co/{args.push_repo}")


if __name__ == "__main__":
    main()
