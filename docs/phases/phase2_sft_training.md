# Phase 2 Execution Plan: Qwen2.5-VL-3B LoRA SFT Training

**Master Plan:** [implementation_plan.md](../implementation_plan.md)  
**Input Dataset:** `hf://datasets/bhataktiAtama/drone-roma-v1` (5,000 validated episodes: 4,750 train / 250 val; 148,704 frames at `448×252`; median 28 steps, max 59 steps)  
**Target:** Build the WebDataset PyTorch loader, verify the **10-episode overfit gate**, train `Qwen2.5-VL-3B-Instruct` (LoRA + action token embeddings) on RunPod via `runpod-burst`, and export merged FP16/4-bit checkpoints to Hugging Face Hub for Phase 3 closed-loop evaluation.

---

## 1. Phase-Start Skill & Tooling Gate

| Check | Status |
| :--- | :--- |
| **VLA SFT, chunking & checkpoint selection** | Covered by `.agents/skills/imitation-learning` |
| **Up-to-date `transformers` / `peft` / `vllm` APIs** | Covered by `Context7` |
| **RunPod job orchestration & cost safety** | Covered by `runpod-burst` (`runpod-burst.toml` + `queues/phase2_*.json`) |
| **New skills needed for Phase 2?** | **None.** Proceeding with current lean stack. |

---

## 2. Token Budget & Compute Math (Updated from Phase 1 Actuals)

Phase 1's actual episode lengths (`median = 28`, `max = 59` steps) are **~2× shorter** than our initial conservative estimate, which slashes Phase 2 training cost:

* **Training resolution:** `336 × 196` → `12 × 7 = 84` merged visual tokens per frame (+2 boundary tokens = `86`).
* **Per-step tokens:** `86` (vision) + `20` (action IDs) + `~4` (tags) = **`~110` tokens/step**.
* **Episode context length:** median **~3,150 tokens**, max **~6,600 tokens** — 100% of episodes fit inside an **8k context window** with full episodic history (zero truncation, zero sliding-window amnesia!).
* **Total training tokens:** `4,750 eps × ~3,150 tokens ≈ 15M tokens/epoch` (1.0 full epoch for Tier 1 SFT, leaving budget for Phase 3 closed-loop eval + Round-1 DAgger).
* **Estimated RunPod Cost (calibrated from Gate 2 measured throughput `~3.2–3.8 s/ep`):**
  * **Gate 2 (10-episode overfit test):** ~12 min on RTX PRO 4500 Blackwell (32 GB, \$0.72/hr) ≈ **~\$0.15**
  * **Gate 3 (Full 1.0-epoch SFT + merge/HF push):** ~4.2 hrs on RTX PRO 4500 Blackwell (32 GB, \$0.72/hr) ≈ **~\$3.05** (passes Gate 0 on \$6.07 balance and leaves ~\$3.00 for Phase 3)

---

## 3. Workstreams & Technical Specifications

### Workstream 2A: Config & Dataset Loader (`configs/train_qwen25vl_3b.yaml`, `data/dataset.py`)
* **Dataset Sync Helper (`data/download_from_hf.py`):** Downloads `bhataktiAtama/drone-roma-v1` straight from Hugging Face Hub (`snapshot_download` via `hf-xet`) to `/workspace/data_v1` in ~20–30 s on the RunPod pod.
* **Episode Dataset (`data/dataset.py`):**
  * Reads `episodes.parquet` filtered by `split` (`"train"` or `"val"`) and reads episodes directly from the 50 WebDataset `.tar` shards via **zero-unpack byte-offset indexing** (0.5 s startup, zero 150k-file inode overhead, per-worker lazy file handles).
  * Resizes each `448×252` JPEG to **`336 × 196`** (`Image.Resampling.BILINEAR`, identical to Phase 3/4 inference — **no horizontal flips**, which would invert camera-frame `vx`!).
  * Runs `processor.image_processor(images=frames, return_tensors="pt")` once per episode to obtain `pixel_values` and `image_grid_thw` (verifying `84` visual tokens/frame).
  * Assembles exact `input_ids` and `labels` using `data/tokenizer.py` (`MuLawActionTokenizer` + `build_interleaved_tokens_and_labels`), injecting raw action token IDs `[151665..151920]` directly without BPE re-encoding and masking all system/task/vision tokens with `-100`.
  * **Collator (`DroneEpisodeCollator`):** Pads variable-length episodes in a micro-batch (`batch_size=1`, `grad_accum=8..16` to keep VRAM lean and avoid padding waste across 16–59 step episodes!).

### Workstream 2B: LoRA + Action-Embedding Trainer (`train/train_sft.py`)
* **Model Setup:**
  * Load `Qwen/Qwen2.5-VL-3B-Instruct` in `torch.bfloat16` with `attn_implementation="sdpa"` (or `"flash_attention_2"` if installed) and gradient checkpointing enabled (`use_cache=False`).
  * Freeze the entire ViT vision encoder (`model.visual.requires_grad_(False)`).
  * Programmatically verify that `len(tokenizer) <= 151665` and `model.config.vocab_size >= 151921` before training (hard fail on mismatch).
  * Initialize unused action token rows `[151665..151920]` in `embed_tokens` and `lm_head` to the mean of existing token embeddings (`+ 1e-3` Gaussian jitter) so initial action logits are well-conditioned.
  * Attach PEFT LoRA (`r=32, lora_alpha=64, lora_dropout=0.05, ensure_weight_tying=True`) to all LLM linear projections (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`) plus `modules_to_save=["embed_tokens", "lm_head"]` (dedicated embedding LR `5e-4` vs LoRA LR `2e-4`).
* **Training Modes:**
  * `--overfit-n 10 --max-steps 80`: Mandatory **10-episode overfit gate** — logs training loss, exact action token accuracy, and open-loop detokenized velocity MAE (m/s) every 20 steps.
  * Full SFT (`1.0 epoch`, cosine LR schedule, 3% warmup, `grad_accum=8`, `max_grad_norm=1.0`):
    * Logs train loss, val loss, and **open-loop action MAE (m/s)** on 50 held-out val episodes every `0.5` epochs.
    * **Multi-Checkpoint Saving (from `imitation-learning`):** Saves checkpoints at **epoch 0.5 and 1.0** (alongside `configs/tokenizer.yaml` and `configs/sim_default.yaml` inside every checkpoint dir so normalization/resolution never drifts!) so Phase 3 selects the winner by **closed-loop MuJoCo rollouts**, not val loss alone.

### Workstream 2C: Merge, Quantize & Hub Export (`train/export_merge.py`)
* Loads a LoRA + `modules_to_save` checkpoint (`ckpt_ep1.0` by default), calls `merge_and_unload()`, saves the merged `bf16` model + processor + `tokenizer.yaml` metadata, and pushes all checkpoints to private Hugging Face model repo **`bhataktiAtama/drone-roma-qwen25vl-3b`** (`ckpt_ep0.5`, `ckpt_ep1.0`, and `merged_bf16`).
* Keeps Phase 3 deployment clean for both direct `transformers` KV-cached rollout eval and `vLLM` serving.

### Workstream 2D: RunPod Queues (`queues/phase2_overfit.json`, `queues/phase2_sft.json`)
* **`queues/phase2_overfit.json`** (Run first, ~12 min, ~\$0.15):
  1. `phase2_download_dataset` (`bhataktiAtama/drone-roma-v1` → `data_v1`)
  2. `phase2_overfit_10ep` (`train_sft.py --overfit-n 10 --max-steps 80` → writes `outputs/phase2_overfit_metrics.json`)
* **`queues/phase2_sft.json`** (Run only after Gate 2 passes, ~4.2–5 hrs, ~\$3.05–\$3.60):
  1. `phase2_download_dataset`
  2. `phase2_sft_1ep` (`--epochs 1.0`, saves `ckpt_ep0.5`, `ckpt_ep1.0` + `outputs/phase2_sft_metrics.json`)
  3. `phase2_merge_and_push_hf` (merges `ckpt_ep1.0` → `merged_bf16` and pushes all checkpoints to `bhataktiAtama/drone-roma-qwen25vl-3b`)

---

## 4. Verification Gates (Exit Criteria)

| Gate | Test | Pass Criterion |
| :--- | :--- | :--- |
| **0. RunPod Balance & Budget Check** | Query live RunPod balance (`scripts/check_runpod_balance.py --estimated-usd ...`) before **each** burst | Account balance `>= estimated_cost × 1.5` (e.g. `>= $0.22` for overfit gate, `>= $4.58` for full 1-epoch SFT). **If insufficient, halt and inform the user before provisioning any pod.** |
| **1. Local Loader & Collator** | `pytest tests/test_dataset.py` (using mock processor) | Verified `336×196` resize, exact `84` visual tokens/frame alignment, `-100` loss masking, zero NaNs. |
| **2. 10-Episode Overfit Gate (RunPod)** | `runpod-burst run --queue queues/phase2_overfit.json` | Action token accuracy `> 92%`, open-loop detokenized velocity MAE `< 0.015 m/s` (**PASSED: `94.7%` acc, `0.0019 m/s` MAE**). |
| **3. Full 1-Epoch SFT (RunPod)** | `runpod-burst run --queue queues/phase2_sft.json` | Smooth loss convergence, held-out val open-loop velocity MAE `< 0.05 m/s`, checkpoints (`ckpt_ep0.5`, `ckpt_ep1.0`, `merged_bf16`) + `tokenizer.yaml` uploaded to `bhataktiAtama/drone-roma-qwen25vl-3b`, pod auto-terminated. |

---

> **Status:** All Phase 2 gates (0–3) passed on `phase2-sft-training` (`ckpt_ep1.0`: `loss=0.2304`, `action_token_acc=87.92%`, `vel_mae=0.0019 m/s`, uploaded to `bhataktiAtama/drone-roma-qwen25vl-3b`). Ready for Phase 3 closed-loop MuJoCo evaluation.
