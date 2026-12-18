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
* **Total training tokens:** `4,750 eps × ~3,150 tokens ≈ 15M tokens/epoch` → **~30M tokens for 2 epochs**.
* **Estimated RunPod Cost (fits well inside your ~\$5.89 remaining balance!):**
  * **Gate 1 (10-episode overfit test):** ~5 min on 32–48 GB GPU ≈ **~\$0.06**
  * **Full 2-epoch SFT:** ~1.0–1.5 hrs on L40S (48 GB, ~\$0.79–\$1.09/hr) or RTX PRO 4500 Blackwell (32 GB, \$0.72/hr) ≈ **~\$0.85 – \$1.65**
  * **Merge + Export + HF Hub push:** ~3 min ≈ **~\$0.05**

---

## 3. Workstreams & Technical Specifications

### Workstream 2A: Config & Dataset Loader (`configs/train_qwen25vl_3b.yaml`, `data/dataset.py`)
* **Dataset Sync Helper (`data/download_from_hf.py`):** Downloads `bhataktiAtama/drone-roma-v1` straight from Hugging Face Hub (`snapshot_download` via `hf-xet`) to `/workspace/data_v1` in ~20–30 s on the RunPod pod.
* **Episode Dataset (`data/dataset.py`):**
  * Reads `episodes.parquet` filtered by `split` (`"train"` or `"val"`) and indexes the WebDataset `.tar` shards into a fast episode index (or unpacks shards to `/workspace/data_v1/unpacked/` once on pod startup for random-access shuffling across epochs).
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
  * Attach PEFT LoRA (`r=32, lora_alpha=64, lora_dropout=0.05`) to all LLM linear projections (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`) plus `modules_to_save=["embed_tokens", "lm_head"]` (or dedicated embedding LR group `5e-5` vs LoRA LR `2e-4`).
* **Training Modes:**
  * `--overfit-n 10 --max-steps 150`: Mandatory **10-episode overfit gate** — logs training loss, exact action token accuracy, and open-loop detokenized velocity MAE (m/s) every 25 steps.
  * Full SFT (`2 epochs`, cosine LR schedule, 3% warmup, `grad_accum=8`, `max_grad_norm=1.0`):
    * Logs train loss, val loss, and **open-loop action MAE (m/s)** on 50 held-out val episodes every `0.5` epochs.
    * **Multi-Checkpoint Saving (from `imitation-learning`):** Saves checkpoints at **epoch 0.5, 1.0, 1.5, and 2.0** (alongside `configs/tokenizer.yaml` and `configs/sim_default.yaml` inside every checkpoint dir so normalization/resolution never drifts!) so Phase 3 selects the winner by **closed-loop MuJoCo rollouts**, not val loss alone.

### Workstream 2C: Merge, Quantize & Hub Export (`train/export_merge.py`)
* Loads a LoRA + `modules_to_save` checkpoint, calls `merge_and_unload()`, saves the merged `bf16` model + processor + `tokenizer.yaml` metadata, and pushes checkpoints to private Hugging Face model repo **`bhataktiAtama/drone-roma-qwen25vl-3b`** (`lora_ep1.0`, `lora_ep1.5`, `lora_ep2.0`, and `merged_bf16`).
* Keeps Phase 3 deployment clean for both direct `transformers` KV-cached rollout eval and `vLLM` serving.

### Workstream 2D: RunPod Queues (`queues/phase2_overfit.json`, `queues/phase2_sft.json`)
* **`queues/phase2_overfit.json`** (Run first, ~5–8 min, ~\$0.08):
  1. `download_dataset` (`bhataktiAtama/drone-roma-v1` → `/workspace/data_v1`)
  2. `overfit_10ep` (`train_sft.py --overfit-n 10 --max-steps 150` → writes `outputs/overfit_metrics.json`)
* **`queues/phase2_sft.json`** (Run only after Gate 1 passes, ~1.5 hrs, ~\$1.20):
  1. `download_dataset`
  2. `train_sft_2ep` (saves `ep0.5, ep1.0, ep1.5, ep2.0` + `outputs/sft_metrics.json`)
  3. `export_and_push_hf` (pushes LoRA checkpoints + merged `bf16` model to `bhataktiAtama/drone-roma-qwen25vl-3b`)

---

## 4. Verification Gates (Exit Criteria)

| Gate | Test | Pass Criterion |
| :--- | :--- | :--- |
| **0. RunPod Balance & Budget Check** | Query live RunPod balance (`scripts/check_runpod_balance.py --required-usd ...`) before **each** burst | Account balance `>= estimated_cost × 1.5` (e.g. `>= $0.25` for overfit gate, `>= $2.50` for full 2-epoch SFT). **If insufficient, halt and inform the user before provisioning any pod.** |
| **1. Local Loader & Collator** | `pytest tests/test_dataset.py` (using `data_local/smoke` + mock processor) | Verified `336×196` resize, exact `84` visual tokens/frame alignment, `-100` loss masking, zero NaNs. |
| **2. 10-Episode Overfit Gate (RunPod)** | `runpod-burst run --queue queues/phase2_overfit.json` | Train loss `< 0.15`, action token accuracy `> 92%`, open-loop detokenized velocity MAE `< 0.015 m/s`. |
| **3. Full 2-Epoch SFT (RunPod)** | `runpod-burst run --queue queues/phase2_sft.json` | Smooth loss convergence, held-out val open-loop velocity MAE `< 0.05 m/s`, checkpoints (`ep1.0`, `ep1.5`, `ep2.0`) + `tokenizer.yaml` uploaded to `bhataktiAtama/drone-roma-qwen25vl-3b`, pod auto-terminated. |

---

> **Ready to execute:** Once you approve Phase 2, we'll build Workstreams 2A–2D, pass Gate 1 locally (`pytest`), and run the ~5-minute **Gate 2 (10-episode overfit)** on RunPod before launching the full 2-epoch SFT run.
