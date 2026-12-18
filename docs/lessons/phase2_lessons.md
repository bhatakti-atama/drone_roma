# Phase 2 Lessons Learned: Qwen2.5-VL-3B LoRA SFT

**Outcome:** Passed Gate 2 overfit (`94.7%` acc, `0.0019 m/s` MAE) and completed full 1.0-epoch SFT (`4,750` train episodes), achieving **`87.92%` exact action token accuracy** and **`0.0019 m/s` (`2.5 mm/s` XYZ) open-loop velocity MAE** on 50 unseen validation episodes. Uploaded `ckpt_ep0.5`, `ckpt_ep1.0`, and `merged_bf16` to `hf://bhataktiAtama/drone-roma-qwen25vl-3b`.

---

## 1. Never Unpack 150k+ Tiny Files onto a Cloud Container Filesystem
* **What happened:** Downloading all 50 `.tar` shards (4.2 GB) from HF Hub took only **14–22 seconds**, but unpacking 148,704 JPEGs + 5,000 JSONs into one flat directory (`data_v1/unpacked/`) stalled for 13+ minutes due to POSIX directory/inode lock overhead on RunPod `/workspace`.
* **Fix:** Switched `data/dataset.py` to **zero-unpack byte-offset tar indexing** — scans 50 tar headers in `< 0.5 s` and reads episodes directly via `seek(offset_data)` using per-worker lazy file handles. Zero unpacking, zero extra disk space, and 14-second pod data setup.

## 2. Pin `torchvision` to the Container's Pre-Installed `torch` ABI
* **What happened:** Installing `torchvision --no-deps` on `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` pulled the latest `torchvision` (built for `torch 2.10+`), causing `RuntimeError: operator torchvision::nms does not exist`.
* **Fix:** Pin **`torchvision==0.24.1`** (`--index-url https://download.pytorch.org/whl/cu128`) to match `torch 2.9.1+cu128`, and add a 1-line import smoke check right at the end of `bootstrap_cmd` so ABI mismatches fail in 5 seconds instead of after downloading 7 GB of weights.

## 3. Disable `transformers` 5.x Experimental Hub Kernels (`use_kernels=False`)
* **What happened:** `transformers 5.x` defaults to auto-fetching community kernels on every `model.train()` / `model.eval()` call, firing 1,000+ HTTP requests to `huggingface.co/api/organizations/kernels-community/overview` until HF returned `429 Too Many Requests` at step 25. Also, `Qwen2_5_VLConfig` moved `vocab_size` off the top-level config object.
* **Fix:** Pass `use_kernels=False` in `from_pretrained(...)` + `pip uninstall -y kernels` in bootstrap, read `vocab_size` from `model.get_input_embeddings().weight.shape[0]`, and resolve the vision encoder safely across `model.visual` / `model.model.visual`.

## 4. Handle Tied Embeddings & Action-Token LR Explicitly
* **What happened:** `Qwen2.5-VL-3B-Instruct` ties `embed_tokens` and `lm_head`. Without `ensure_weight_tying=True`, PEFT duplicated both matrices (`696M` trainable params + merge warning). Also, `lr_embeddings = 5e-5` moved freshly initialized action token slots `[151665..151920]` too slowly.
* **Fix:** Set `ensure_weight_tying=True` (cut trainable params from `696M → 385M` and ensured clean `merge_and_unload()`) and raised `lr_embeddings` to `5e-4`, driving smooth convergence in a single epoch.

## 5. Calibrate Full-Run Cost From the Overfit Gate + Enforce Gate 0
* **What happened:** Measuring real throughput during the 10-episode overfit gate (`~3.2–3.8 s/episode` on `RTX PRO 4500 Blackwell`, `$0.72/hr`) showed 2 epochs would cost ~\$6.10 (exceeding our \$6.07 balance), whereas 1.0 full epoch cost ~\$3.60 and still hit `0.0019 m/s` val MAE while leaving **\$2.32** for Phase 3.
* **Lesson:** Always measure real step time on a 5–10 minute overfit gate first, and enforce **Gate 0 (live RunPod balance ≥ 1.5× estimated cost)** before every multi-hour run.

## 6. Fresh-Agent Pre-Commit Review Catches Real Drift
* **What happened:** Before committing `phase2-sft-training`, our fresh read-only reviewer subagent caught a stale `--merge-ckpt ckpt_ep2.0` CLI default in `train/export_merge.py` (which would have raised `FileNotFoundError` against 1-epoch checkpoints) plus stale 2-epoch doc text.
* **Lesson:** Keep the two-gate pre-commit workflow (Docs Consistency + Fresh-Agent Review) mandatory on every commit.
