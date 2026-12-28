# Phase 4 Lessons Learned — Quantization, vLLM Parity, RTX 3080 VRAM Mapping & Live Webcam

*(Part A completed on branch `phase4-litewing-hardware`; Part B physical LiteWing flight lessons will be appended on the next branch.)*

---

## 1. Always Run an A/B Control Before Blaming Quantization (`vLLM` Logit Shift)
- **What happened:** Evaluating `merged_awq_w4a16_v4` (4-bit) and `merged_w8a16_v5` (INT8) in `vLLM` dropped `obstacle_avoid` from **`85% → 15–35%`** and `sequential_2pad` from **`35% → 0%`**, even though `go_to_pad` stayed `100%`.
- **Diagnosis:** Running an A/B control on **unquantized** `merged_bf16_v4` in `vLLM` reproduced the exact same drop (`73.3% → 36.7%`). Comparing `transformers` SDPA vs. `vLLM` on the exact same 212 `prompt_token_ids` and frame showed `vLLM`'s vision/FlashAttention kernels introduce a **`~0.88` logit shift against `<th` (token `13708`)**, flipping borderline `<think>` vs. `<act>` decisions (`66.6%` → `45.3%`).
- **Fix:** Added `--think-logit-bias 1.0` (`logit_bias={13708: 1.0}` in `vLLM` `SamplingParams`), which leaves cruising steps untouched (`<act>` wins by `+10` logits) while restoring boundary `<think>` emission — jumping `obstacle_avoid` from **`35% → 90.0%` (`9/10`, `0` out-of-bounds, `0` collisions)** in `vLLM` INT8!

## 2. Never Use OpenAI Text Completions When Action Bins Are Unused Vocab IDs
- **Lesson:** Our 256 $\mu$-law action bins live in unused Qwen2.5-VL vocab IDs `[151665..151920]`, which decode to empty strings in `tokenizer.decode()`. Always read raw `output.outputs[0].token_ids` directly from `vLLM` (`eval/eval_closed_loop.py`, `deploy/webcam_arrow_demo.py`, `deploy/stress_test_vram.py`).

## 3. Bound `mm_processor_kwargs` in `vLLM` for Small-VRAM GPUs
- **What happened:** By default, `vLLM` allocates a `16,384`-token Qwen2.5-VL vision encoder cache, causing KV-cache OOM on a 10 GB RTX 3080 sharing `~1.4–2.0 GB` with the desktop compositor.
- **Fix:** Passing `mm_processor_kwargs={"min_pixels": 28*28, "max_pixels": 336*196}` + `max_model_len=512` + `max_num_seqs=1` cut warmup from `0.35 s → 0.015 s` and kept the entire 4-bit model + activations + CUDA graphs to **`3.51 GiB`**.

## 4. Hardware-Aware VRAM Ceiling on Faulty RTX 3080 10 GB
- **Measured on local RTX 3080:**
  - `merged_awq_w4a16_v4` (`3.41 GiB`, `--gpu-memory-utilization 0.68`): **`600/600` steps, `0` CUDA errors, `0/600` determinism mismatches (100% bit-exact), `128.1 ms` p50 / `130.9 ms` p95 (`7.8 Hz`)**.
  - `merged_w8a16_v5` (`4.79 GiB`): crashed at `0.72` (`CUDA illegal memory access` in upper faulty VRAM bank); ran `300/300` steps with `0` crashes at `0.62`, but showed `2/300` (`0.67%`) determinism mismatches and `182.5 ms` (`5.5 Hz`).
- **Takeaway for Part B physical flight:** Keep total RTX 3080 allocation strictly **`<= 0.68`** (`<= 6.5 GiB`) and prefer **4-bit `W4A16`** (`3.4 GiB`, `128 ms` / `7.8 Hz`, `0` bit-flips) + `--think-logit-bias 1.0`.

## 5. Pair-Consistent Visual Augmentations + Zero-Dependency Web HUD
- **Sim-to-real augs:** In `data/window_dataset.py` (`apply_consistent_visual_aug`), brightness, contrast, white-balance, blur, JPEG quality, and slight crop are applied **identically across `(frame_{t-1}, frame_t)`** so inter-frame velocity cues stay exact.
- **Headless OpenCV conflict:** `vllm` pulls in `opencv-python-headless`, disabling `cv2.imshow`. Serving an MJPEG HUD via `FastAPI` + `uvicorn` (`deploy/webcam_arrow_demo.py`, `http://127.0.0.1:8765`) works cleanly on Wayland/COSMIC with zero GUI backend conflicts.

---

## 6. Part B-1 — LiteWing ESP32-S3 CRTP/UDP & Physical Hover Calibration Lessons

- **`cflib 0.1.34` UDP driver vs. ESP-Drone firmware:** Standard `cflib` omits the trailing modulo-256 checksum byte expected by ESP-Drone/LiteWing and requires an explicit port (`udp://192.168.43.42:2390`). An in-memory runtime patch (`install_esp_udp_checksum_patch` in `deploy/litewing_transport.py`) keeps the fix version-controlled without mutating `site-packages`.
- **`sys.canfly == 0` quirk:** LiteWing's ESP-Drone firmware leaves `sys.canfly = 0` permanently even when `sys.armed = 1` and ready to fly; gate preflight on `sys.armed == 1` and battery voltage instead.
- **1S LiPo startup brownout & sag debounce:** Jumping motors `0 → 36,000` PWM in one step caused voltage sag `< 2.9 V` and ESP32-S3 brownout reboots (resetting RAM PID caps). Adding a **0.5 s level `soft_spool_up(8000 → 26000)`** + **1.5 s debounced critical battery threshold (`< 3.05 V`)** eliminated brownouts and false liftoff aborts.
- **Optical flow floor texture & prop-wash:** Plain white boards blind the PMW3901 (`30° × 30°` FOV), and loose woven mats ripple under prop-wash (tricking optical flow into chasing the moving mat). A **10 cm black electrical-tape grid** taped flat onto the board gave rock-solid lock (`+0.002 m/s` X drift, `-0.011 m/s` Y drift, `±1.38 cm` height hold).
- **30 Hz flight CSV logging + 8BitDo Pro 2 wireless kill-switch:** Logging 20/30 Hz telemetry to `outputs/flight_logs/` immediately isolated thrust overshoot (`43000 → 40500`) and bracketed exact hover trim `(-0.04, -0.10)`. Using an 8BitDo Pro 2 in **X-Input mode** (`/dev/input/js0`, zero extra deps) with explicit `Y`-button save (no exit auto-save) and Bluetooth-disconnect auto-land made tuning fast and safe away from a wired keyboard.
