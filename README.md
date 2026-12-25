# Drone ROMA — Fixed-Camera Vision-Language-Action (VLA) Quadrotor

A real-time, fixed-camera **Vision-Language-Action (VLA)** system that flies an indoor micro-quadrotor from natural-language commands using a single static room webcam and a fine-tuned **`Qwen2.5-VL-3B-Instruct`** policy running locally at **6–7.8 Hz**.

Trained sim-first in **MuJoCo** (`bitcraze_crazyflie_2`) with optics and domain randomization matched to a **Kreo Owl Lite** FHD webcam, quantized for **vLLM**, and designed for zero-shot / low-shot sim-to-real transfer onto a **LiteWing** ESP32 micro-quad (with Optical-Flow + ToF height-hold deck).

---

## Highlights & Verified Results

* **Closed-Loop Autonomy (Unseen MuJoCo Rooms, `seed_base=900000`):**
  * **`go_to_pad`:** **`100.0%`** (`20/20` in `bf16`, `10/10` in `vLLM` INT8)
  * **`obstacle_avoid`:** **`90.0%`** (`9/10` in `vLLM` INT8 `v5` with `--think-logit-bias 1.0`; **`85.0%`** `17/20` in `bf16` `v4`)
  * **Mid-flight perturbation recovery:** **`75.0%`** (`9/12` in `bf16` `v4`)
  * **Safety:** **`0` obstacle collisions** and **`0` malformed action steps** across evaluated rollouts
* **Real-Time Local Serving (`vLLM` on consumer RTX 3080 10 GB):**
  * **`128.1 ms` p50 / `130.9 ms` p95 (`~7.8 Hz`)** with 4-bit `W4A16` (`3.41 GiB` VRAM, `600/600` bit-exact deterministic steps, `0` CUDA errors) — comfortably inside the **167 ms (6 Hz)** real-time control budget.
* **Live Real-Room Webcam HUD:**
  * Interactive zero-dependency MJPEG web HUD (`deploy/webcam_arrow_demo.py`) streaming live `(vx, vy, vz)` velocity arrows, `<think>` traces, and `Memory:` from a real **Kreo Owl Lite** webcam at `http://127.0.0.1:8765`.

---

## System Architecture

```mermaid
flowchart LR
    Cam["Fixed Room Camera<br/>(Kreo Owl Lite 40.6° fovy<br/>448x252 -> 336x196)"] --> Win["2-Frame Window<br/>(frame_{t-1}, frame_t)<br/>+ Task + Milestone Memory"]
    Win --> VLM["Qwen2.5-VL-3B VLA<br/>(vLLM W4A16/W8A16 @ 6-7.8 Hz)"]
    VLM --> Parse["Parser + μ-Law Detokenizer<br/>(256 bins, IDs 151665..151920)"]
    Parse --> Chunk["5-Step Velocity Chunk @ 30 Hz<br/>[vx, vy, vz, vyaw]"]
    Chunk --> Ctrl["240 Hz SO(3) Controller (MuJoCo)<br/>or LiteWing Flow+ToF Deck (Real)"]
```

### Key Design Choices
| Component | Specification |
| :--- | :--- |
| **Backbone** | `Qwen2.5-VL-3B-Instruct` (frozen vision encoder, LoRA `r=32, α=64`, tied `embed_tokens`/`lm_head`) |
| **Prompt Format (Anti-Copycat)** | Action-free 2-frame `(frame_{t-1}, frame_t)` + non-directional milestone `Memory:` (~212 tokens) |
| **Output Format** | `[optional <think>...</think>]<act>[20 action IDs]</act>[optional <done>]` |
| **Action Tokenization** | 256-bin $\mu$-law ($\mu = 8.0$) on unused Qwen2.5-VL vocab IDs `151665..151920` (`±[0.5, 0.5, 0.3, 0.5]`) |
| **Control Rates** | `240 Hz` inner physics (`dt = 1/240 s`), `30 Hz` velocity setpoints (`8` substeps), `6.0 Hz` policy (`5`-step chunk) |
| **Camera Optics** | `40.6°` vertical FOV (`74°` diagonal @ 16:9), `448×252` capture (`JPEG q=92, 4:4:4`), `336×196` model input (`84` tokens/frame) |
| **Dataset** | 5,000 validated episodes (`148,704` frames, `0%` drop rate) + 3 rounds of on-policy synthetic DAgger + pair-consistent real-webcam augmentations |

---

## Closed-Loop Progression

All evaluations run on identical unseen held-out seeds (`seed_base = 900_000`) with randomized room layouts, lighting, furniture clutter, camera jitter, `±10%` mass DR, and `35%` mid-flight velocity impulses:

| Iteration | Backend / Precision | Key Change | `go_to_pad` | `obstacle_avoid` | `sequential_2pad` | Overall | Collisions |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `merged_bf16` (v1) | `transformers` `bf16` | Full interleaved history *(copycat shortcut)* | `0%` (`0/20`) | — | — | `0.0%` | `0` |
| `merged_bf16_v2` | `transformers` `bf16` | Action-free 2-frame window + fixed Z-PID (`ki_z=14`) | `20%` (`2/10`) | `10%` (`1/10`) | `0%` (`0/10`) | `10.0%` | `0` |
| `merged_bf16_v3` | `transformers` `bf16` | Milestone-only `Memory:` + Round-1 DAgger | `100%` (`20/20`) | `10%` (`2/20`) | `0%` (`20/20` Pad 1) | `36.7%` | `0` |
| `merged_bf16_v4` | `transformers` `bf16` | On-policy `v3` DAgger + `5×` milestone upsampling | **`100%` (`20/20`)** | **`85%` (`17/20`)** | **`35%` (`7/20`)** | **`73.3%`** | **`0`** |
| `merged_w8a16_v5` | `vLLM` INT8 `W8A16` | `--visual-aug` + `v4` DAgger + `--think-logit-bias 1.0` | **`100%` (`10/10`)** | **`90%` (`9/10`)** | `10%` (`1/10`) | `66.7%` | **`0`** |

### Notable Engineering Discoveries
* **Open-Loop Accuracy ≠ Closed-Loop Flight:** `v1` achieved **`87.92%`** open-loop exact token accuracy (`0.0025 m/s` XYZ MAE) yet scored **`0%`** closed-loop because past `<act>` tokens in the prompt enabled a velocity-copying shortcut. Removing past actions from the prompt fixed it.
* **Non-Directional `Memory:`:** Storing raw `<think>` strings like `"Go red pad forward-right."` caused overshoots after passing a pad. Filtering `Memory:` down to non-directional state milestones (`"Red pad done."`, `"Cleared box."`) eliminated stale-direction bias.
* **`vLLM` vs. `transformers` Logit Shift:** An A/B control on unquantized weights revealed `vLLM`'s FlashAttention/vision kernels shift `<th` (token `13708`) by `~-0.88` logits relative to `transformers` SDPA, suppressing boundary `<think>` steps. Adding `--think-logit-bias 1.0` restored `obstacle_avoid` from **`35% → 90%`** in `vLLM` with zero cruising overhead.

Full phase-by-phase engineering postmortems live in [`docs/lessons/`](docs/lessons/README.md).

---

## Repository Structure

```text
drone_roma/
├── configs/                 # Physics, camera, controller, DR, and μ-law tokenizer YAML configs
├── sim/                     # MuJoCo Crazyflie room builder, 240 Hz SO(3) controller, tasks & expert
├── data/                    # μ-law tokenizer, parallel EGL generator, linter, zero-unpack tar datasets
├── train/                   # LoRA SFT (full-history & 2-frame window), merger/HF uploader
├── eval/                    # Closed-loop MuJoCo harness (transformers & vLLM), parser, DAgger collector
├── deploy/                  # W4A16/W8A16 quantizer, RTX 3080 VRAM stress test, live Kreo Owl Lite web HUD
├── notebooks/               # 1-click Google Colab Pro A100 notebook (v5 + visual aug + INT8)
├── queues/                  # RunPod burst job queues (dataset gen, SFT, DAgger, quantization)
├── scripts/                 # RunPod balance budget gate checker
├── tests/                   # Local pytest suite (13 tests covering physics, tokenizer, dataset, parser)
└── docs/                    # Master implementation plan, phase plans, and lessons learned
```

---

## Quickstart

### 1. Local Simulation & Test Suite (CPU/EGL)
```bash
uv sync
.venv/bin/pytest -v
```

### 2. Local Real-Time Serving Environment (`vLLM` + Webcam HUD)
```bash
uv venv .venv-vllm --python 3.11
uv pip install --python .venv-vllm/bin/python \
  vllm huggingface-hub hf-xet qwen-vl-utils pyarrow pyyaml pillow numpy opencv-python
```

### 3. Run the Live Kreo Owl Lite Real-Room Arrow HUD
```bash
VLLM_WORKER_MULTIPROC_METHOD=spawn .venv-vllm/bin/python -m deploy.webcam_arrow_demo \
  --camera 0 \
  --model-dir checkpoints/local_awq_v4/merged_awq_w4a16_v4 \
  --gpu-memory-utilization 0.68 \
  --dtype half \
  --think-logit-bias 1.0 \
  --host 127.0.0.1 \
  --port 8765
```
Open `http://127.0.0.1:8765` — use keys `1`–`6` to switch tasks (Red / Blue / Green / Yellow / Obstacle / 2-Pad), `r` to reset `Memory:`, and `s` to save annotated snapshots.

### 4. Quantize & Benchmark in MuJoCo (`vLLM`)
```bash
# Quantize a merged bf16 checkpoint to W4A16 or W8A16 (compressed-tensors)
python3 -m deploy.quantize_awq \
  --base-repo <hf-repo-or-local-path> --base-subdir merged_bf16_v5 --scheme W8A16

# Run 60-episode closed-loop MuJoCo evaluation
VLLM_WORKER_MULTIPROC_METHOD=spawn python3 -m eval.eval_closed_loop \
  --model-repo <model-path> --subdir merged_w8a16_v5 \
  --mode window2 --backend vllm --dtype half --think-logit-bias 1.0 \
  --sim-config configs/sim_default.yaml --episodes-per-family 20 --seed-base 900000
```

---

## Roadmap

- [x] **Phase 1:** MuJoCo Crazyflie room simulator, 240 Hz SO(3) controller, $\mu$-law tokenizer, 5,000-episode dataset pipeline
- [x] **Phase 2:** `Qwen2.5-VL-3B` LoRA SFT with zero-unpack byte-offset WebDataset loader & HF Hub export
- [x] **Phase 3:** Closed-loop MuJoCo benchmark, anti-copycat 2-frame window, milestone memory, Z-PID fix, and 2-round DAgger (`0% → 73.3%`)
- [x] **Phase 4A:** 4-bit/INT8 quantization, `vLLM` `<think>` logit-bias parity fix (`100%` `go_to_pad`, `90%` `obstacle_avoid`), RTX 3080 `7.8 Hz` stress test, real-room visual augmentations, and live Kreo Owl Lite web HUD
- [ ] **Phase 4B *(Next)*:** Physical **LiteWing** ESP32 CRTP/UDP control bridge, hardware safety watchdog (Spacebar kill + timeout auto-land), and optional real-room co-training

---

## Documentation

* [Master Implementation Plan](docs/implementation_plan.md)
* [Phase 1 Plan — Sim & 5k Dataset](docs/phases/phase1_sim_and_data.md) · [Phase 1 Lessons](docs/lessons/phase1_lessons.md)
* [Phase 2 Plan — Qwen2.5-VL-3B SFT](docs/phases/phase2_sft_training.md) · [Phase 2 Lessons](docs/lessons/phase2_lessons.md)
* [Phase 3 Plan — Closed-Loop Eval & DAgger](docs/phases/phase3_closed_loop_eval_dagger.md) · [Phase 3 Lessons](docs/lessons/phase3_lessons.md)
* [Phase 4 Plan — Quantization & LiteWing Hardware](docs/phases/phase4_litewing_hardware.md) · [Phase 4 Lessons](docs/lessons/phase4_lessons.md)
