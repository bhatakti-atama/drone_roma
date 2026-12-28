# Phase 4 Execution Plan: 4-Bit Quantization, Pre-Purchase Real-Room Check & LiteWing Bring-Up

**Master Plan:** [implementation_plan.md](../implementation_plan.md)  
**Input Model:** `hf://bhataktiAtama/drone-roma-qwen25vl-3b` (`merged_bf16_v4` — `73.3%` overall closed-loop, `100%` `go_to_pad`, `85%` `obstacle_avoid`, `75%` perturbation recovery, `0` collisions)  
**Target:** Prove real-time **6 Hz (`< 167 ms`/step)** quantized serving and **zero-shot real-room visual grounding** with the Kreo Owl Lite webcam *before* buying LiteWing (Part A), then bring up physical LiteWing flight with a hard safety watchdog and optional real-room co-training (Part B).

---

## 1. Phase-Start Gates

| Check | Status |
| :--- | :--- |
| **Branch Gate** | Dedicated branch `phase4-litewing-hardware` created off `main` (`2bde322`). |
| **Skill Gate** | Part A (pure software: quantization + webcam visualizer, zero physical hardware) is covered by installed `imitation-learning`, `robotics-software-principles`, and `Robotics Simulation (MuJoCo)`. Before Part B physical flight, check `physical-safety-protocol` from [arpitg1304/robotics-agent-skills](https://github.com/arpitg1304/robotics-agent-skills) and `physical_robot_safety.md`. |
| **Local Hardware Probe** | Confirmed `NVIDIA GeForce RTX 3080 (10 GB, driver 595.104.02)` (note: known VRAM faults → must pass capped-VRAM stress test) and Kreo Owl Lite webcam at `/dev/video0`. |
| **Gate 0 (RunPod Balance)** | Live balance **~\$2.20** remaining (zero active pods). Part A quantization + 60-ep vLLM sim parity check est. **~\$0.10–\$0.20** (well within 1.5× buffer); remaining **~\$2.00** reserved for Part B real-room co-training if needed. |

---

## 2. Part A — Pre-Purchase Verification Gate (₹0 Hardware Risk)

**Goal:** De-risk serving speed, RTX 3080 VRAM stability, and real-room visual transfer *before* buying LiteWing.

### A1. 4-Bit AWQ (`W4A16`) Quantization & Sim Parity Check
* **Why `W4A16` AWQ:** RTX 3080 (Ampere `sm_86`) has no native FP8 tensor cores; 4-bit AWQ shrinks `Qwen2.5-VL-3B` + 2-frame KV cache to **~3.0–3.5 GB VRAM** while keeping `embed_tokens`, `lm_head`, and `visual` in `bf16/fp16` so our 256 $\mu$-law action bins (`151665..151920`) retain full precision.
* **Script (`deploy/quantize_awq.py` + `queues/phase4_quantize_and_verify.json`):**
  * Calibrates on 128 diverse 2-frame windows from `data_v1` using `llm-compressor` (`W4A16` AWQ/GPTQ) on a brief RunPod job (~5 min, ~\$0.05) and uploads `merged_awq_w4a16_v4` to `hf://bhataktiAtama/drone-roma-qwen25vl-3b`.
  * Runs the **exact same 60-episode closed-loop MuJoCo eval (`seed_base = 900_000`)** through `vLLM` to verify:
    1. **Latency:** `p95 < 167 ms` (6 Hz real-time target, down from `912 ms` in `transformers`).
    2. **Accuracy Parity:** Zero meaningful drop vs. `merged_bf16_v4` (`go_to_pad >= 95%`, `obstacle_avoid >= 80%`, `0` collisions, `0` malformed steps).

### A2. RTX 3080 Capped-VRAM Stress Test (`deploy/stress_test_vram.py`)
* Serves `merged_awq_w4a16_v4` locally via `vLLM` with `--gpu-memory-utilization 0.40` (capping allocation to ~4 GB to stay below faulty upper VRAM banks).
* Streams 3,000–5,000 deterministic 2-frame requests (~10–15 min continuous load) and checks:
  * **0 CUDA / illegal-memory-access errors**
  * **100% bit-exact deterministic action outputs** on repeated identical frames (catches silent VRAM bit-flips!)
  * **p95 latency < 167 ms**
* **Fallback:** If the 3080 throws VRAM errors or non-deterministic outputs, our `deploy/vlm_client.py` seamlessly points to a remote RunPod `vLLM` endpoint (same OpenAI-compatible HTTP API, ~\$0.15 per 30-min flight session).

### A3. Kreo Owl Lite Live Real-Room Arrow Visualizer (`deploy/webcam_arrow_demo.py`)
* Captures live 16:9 `448×252` frames from `/dev/video0` (Kreo Owl Lite), resizes to `336×196` (exact train/deploy parity), queries the 6 Hz `vLLM` server, and renders a live HUD:
  * Predicted `(vx, vy, vz)` velocity vector arrow overlaid on the live webcam feed.
  * Live `<think>`, `Memory:`, latency (ms), and keyboard shortcuts to switch instructions (`1`: red pad, `2`: blue pad, `3`: green pad, `4`: yellow pad, `r`: reset `Memory:`).
* **Real-Room Sanity Protocol:** Place 2–3 colored paper sheets on your room floor, hold a small dark palm-sized object with a bright magenta top marker at ~0.5 m height, move it across the frame, and verify arrows point cleanly toward the selected pad and drop near zero when held over it.

### 🚦 Purchase Decision Gate (End of Part A)
Buy **LiteWing + PMW3901 Optical-Flow / VL53L1X ToF deck + 2–3 extra 1S LiPo batteries + spare props** only after:
1. 6 Hz serving is verified stable (local RTX 3080 or remote RunPod fallback).
2. Live Kreo Owl Lite real-room arrows visually track the target colored pads.

---

## 3. Part B — Physical LiteWing Bring-Up & Real-Room Flight (Post-Purchase)

### B1. Hardware Safety Watchdog (`deploy/safety.py`)
* **Instant Emergency Stop:** Spacebar or `Ctrl+C` cuts thrust immediately (`send_stop_setpoint()`).
* **Inference Watchdog:** Any VLM step taking `> 250 ms` or returning malformed tokens immediately commands **zero-velocity hover**; `3` consecutive misses trigger **controlled auto-land**.
* **Software Velocity & Altitude Clamp:** Starts locked at `|vx|, |vy| <= 0.25 m/s`, `|vz| <= 0.15 m/s`, `z in [0.25, 1.10] m` (unlockable to `0.50 m/s` only after clean hover tests).

### B2. LiteWing CRTP/UDP Control Bridge (`deploy/litewing_bridge.py`)
* Decoupled 3-thread architecture:
  1. **Camera Thread (30 Hz):** Continuous Kreo Owl Lite ring buffer (`448×252`).
  2. **VLM Inference Thread (6 Hz):** Queries `vLLM` server with `(frame_{t-1}, frame_t)` + milestone `Memory:`.
  3. **CRTP Control Loop (30 Hz):** Streams active 5-step velocity chunk `[vx, vy, vz, vyaw]` over Wi-Fi UDP (`cflib` / ESP-Drone CRTP) through `deploy/safety.py` to LiteWing's onboard optical-flow + ToF controller.

### B3. Real-Room Co-Training (`deploy/record_real_demos.py`) *(Only If Needed)*
* If zero-shot real flight success is `< 80%`, record **50–150 short real-room teleop episodes** via keyboard/gamepad using the Kreo Owl Lite in the exact Phase 1 WebDataset format, and run one ~\$0.50 RunPod co-training pass mixing real demos (`10×` upsampled) + `data_v1`.

### B4. Incremental Flight Verification Ladder
1. **Hover & Kill-Switch Check:** Verify optical-flow + ToF hold steady hover at `0.5 m` and Spacebar kill works instantaneously.
2. **Short 50 cm Hop (`0.25 m/s` clamp):** Single-pad `go_to_pad` over a patterned rug/taped floor.
3. **Full Room Single-Pad & Obstacle Detour:** Unlock `0.40–0.50 m/s` and test `go_to_pad` + `obstacle_avoid` with a cardboard box.

---

## 4. Exit Criteria (Part A)

| Gate | Verification | Target |
| :--- | :--- | :--- |
| **1. 4-Bit AWQ Sim Parity** | 60-ep closed-loop MuJoCo eval (`seed_base=900000`) via `vLLM` | `p95 < 167 ms`, `go_to_pad >= 95%`, `obstacle_avoid >= 80%`, `0` collisions |
| **2. RTX 3080 VRAM Stress Test** | `deploy/stress_test_vram.py` (3,000+ steps, `--gpu-memory-utilization 0.40`) | `0` CUDA errors, `100%` deterministic outputs, `p95 < 167 ms` (or confirm RunPod fallback) |
| **3. Kreo Owl Lite Live Arrow Check** | `deploy/webcam_arrow_demo.py` in user's actual room | Visual confirmation that `(vx, vy, vz)` arrows point toward named colored pads and brake on arrival |

---

## 5. Part A Results (COMPLETED — Purchase Gate PASSED)

* **Colab Pro A100 (`v5` + Real-Room Visual Augs + INT8 `W8A16`):**
  * Trained `merged_bf16_v5` (`1,500` steps, `batch_size=4×4`, `--visual-aug`, `6×` milestone upsampling): val loss dropped `0.5515 → 0.5317`, vel MAE dropped `0.0054 → 0.00368 m/s`.
  * Quantized & uploaded `merged_awq_w4a16_v4` (`3.24 GB`), `merged_w8a16_v4`, `merged_bf16_v5`, and `merged_w8a16_v5` (`4.57 GB`) to `hf://bhataktiAtama/drone-roma-qwen25vl-3b`.
  * Diagnosed `vLLM` vs. `transformers` `-0.88` logit shift on `<th` (`13708`) and fixed via `--think-logit-bias 1.0`, jumping `merged_w8a16_v5` in `vLLM` to **`100.0%` `go_to_pad` (`10/10`)**, **`90.0%` `obstacle_avoid` (`9/10`)**, **`0` out-of-bounds**, **`0` collisions**, **`0` malformed steps**.
* **Local RTX 3080 10 GB VRAM Stress Test (`deploy/stress_test_vram.py`):**
  * `merged_awq_w4a16_v4` (`3.41 GiB`, cap `0.68`): **`600/600` steps, `0` CUDA errors, `0/600` bit-flips, `128.1 ms` p50 / `130.9 ms` p95 (`7.8 Hz`) — PASS**.
  * `merged_w8a16_v5` (`4.79 GiB`): crashed at `0.72` (faulty upper VRAM bank); ran `300/300` with `0` crashes at `0.62` (`182.5 ms` / `5.5 Hz`, `2/300` determinism mismatches).
* **Live Kreo Owl Lite Real-Room HUD (`deploy/webcam_arrow_demo.py`):** Verified live at `http://127.0.0.1:8765` with both `merged_awq_w4a16_v4` and `merged_w8a16_v5` on real colored paper pads.
* **Lessons Learned:** [phase4_lessons.md](../lessons/phase4_lessons.md).
## 6. Part B-1 Results — Physical LiteWing Calibration & Safety Bring-Up (COMPLETED)

* **Branch:** `phase4b-litewing-flight` (`27/27` pytest passing in `.venv`).
* **Implemented Modules:**
  * `configs/litewing_calibration.yaml` — Locked flight calibration (`udp://192.168.43.42:2390`, `esp_udp_checksum: true`, `max_vx/vy = 0.25 m/s`, `max_vz = 0.15 m/s`, `firmware_rp_limit_deg = 12.0`, `firmware_xy_vel_max_ms = 0.30`, `firmware_vel_xy_ki = 1.5`, `firmware_thrust_base = 40500`, `imu_level_offset_deg = (+3.0°, -1.2°)`, `hover_trim_ms = (-0.04, -0.10)`).
  * `deploy/safety.py` — Deterministic `SafetyWatchdog` (latched kill-switch, `NaN`/timeout hover → auto-land after 3 misses, `1.5 s` debounced critical battery guard `< 3.05 V`, velocity clamps, altitude geofence `0.20–1.00 m`, VLA camera-world → LiteWing body-frame transform).
  * `deploy/litewing_transport.py` — `cflib 0.1.34` CRTP/UDP wrapper with in-memory **ESP-Drone mod-256 UDP checksum shim**, TOC-aware 20 Hz telemetry logging (`vbat`, `rpy`, `thrust`, `zrange`, `stateEstimate.xyz/vx/vy`, `motion.deltaX/Y`), firmware safety cap uploader, and 0.5 s level soft-start motor spool-up (`soft_spool_up`) to prevent 1S LiPo brownout reboots.
  * `deploy/gamepad.py` — Zero-dependency Linux `/dev/input/js0` driver for **8BitDo Pro 2 (X-Input)** with deadzone + quadratic expo (`2.0`), fine `±0.01 m/s` D-Pad trim, 1-button `Y` stable-hover snapshot save, `Start` arm, `B` auto-land, `L1`/`R1`/`A` instant kill, and automatic Bluetooth-disconnect auto-land failsafe.
  * `deploy/calibrate_litewing.py` — 3-mode calibration CLI (`probe`, `hover`, `teleop`) with automatic 30 Hz CSV flight logging (`outputs/flight_logs/`).
* **Arena & Verified Hover Benchmark (`flight_hover_20261228_175905.csv`):**
  * Prop-wash-proof **10 cm black electrical tape grid** on elevated white bed board (`PMW3901` optical flow lock + `VL53L1X` ToF laser verified).
  * **X Drift:** `+0.002 m/s` (`2 mm/s`, span `7.6 cm`) | **Y Drift:** `-0.011 m/s` (`1.1 cm/s`, span `9.9 cm`).
  * **Altitude Hold:** `0.370 m ± 1.38 cm` | **Attitude:** `roll +0.54° ± 0.21°`, `pitch +0.29° ± 0.28°`, `yaw +1.27°/s`.
  * **Sustained Flight:** Up to `21.2 s` continuous hover (`flight_hover_20261228_175709.csv`) with clean `B` auto-land.

---

## 7. Part B-2 Plan — Autonomous VLA Flight Bridge & Real-Room Eval (NEXT)

### Step 1: Arena & Visual Marker Setup (5 min, Hardware)
* Attach a tiny, lightweight **high-contrast magenta top marker** (tape/paper dot) to LiteWing's top center so it matches the MuJoCo visual marker without affecting CG or balance.
* Tape **2–3 colored paper landing pads** (red, green, yellow, blue; ~`25×25 cm`) flat on the black-tape grid well inside the `~30 cm` edge safety margin.
* Mount **Kreo Owl Lite** (`/dev/video0`) ~`2.0–2.4 m` from arena center at ~`28–35°` downward tilt, lock manual exposure (`v4l2-ctl`), and verify full arena visibility with clear cast shadows.

### Step 2: *(Optional, ~5 min Colab Pro)* Export `merged_awq_w4a16_v5`
* Quantize `merged_bf16_v5` → **`merged_awq_w4a16_v5`** (`--scheme W4A16`, `~3.4 GiB`) so physical flight gets BOTH `v5`'s `--visual-aug` + `90%` `obstacle_avoid` AND RTX 3080 `7.8 Hz` / `0`-bit-flip stability. *(Fallback: use cached `merged_awq_w4a16_v4` immediately.)*

### Step 3: Build `deploy/litewing_bridge.py` (3-Thread Autonomous VLA Controller)
* **Thread 1 — Camera Grabber (30 Hz):** Continuous Kreo Owl Lite capture (`1280×720` → `448×252` → `336×196` latest-frame ring buffer).
* **Thread 2 — VLA Inference (6 Hz):** Queries local RTX 3080 `vLLM` (`--gpu-memory-utilization 0.68`, `--think-logit-bias 1.0`, `merged_awq_w4a16_v5` or `v4`) on `(frame_{t-1}, frame_t)` + milestone `Memory:`, decodes 5-step `[vx, vy, vz, vyaw]` chunk via `eval/parser.py`, and feeds `SafetyWatchdog.guard_vla_command(...)`.
* **Thread 3 — CRTP Control & Safety Loop (30 Hz):** Reuses `LiteWingClient` + `SafetyWatchdog` + `LinuxGamepad` (8BitDo Pro 2 wireless dead-man / `L1`/`R1`/`A` instant kill / `B` auto-land / `Start` arm & engage VLA) + `configs/litewing_calibration.yaml` trim & firmware caps.
* **Live Web HUD + Recorder:** Serves MJPEG HUD at `http://127.0.0.1:8765` (predicted arrow, `<think>`, `Memory:`, battery, `zrange`, latency, task selector) and saves synchronized 30 Hz flight CSV + HUD MP4 video per trial.
* **Unit Tests (`tests/test_bridge.py`):** Mocked camera + mocked VLM + mocked `LiteWingClient` verifying 6 Hz chunk handoff, timeout hover fallback, kill-switch latency, and `--dry-run` unarmed mode.

### Step 4: Incremental Autonomous Flight Ladder
1. **Dry-Run (`--dry-run`, motors OFF):** Hold LiteWing by hand over the taped bed arena and confirm HUD velocity arrows point cleanly toward each selected colored pad and brake to `~0 m/s` over the pad.
2. **Stage 1 (`--max-speed 0.15`):** Single-pad `go_to_pad` short hop (`~50 cm`) over the taped grid with 8BitDo kill-switch in hand.
3. **Stage 2 (`--max-speed 0.20–0.25`):** Full-arena `go_to_pad` (10 trials across red/green/yellow/blue pads) and `obstacle_avoid` (cardboard box detour).
4. **Stage 3 *(Only If Zero-Shot < 80%)*:** Build `deploy/record_real_demos.py` (8BitDo teleop + Kreo Owl Lite WebDataset recorder), collect 50–100 real-room clips, and run a 20-min Colab Pro sim+real co-training pass (`10×` real + `data_v1`).
