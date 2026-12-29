# Project Progress & Session Handoff — Drone ROMA

**Last Updated:** 2026-12-28  
**Git Branch:** `phase4b-litewing-flight` (Phase 4B-1 calibration & safety bring-up complete)  
**Next Milestone:** **Phase 4B-2 — Autonomous VLA Flight Bridge (`deploy/litewing_bridge.py`) & Real-Room Trials** (continue on `phase4b-litewing-flight`).

---

## 1. Completed Phases Summary

| Phase | Status | Key Deliverables & Verified Numbers |
| :--- | :---: | :--- |
| **Phase 1: Sim & 5k Dataset** | DONE (`f4427c1`) | MuJoCo `bitcraze_crazyflie_2` room matched to Kreo Owl Lite (`40.6°` `fovy`, `448×252` capture → `336×196` train, `240 Hz` SO(3) controller, `30 Hz` chunks, `6.0 Hz` policy). Generated & validated **5,000 episodes (`148,704` frames, `0%` drops)** → `hf://datasets/bhataktiAtama/drone-roma-v1`. |
| **Phase 2: LoRA SFT** | DONE (`496e5fa`) | `Qwen2.5-VL-3B-Instruct` LoRA (`r=32, α=64`, frozen vision, tied `embed_tokens`/`lm_head`, 256-bin $\mu$-law vocab `151665..151920`), zero-unpack byte-offset tar loader, RunPod Gate 0 budget checker (`scripts/check_runpod_balance.py`). Open-loop: `87.92%` exact token acc, `0.0025 m/s` XYZ MAE. |
| **Phase 3: Closed-Loop Eval & DAgger** | DONE (`2bde322`) | Fixed copycat shortcut via action-free 2-frame window + non-directional milestone `Memory:`, fixed Z-PID (`ki_vel_z=14.0, kp_vel_z=8.0`), ran 2 rounds of on-policy synthetic DAgger + `5×` milestone upsampling. Closed-loop `merged_bf16_v4` (`60` unseen seeds `seed_base=900000`): **`73.3%` overall** (`go_to_pad 20/20 = 100%`, `obstacle_avoid 17/20 = 85%`, `sequential_2pad 7/20 = 35%`, `perturbation_recovery 9/12 = 75%`, `0` collisions, `0` malformed). |
| **Phase 4A: Quantization, vLLM & Real-Room Check** | DONE (`59272e2`) | Added pair-consistent real-webcam visual augmentations (`--visual-aug`), trained `merged_bf16_v5` on Colab Pro A100 (`loss 0.5317`, `vel_mae 0.00368 m/s`), exported `W4A16` & `W8A16` checkpoints, diagnosed & fixed `vLLM` `<think>` `-0.88` logit shift (`--think-logit-bias 1.0` → `merged_w8a16_v5`: **`100%` `go_to_pad`**, **`90%` `obstacle_avoid`**, `0` out-of-bounds, `0` collisions). Verified RTX 3080 local serving (`128 ms` / `7.8 Hz` on 4-bit AWQ) and live Kreo Owl Lite real-room arrow HUD (`http://127.0.0.1:8765`). |
| **Phase 4B-1: LiteWing Calibration & Safety Bring-Up** | DONE (`phase4b-litewing-flight`) | Built `deploy/safety.py`, `deploy/litewing_transport.py` (in-memory ESP-Drone UDP mod-256 checksum shim + 0.5 s level soft spool-up), `deploy/gamepad.py` (zero-dep Linux `/dev/input/js0` driver for 8BitDo Pro 2 X-Input), `deploy/calibrate_litewing.py` (30 Hz CSV logger + `Y`-key snapshot), and `configs/litewing_calibration.yaml`. Built 10 cm black-tape optical-flow grid arena. Achieved **31.9 s untethered free-flight hover** (`flight_hover_20261229_104101.csv`): **`+0.006 m/s` X drift**, **`-0.010 m/s` Y drift**, **`0.360 ± 0.011 m` Z hold**, **`+0.19°/s` yaw** (`27/27` pytest passing). |

---

## 2. Checkpoints, Datasets & Local Environments

* **Hugging Face Private Dataset:** `bhataktiAtama/drone-roma-v1` (5,000 episodes, 4,750 train / 250 val)
* **Hugging Face Private Model Repo:** `bhataktiAtama/drone-roma-qwen25vl-3b`
  * `ckpt_ep0.5`, `ckpt_ep1.0`, `merged_bf16` (Phase 2)
  * `merged_bf16_v2`, `merged_bf16_v3`, `merged_bf16_v4` (Phase 3)
  * `merged_awq_w4a16_v4` (`3.24 GB`, 4-bit AWQ), `merged_w8a16_v4` (INT8)
  * `merged_bf16_v5` (real-room `--visual-aug` + `v4` DAgger), `merged_w8a16_v5` (`4.57 GB`, INT8)
* **Local Cached Checkpoints (gitignored):**
  * `checkpoints/local_awq_v4/merged_awq_w4a16_v4` (`3.41 GiB` VRAM in vLLM, **`128.1 ms` p50 / `7.8 Hz`**, `600/600` steps `0` errors / `0` bit-flips at `--gpu-memory-utilization 0.68`)
  * `checkpoints/local_w8a16_v5/merged_w8a16_v5` (`4.79 GiB` VRAM in vLLM, `182.5 ms` p50 / `5.5 Hz`, `0` crashes at `--gpu-memory-utilization 0.62`, `2/300` determinism mismatches; **crashes at `0.72`** due to faulty upper VRAM bank!)
* **Local Python Environments (gitignored):**
  * `.venv/` — MuJoCo + `cflib 0.1.34` + pytest (`27/27` passing via `.venv/bin/pytest -v`)
  * `.venv-vllm/` — `vllm 0.35.0`, `torch 2.14.0`, `transformers 5.25.1`, `compressed-tensors 0.20.1`, `opencv-python`, `fastapi`, `uvicorn`, `pyarrow`
* **Hardware & Cloud Accounts:**
  * **Local GPU:** `NVIDIA GeForce RTX 3080 10 GB` — keep vLLM `--gpu-memory-utilization <= 0.68` (`<= 6.5 GiB`) to avoid upper VRAM faults; prefer **4-bit `W4A16`** (`~3.4 GiB`, `128 ms`, `0` bit-flips) + `--think-logit-bias 1.0` for live physical flight!
  * **Drone:** LiteWing ESP32-S3 + PMW3901 Optical Flow (`bcFlow2=1`) + VL53L1X ToF (`bcZRanger2=1`) on Wi-Fi `udp://192.168.43.42:2390` (calibrated in `configs/litewing_calibration.yaml`: `hover_trim_ms=(+0.01, -0.03)`, `firmware_thrust_base=40500`).
  * **Controller:** 8BitDo Pro 2 (X-Input mode, `/dev/input/js0`) for wireless `Start` arm, `B` auto-land, `L1`/`R1`/`A` instant kill, and D-Pad trim.
  * **Webcam:** Kreo Owl Lite FHD at `/dev/video0` (ensure Chrome tabs aren't holding `/dev/video0` open).
  * **RunPod:** `~1.50 USD` remaining on Account 2 (`.env.runpod`), **0 active pods**.
  * **Google Colab Pro:** `~25.68` compute units remaining (refreshes monthly, 90-day rollover; saved for exporting `merged_awq_w4a16_v5` or real-room co-training).

---

## 3. Exact Next Steps for New Session (Phase 4B-2 — Autonomous VLA Flight)

1. **Arena & Visual Prep:** Add a lightweight magenta top marker on LiteWing, tape 2–3 colored paper pads flat on the 10 cm black-tape grid, mount Kreo Owl Lite (~`2.0–2.4 m`, ~`30°` tilt, locked manual exposure).
2. *(Optional, ~5 min Colab Pro)* Export `merged_bf16_v5` → **`merged_awq_w4a16_v5`** (`--scheme W4A16`, `~3.4 GiB`) to combine `v5`'s `--visual-aug` + `90%` `obstacle_avoid` with `7.8 Hz` / `0`-bit-flip RTX 3080 stability. *(Or start immediately with cached `merged_awq_w4a16_v4`.)*
3. **Build `deploy/litewing_bridge.py` + `tests/test_bridge.py`:**
   * 3-thread async loop: 30 Hz Kreo Owl Lite grabber + 6 Hz local `vLLM` (`--think-logit-bias 1.0`) + 30 Hz `SafetyWatchdog` + `LiteWingClient` CRTP UDP sender.
   * 8BitDo Pro 2 wireless kill-switch (`L1`/`R1`/`A`), auto-land (`B`), and VLA engage (`Start`).
   * Live Web HUD (`http://127.0.0.1:8765`) + synchronized 30 Hz CSV & MP4 flight recording.
4. **Incremental Autonomous Flight Ladder:**
   * `--dry-run` (unarmed hand-carry over taped bed arena) → `0.15 m/s` clamped 50 cm single-pad hop → `0.20–0.25 m/s` `go_to_pad` & `obstacle_avoid` → optional `deploy/record_real_demos.py` + Colab co-training if zero-shot `< 80%`.
