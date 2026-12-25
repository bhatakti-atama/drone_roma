# Project Progress & Session Handoff — Drone ROMA

**Last Updated:** 2026-12-25  
**Git Branch:** `main` (clean after Phase 4 Part A squash-merge `59272e2`)  
**Next Milestone:** **Phase 4 Part B — Physical LiteWing Flight Bring-Up** (LiteWing arriving today; start on new branch `phase4b-litewing-flight`).

---

## 1. Completed Phases Summary

| Phase | Status | Key Deliverables & Verified Numbers |
| :--- | :---: | :--- |
| **Phase 1: Sim & 5k Dataset** | DONE (`f4427c1`) | MuJoCo `bitcraze_crazyflie_2` room matched to Kreo Owl Lite (`40.6°` `fovy`, `448×252` capture → `336×196` train, `240 Hz` SO(3) controller, `30 Hz` chunks, `6.0 Hz` policy). Generated & validated **5,000 episodes (`148,704` frames, `0%` drops)** → `hf://datasets/bhataktiAtama/drone-roma-v1`. |
| **Phase 2: LoRA SFT** | DONE (`496e5fa`) | `Qwen2.5-VL-3B-Instruct` LoRA (`r=32, α=64`, frozen vision, tied `embed_tokens`/`lm_head`, 256-bin $\mu$-law vocab `151665..151920`), zero-unpack byte-offset tar loader, RunPod Gate 0 budget checker (`scripts/check_runpod_balance.py`). Open-loop: `87.92%` exact token acc, `0.0025 m/s` XYZ MAE. |
| **Phase 3: Closed-Loop Eval & DAgger** | DONE (`2bde322`) | Fixed copycat shortcut via action-free 2-frame window + non-directional milestone `Memory:`, fixed Z-PID (`ki_vel_z=14.0, kp_vel_z=8.0`), ran 2 rounds of on-policy synthetic DAgger + `5×` milestone upsampling. Closed-loop `merged_bf16_v4` (`60` unseen seeds `seed_base=900000`): **`73.3%` overall** (`go_to_pad 20/20 = 100%`, `obstacle_avoid 17/20 = 85%`, `sequential_2pad 7/20 = 35%`, `perturbation_recovery 9/12 = 75%`, `0` collisions, `0` malformed). |
| **Phase 4A: Quantization, vLLM & Real-Room Check** | DONE (`59272e2`) | Added pair-consistent real-webcam visual augmentations (`--visual-aug`), trained `merged_bf16_v5` on Colab Pro A100 (`loss 0.5317`, `vel_mae 0.00368 m/s`), exported `W4A16` & `W8A16` checkpoints, diagnosed & fixed `vLLM` `<think>` `-0.88` logit shift (`--think-logit-bias 1.0` → `merged_w8a16_v5`: **`100%` `go_to_pad`**, **`90%` `obstacle_avoid`**, `0` out-of-bounds, `0` collisions). Verified RTX 3080 local serving (`128 ms` / `7.8 Hz` on 4-bit AWQ) and live Kreo Owl Lite real-room arrow HUD (`http://127.0.0.1:8765`). |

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
  * `.venv/` — lightweight MuJoCo + pytest (`13/13` passing via `.venv/bin/pytest -v`)
  * `.venv-vllm/` — `vllm 0.35.0`, `torch 2.14.0`, `transformers 5.25.1`, `compressed-tensors 0.20.1`, `opencv-python`, `fastapi`, `uvicorn`, `pyarrow`
* **Hardware & Cloud Accounts:**
  * **Local GPU:** `NVIDIA GeForce RTX 3080 10 GB` — keep vLLM `--gpu-memory-utilization <= 0.68` (`<= 6.5 GiB`) to avoid upper VRAM faults; prefer **4-bit `W4A16`** (`~3.4 GiB`, `128 ms`, `0` bit-flips) + `--think-logit-bias 1.0` for live physical flight!
  * **Webcam:** Kreo Owl Lite FHD at `/dev/video0` (ensure Chrome tabs aren't holding `/dev/video0` open).
  * **RunPod:** `~1.50 USD` remaining on Account 2 (`.env.runpod`), **0 active pods**.
  * **Google Colab Pro:** `~25.68` compute units remaining (refreshes monthly, 90-day rollover; saved for real-room co-training or exporting `merged_awq_w4a16_v5`).

---

## 3. Exact Next Steps for New Session (Phase 4 Part B — LiteWing Flight)

1. **Phase-Start Gates (`AGENTS.md`):**
   * **Branch Gate:** `git checkout -b phase4b-litewing-flight` off `main`.
   * **Skill Gate:** Check `physical-safety-protocol` / `robot-bringup` from `arpitg1304/robotics-agent-skills` and review `physical_robot_safety.md`.
2. **Optional 5-Min Colab Export:** Quantize `merged_bf16_v5` → **`merged_awq_w4a16_v5`** (`--scheme W4A16`, `~3.4 GiB`) so physical flight gets BOTH `v5`'s `--visual-aug` + `90%` `obstacle_avoid` AND `7.8 Hz` / `0`-bit-flip RTX 3080 stability!
3. **Build Phase 4 Part B Modules (`deploy/`):**
   * `deploy/safety.py` — Hard software velocity clamp (`0.25 m/s` initial), Spacebar/`Ctrl+C` instant kill-switch, inference timeout watchdog (`> 250 ms` → zero-velocity hover; `3` misses → auto-land), altitude geofence.
   * `deploy/litewing_bridge.py` — 3-thread async loop: 30 Hz Kreo Owl Lite grabber + 6 Hz local `vLLM` inference (`--think-logit-bias 1.0`) + 30 Hz Crazyflie/ESP-Drone CRTP UDP velocity streamer to LiteWing.
   * `deploy/record_real_demos.py` — Optional real-room teleop WebDataset recorder (50–150 clips) for sim+real co-training if zero-shot real flight is `< 80%`.
4. **Incremental Flight Ladder:**
   * Tethered/unarmed CRTP telemetry & kill-switch verification → optical-flow + ToF hover check at `0.5 m` → 50 cm single-pad hop (`0.25 m/s` clamp) → full room `go_to_pad` & `obstacle_avoid`.
