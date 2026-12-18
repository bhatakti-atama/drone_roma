# Project Specification: Fixed-Camera Drone VLA (ROMA-Style)

## 1. Project Overview
**Goal:** Build a real-time Vision-Language-Action (VLA) policy for a small indoor quadrotor using a **single fixed exocentric camera** and natural-language task instructions.

Inspired by the **ROMA / Ora** architecture, the system uses a single autoregressive token stream that interleaves visual observations, natural-language reasoning (`<think>`), and native discrete action tokens—eliminating separate code-generation, tool-calling, or diffusion action-expert modules.

**Key Constraints & Design Choices:**
* **Base Model:** 2B–4B parameter VLM (e.g., Qwen-VL 3B class) rather than 9B, enabling fast, low-cost training and viable real-time inference.
* **Control Rate:** **6 Hz outer loop** (167 ms budget per step), outputting 5-step action chunks executed at **30 Hz**. Low-level attitude and motor stabilization remain on the drone's onboard flight controller (250–1000 Hz).
* **Compute:** 100% of simulation data generation and model training will run on **RunPod** (avoiding the faulty local RTX 3080 VRAM).

---

## 2. System Architecture

```text
[Fixed Camera (RGB)] ──► [Frame Capture & Resize]
                                │
                                ▼
                     [2B–4B VLM Policy (6 Hz)]
                     (Interleaved <think> + Action Tokens)
                                │
                                ▼ (5-step chunk @ 30 Hz)
                     [Action Detokenizer]
                     (vx, vy, vz, vyaw)
                                │
                                ▼
                     [Safety Watchdog & Clamp]
                     (NaN check, velocity limits, 300ms timeout)
                                │
                                ▼
                     [Onboard Flight Controller]
                     (Inner-loop stabilization @ 250–1000 Hz)
```

---

## 3. Model & Action Space Design

### 3.1 Action Representation
Instead of Ora's 20-DoF bimanual arm space (100 values per chunk), the drone uses a compact **4-DoF outer-loop velocity space**:
* **Action vector per step:** $a_t = [v_x, v_y, v_z, v_{\text{yaw}}]$
* **Chunk size:** 5 steps at 30 Hz (20 continuous values per 6 Hz inference call).
* **Tokenization:** Quantize each continuous value into discrete action tokens (either uniform/mu-law binning per axis or a lightweight Finite Scalar Quantization (FSQ) autoencoder trained on expert trajectories).

### 3.2 Interleaved Token Stream
Each episode is formatted as a single autoregressive sequence (capped at **4k–8k tokens** for 10–30 second indoor tasks):
1. **System / Task Prompt:** Natural-language goal (e.g., *"Fly to the red landing pad and hover above it."*).
2. **Observation Tokens:** Downsampled RGB frame from the fixed camera at 6 Hz.
3. **Reasoning Tokens (Periodic):** Short `<think> ... </think>` spans emitted when starting a task, changing direction, or recovering from drift.
4. **Action Tokens:** 5-step chunk of native discrete action tokens.

---

## 4. Data Generation & Simulation Pipeline

### 4.1 Simulator Setup
* **Engine:** MuJoCo / MJX (fast, headless GPU-accelerated physics and rendering on RunPod).
* **Scene:** Indoor room with a single fixed camera, a small quadrotor model, randomized target objects/pads, and simple obstacles.
* **Domain Randomization:** Randomize lighting, floor/wall textures, camera jitter (small extrinsics perturbation), and target colors/positions to prepare for sim-to-real transfer.

### 4.2 Automated Expert Trajectories
* **Privileged Controller:** Use a PID or MPC controller with access to ground-truth drone/target poses to fly **5,000–20,000** randomized episodes.
* **Synthetic Reasoning:** Programmatically generate `<think>` annotations from simulator state (e.g., *"Drone is left of the blue pad; moving right and descending."*).
* **DAgger / Recovery Data:** Inject random velocity disturbances mid-flight so the expert records recovery maneuvers.

---

## 5. Training Strategy & RunPod Budget

### 5.1 Compute & Storage Workflow
* **Storage:** Store datasets, Hugging Face caches, and checkpoints on a **RunPod Network Volume** (or sync directly to S3 / Hugging Face Hub) to avoid cold-start re-downloads.
* **Auto-Termination:** Script all training pods to push final checkpoints and self-terminate immediately upon completion to avoid idle-disk charges.
* **Parameter Efficiency:** Freeze the vision encoder and train **LoRA adapters + new action token embeddings** first.

### 5.2 Estimated Budget

| Phase / Tier | Scope | Target RunPod GPUs | Est. Hours | Est. Cost |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1: Lean MVP** | 2B–4B VLM, SFT + synthetic DAgger, 4k–8k context, sim data gen | RTX 4090 / L40S (48 GB) | 35–60 hrs | **$30 – $55** |
| **Tier 2: RL / Recovery** | Add on-policy RL (GRPO) or automated Agentic DAgger in sim | L40S / H100 PCIe (80 GB) | 60–110 hrs | **$150 – $300** |

---

## 6. Inference & Deployment Options
Because the local RTX 3080 has hardware-level VRAM faults, do **not** use it for live flight. Choose one of two paths:

1. **Low-Latency Cloud Inference (Recommended for initial flight tests):**
   * Host the 4-bit quantized 2B–4B VLM on a nearby cloud GPU endpoint.
   * **Latency budget:** <40–50 ms network RTT + ~40–60 ms generation = ~90–110 ms total (fits inside the 167 ms / 6 Hz budget for slow, deliberate indoor flight).
2. **Local Secondary Machine Fallback:**
   * Run a heavily quantized 1B–2B VLM on a separate healthy machine/GPU at 2–3 Hz for slow waypoint/velocity control.

---

## 7. Safety & Failsafe Layer (Mandatory)
Treat the VLA as an untrusted outer-loop controller. Implement a lightweight, deterministic safety node between the model and the flight controller:
* **Packet Validation:** Immediately drop any command containing `NaN`, `Inf`, or malformed tokens.
* **Hard Velocity Clamping:** Clamp indoor speeds strictly (e.g., $|v_x|, |v_y| \le 0.5\text{ m/s}$, $|v_z| \le 0.3\text{ m/s}$, $|v_{\text{yaw}}| \le 30^\circ/\text{s}$).
* **Geofence:** Enforce a software bounding box (or optical/UWB boundary) if position telemetry is available.
* **Watchdog Timeout:** If no valid command arrives within **300 ms**, automatically command **zero velocity (hover)**, followed by **controlled auto-land** after 2 seconds.
* **Manual Override:** Maintain a hardware RC kill-switch / manual takeover at all times.

---

## 8. Phased Roadmap

### Phase 1: Simulation & Data Pipeline (Week 1)
- [ ] Set up headless MuJoCo drone environment with fixed RGB camera.
- [ ] Implement privileged PID/MPC expert and synthetic `<think>` generator.
- [ ] Generate 5,000 randomized episodes and validate action tokenization reconstruction error.

### Phase 2: SFT Training on RunPod (Week 2)
- [ ] Run a 10-episode overfit test to verify dataloader and loss masking.
- [ ] Train LoRA + action embeddings on the full dataset (L40S / RTX 4090).
- [ ] Export quantized checkpoint (AWQ/GPTQ or FP16) for fast serving.

### Phase 3: Closed-Loop Simulation Eval (Week 3)
- [ ] Benchmark closed-loop success rate, inference latency, and recovery from perturbations in MuJoCo.
- [ ] Collect failure cases and run one round of synthetic DAgger fine-tuning.

### Phase 4: Sim-to-Real & Hardware Integration (Week 4+)
- [ ] Implement and bench-test the safety watchdog node (without propellers).
- [ ] Collect 50–200 real-world fixed-camera teleop trajectories for light real-world fine-tuning.
- [ ] Conduct tethered / low-altitude closed-loop flight tests.