# Detailed Engineering Plan: Fixed-Camera Drone VLA (ROMA-Style)

This plan turns [drone_roma_style_vla_project_spec.md](../drone_roma_style_vla_project_spec.md) into a concrete implementation blueprint, incorporating all locked architectural decisions.

---

## 1. Locked Architectural Decisions

| Dimension | Decision | Rationale |
| :--- | :--- | :--- |
| **Sim Drone & Control Frame** | `bitcraze_crazyflie_2` (MuJoCo Menagerie) with **world/camera-frame velocity** `[vx, vy, vz, vyaw]` (yaw-locked option) | Eliminates heading ambiguity from a single fixed camera; maps cleanly to **LiteWing + optical flow/ToF deck** when taking off facing away from the camera. |
| **Base VLM** | `Qwen2.5-VL-3B-Instruct` | Strong spatial grounding, dynamic resolution (`336×196` = 84 visual tokens/frame; capture at `448×252` 16:9 to match Kreo Owl Lite), fits in 48 GB VRAM for 8k context SFT and runs inside the 167 ms / 6 Hz cloud budget. |
| **Action Tokenization** | **Direct 256-bin $\mu$-law** per axis (20 tokens per 5-step chunk), mapped to unused Qwen vocab IDs | Zero embedding-table resize (100% compatible with vLLM/AWQ/GPTQ), high precision near zero velocity for stable hovering, simple MVP. |
| **Tier 1 Task Suite** | Multi-task indoor suite: (1) Go-to-colored-pad & hover, (2) Simple obstacle avoidance, (3) Sequential 2-pad tasks | Exercises visual grounding, collision avoidance, and multi-turn episodic memory (key strength of ROMA's interleaved stream). |
| **Sim & Rendering** | **Standard MuJoCo** (CPU physics + GPU EGL parallel workers on RunPod) | Zero CUDA build friction (`pip install mujoco`), ~20–45 min for 5,000 RGB episodes on 1 pod, ready for Tier 2 DAgger/RL. |

---

## 2. Coordinate Frame & Flight Control Stack

```mermaid
flowchart LR
    Cam["Fixed RGB Camera (Kreo Owl Lite 16:9)\n(Capture 448x252 -> Train 336x196 @ 6 Hz)"] --> VLM["Qwen2.5-VL-3B\n(Interleaved <think> + 20 Action Tokens)"]
    VLM --> Detok["256-bin mu-law\nDetokenizer"]
    Detok --> Queue["5-Step Action Chunk\n(30 Hz Execution)"]
    Queue --> Clamp["Safety Clamp &\nWatchdog (300 ms)"]
    Clamp --> Inner["Inner-Loop PID\n(Sim: 240 Hz / Real: LiteWing FC)"]
    Inner --> Drone["Crazyflie 2 (Sim)\nLiteWing (Real)"]
```

### 2.1 Room & Camera Convention (Matched to Kreo Owl Lite)
* **Active Flight Zone (Inside Room):** `X ∈ [-1.0, 1.0] m`, `Y ∈ [-1.0, 1.0] m`, `Z ∈ [0.0, 1.6] m` (2.0 m × 2.0 m open floor area inside a larger ~4 m × 4 m simulated room with randomized walls/background furniture-like boxes to mimic a real bedroom/study).
* **Fixed Camera Specs & Pose (Kreo Owl Lite 16:9):**
  * **Optics:** 74° diagonal FOV at 16:9 → MuJoCo vertical FOV **`fovy = 40.6°`** (`fovx ≈ 66.6°`), low-distortion pinhole match.
  * **Nominal Mount:** `(0.0, -2.4, 1.5)` looking toward `(0.0, 0.0, 0.35)` (**~26°–35° downward tilt**, e.g., on a shelf or tripod ~2.4 m from center, with **cast ground shadows enabled**).
  * `+X` = **right** in the camera image
  * `+Y` = **away** from the camera (depth into the room)
  * `+Z` = **up**
* **Visual Marker:** Add a small high-contrast top canopy/marker on the simulated Crazyflie (replicated with bright tape or a lightweight cap on LiteWing in Phase 4).
* **Action Vector ($a_t$):** `[vx, vy, vz, vyaw]` in world/camera frame, clamped to:
  * $|v_x|, |v_y| \le 0.5\text{ m/s}$
  * $|v_z| \le 0.3\text{ m/s}$
  * $|v_{\text{yaw}}| \le 0.5\text{ rad/s}$ ($\approx 28.6^\circ/\text{s}$; set to `0.0` in yaw-locked mode)

### 2.2 MuJoCo Inner-Loop Controller
`mujoco_menagerie`'s `bitcraze_crazyflie_2` exposes 4 low-level actuators: `[body_thrust, x_moment, y_moment, z_moment]`.
We wrap it with a **240 Hz cascaded geometric SO(3) inner loop** (Velocity → Desired Attitude/Thrust → Body Moments) that closely mirrors the onboard firmware of Crazyflie / LiteWing + Flow deck:
* Physics timestep: `dt = 1/240 s` (`0.004167 s`, 240 Hz)
* Action execution rate: `30 Hz` (exact 8 physics substeps per action step)
* Policy / camera rate: `6 Hz` (5 action steps = 40 physics substeps = exact `6.0 Hz` per VLM call)

---

## 3. Tokenization & Interleaved Stream Format

### 3.1 Visual Resolution & Token Budget (16:9 Matched)
Qwen2.5-VL groups pixels into 28×28 patches (14×14 ViT + 2×2 merger):
* **Dataset Capture Resolution:** `448 × 252` (exact 16:9 aspect ratio matching the Kreo Owl Lite's `1920×1080` / `1280×720` feed; stored once as JPEGs so we never need to regenerate data).
* **Default Tier 1 Training Resolution:** `336 × 196` → **84 visual tokens** per frame (`12 × 7` grid, 1.71:1 ≈ 16:9) + 2 boundary tokens = **86 tokens/frame**.
  * With `fovy = 40.6°`, a ~13 cm drone stays clearly visible across the `2.0 m × 2.0 m` room zone (~16–24 px wide).
  * Per step: `86` (image) + `20` (action tokens) + `~4` (formatting) = **~110 tokens/step**.
  * **Total for 60 steps (10 s) + terse `<think>`:** **~6,800 tokens** — fits comfortably inside an **8k context window** with full episode history (even up to ~70 steps / 11.7 s).
* **Optional High-Res Mode (`448 × 252`):** `144` visual tokens/frame (`16 × 9`). If eval shows far-wall localization needs extra pixels, enable via a 1-line dataloader config flag using a **35–40 step image-only sliding window** while **retaining all prior `<think>` text spans** (so multi-pad task memory is never lost).

### 3.2 256-Bin $\mu$-Law Action Tokenization
Continuous actions are normalized to $u \in [-1, 1]$ using the hard velocity limits, then compressed with $\mu$-law ($\mu = 8.0$) before uniform quantization into 256 bins ($b \in \{0, \dots, 255\}$):

$$f(u) = \operatorname{sign}(u)\frac{\ln(1 + \mu |u|)}{\ln(1 + \mu)}, \qquad b = \operatorname{round}\!\left(\frac{f(u) + 1}{2} \cdot 255\right)$$

* **Why $\mu = 8.0$:** Guarantees `< 0.005 m/s` max reconstruction error even at full `0.5 m/s` speed while giving `~0.5 mm/s` sub-millimeter precision near `0 m/s` for smooth hovering.
* **Zero-Resize Vocab Mapping:** Instead of resizing `embed_tokens` / `lm_head`, map bins `0..255` to **256 unused/reserved token IDs** (`151665..151920`) already present in `Qwen2.5-VL-3B-Instruct`'s vocabulary. This guarantees out-of-the-box compatibility with `vLLM`, `SGLang`, `AWQ`, and `GPTQ`.

### 3.3 Interleaved Sequence & Loss Masking
Each episode is serialized as a single multi-turn sequence:

```text
[SYSTEM] You are a vision-language-action drone controller. Output 5-step velocity chunks at 6 Hz.
         Task: Fly to the red landing pad first, then fly to the blue landing pad.
[OBS t=0]  <|vision_start|>[84 image tokens]<|vision_end|>
[ACT t=0]  <think>Red pad front-left; moving left, forward.</think>
           <act>[20 action tokens]</act>
[OBS t=1]  <|vision_start|>[84 image tokens]<|vision_end|>
[ACT t=1]  <act>[20 action tokens]</act>
...
[OBS t=32] <|vision_start|>[84 image tokens]<|vision_end|>
[ACT t=32] <think>Red pad done; go blue right.</think>
           <act>[20 action tokens]</act>
...
[OBS t=65] <|vision_start|>[84 image tokens]<|vision_end|>
[ACT t=65] <think>Over blue pad; holding hover.</think>
           <act>[20 action tokens]</act><done>
```

* **Loss Masking:** Cross-entropy loss is computed **only** on `[ACT]` spans (`<think>`, `<act>...</act>`, `<done>`). System prompts and `[OBS]` image tokens are masked (`label = -100`).
* **Event-Driven, Telegraphic `<think>` (8–15 tokens max):** Emitted only on (1) step 0, (2) waypoint/sub-goal transitions, (3) mid-flight disturbance recovery, and (4) task completion. Keeping `<think>` terse prevents single-step latency spikes from breaching the **167 ms** (6 Hz) budget on cloud inference.

---

## 4. Simulation, Task Suite & Data Pipeline (Phase 1)

### 4.1 Task Families (5,000 Episodes for Tier 1)
1. **Go-to-Pad & Hover (40% — 2,000 eps):** Spawn 3–4 colored pads (red, blue, green, yellow) at randomized non-overlapping positions. Goal: fly to target pad and hover within `0.15 m` horizontally at `z ∈ [0.35, 0.65] m` for `1.0 s`.
2. **Obstacle Avoidance (35% — 1,750 eps):** Place 1–2 tall box/pillar obstacles between the drone and the target pad. Privileged expert plans a smooth collision-free 3D waypoint path (visibility-graph / potential-field detour) around the obstacle.
3. **Sequential 2-Pad (25% — 1,250 eps):** *"Fly to the {color1} pad first, then fly to the {color2} pad."* Tests episodic memory across the interleaved token stream.

### 4.2 Domain Randomization, Dynamics & Perturbations
* **Visual (Indoor Room Realism):** Randomized floor/wall albedo & procedural textures (tile, wood, carpet/noise), **cast shadows enabled**, randomized background clutter/furniture blocks outside the flight zone, indoor lighting direction/color-temp/exposure jitter, mild sensor noise/blur (matching Kreo Owl Lite indoor capture), and camera extrinsics jitter (`±10 cm` position, `±4°` orientation, `fovy = 40.6° ± 3°`).
* **Sim-to-Real Dynamics & Latency DR (for LiteWing transfer):**
  * Randomize **action execution latency** (`0–2` control steps, ~0–66 ms, plus simulated 6 Hz inference delay) so the policy learns closed-loop visual feedback instead of open-loop timing.
  * Randomize drone mass (`±10%`), inner-loop PID gains (`±15%`), and add slow gyro-like yaw drift (`±1–2°/s`) during yaw-locked episodes.
* **Perturbation Recovery (Synthetic DAgger):** In ~35% of episodes, inject 1–2 random velocity impulses (`0.25–0.45 m/s` for `0.2 s`) mid-flight so the privileged expert demonstrates smooth recovery and emits a terse `<think>Drifted left; correcting right.</think>` span.

### 4.3 Dataset Storage & RunPod Execution (`runpod-burst`)
* **Job Orchestration:** Use your [`runpod-burst`](https://github.com/bhatakti-atama/runpod-burst) CLI (`runpod-burst.toml` + `queues/*.json`) for all RunPod data generation, SFT, and closed-loop eval bursts—giving automatic `rsync` code sync, `uv sync` bootstrap, `MUJOCO_GL=egl` env injection, detached execution, verified artifact pull-back, and the dual cost-safety net (local terminate / fail-to-stop + pod `EXIT` trap). Always verify with `--dry-run` first.
* **Storage on RunPod Network Volume** (attached via `network_volume_id` in `runpod-burst.toml`, e.g., 50 GB at `/workspace/`):
  * `/workspace/hf_cache/`: Persistent Hugging Face model & tokenizer cache (`HF_HOME`).
  * `/workspace/data/v1/episodes.parquet`: Episode metadata (task type, instruction, success flag, step count, seed).
  * `/workspace/data/v1/shards/shard_000.tar` (WebDataset format): Each episode stored as `ep_XXXXX.json` (actions, `<think>` texts, states, timestamps) + `ep_XXXXX_tYYY.jpg` (`448×252` JPEGs saved with `quality=92, subsampling=0` / 4:4:4 chroma so small colored drone markers and pads stay razor-sharp while decoding ~5× faster than PNG).
* **Size estimate:** 5,000 eps × ~80 frames × ~13–16 KB JPEG ≈ **5–6.5 GB** total (fast to stream, easy to back up to Hugging Face Hub).

---

## 5. Training & Evaluation Pipeline (Phases 2 & 3)

### 5.1 SFT Configuration (`Qwen2.5-VL-3B-Instruct`)
* **Precision & Memory:** `bf16`, FlashAttention-2, gradient checkpointing, frozen ViT vision encoder.
* **Trainable Parameters:**
  * LoRA (`r=32, alpha=64, dropout=0.05`) on all LLM linear projections (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
  * Trainable `embed_tokens` + `lm_head` (via `modules_to_save` or LoRA + gradient hook on action token rows) so the 256 action tokens adapt rapidly.
* **Validation Gate (Mandatory Before Full Run):**
  1. **Tokenizer round-trip test:** Verify max reconstruction error < `0.005 m/s` across all 4 axes.
  2. **10-episode overfit test:** Train on 10 episodes for ~200 steps; verify loss drops `< 0.1` and open-loop action MSE is near zero.
* **Full Tier 1 Run:** 5,000 episodes (~30M–35M tokens), 2 epochs, cosine LR (`2e-4` LoRA, `5e-5` embeddings), effective batch size 8–16 episodes.
  * **Hardware & Orchestration:** 1× RunPod **L40S (48 GB)** (or RTX 4090/5090) launched via `runpod-burst run --queue queues/phase2_sft.json` (chains `overfit_10ep` → `train_sft` → `export_merge` → `eval_closed_loop` with `.done` resume markers and `$PREV_ARTIFACT` handoff, pulling eval metrics + rollout MP4s back locally and auto-terminating).
  * **Est. time & cost:** ~10–15 hrs on L40S ≈ **\$12 – \$18** (leaving plenty of room in the \$30–\$55 Tier 1 budget for DAgger + evals).

### 5.2 Closed-Loop MuJoCo Eval & Round-1 DAgger
* **Eval Suite:** 90 held-out randomized episodes (30 per task family) using KV-cached autoregressive streaming.
* **Metrics:**
  * Task success rate (overall & per family)
  * Collision / out-of-bounds rate
  * Perturbation recovery rate
  * Inference latency (p50 / p95 ms per 6 Hz step)
* **Synthetic DAgger (1 Round):** Roll out the SFT checkpoint in MuJoCo, record failure/near-miss trajectories relabeled with the privileged expert's corrective actions, add 1,000–1,500 episodes, and fine-tune for 1 epoch.

---

## 6. Phase 4: LiteWing Hardware & Safety Node

* **Hardware Setup:** LiteWing ESP32 drone + **optical flow & ToF height-hold module** (for velocity-mode flight), launched facing away from your **Kreo Owl Lite** webcam (mounted ~2.4 m from room center, `1280×720` @ 30 FPS via a background latest-frame thread, locked manual exposure via `v4l2-ctl`, resized to `336×196` at 6 Hz).
* **Safety Watchdog (`hardware/watchdog.py`):**
  * Standalone deterministic Python process between VLM client and LiteWing CRTP link.
  * Drops `NaN`/`Inf`/malformed packets; enforces hard velocity clamps; auto-hovers after **300 ms** packet timeout; controlled auto-land after **2.0 s**; instant keyboard/gamepad **kill switch**.
* **Sim-to-Real Bridge:** Collect 50–150 real-world fixed-camera teleop episodes in your room and run a short (~30 min) LoRA adaptation before tethered closed-loop flights.

---

## 7. Key Risks & Built-In Mitigations

| Risk | Why It Happens | Built-In Mitigation |
| :--- | :--- | :--- |
| **Monocular depth ambiguity** | Single RGB view conflates height (`+Z`) with depth (`+Y`). | Elevated 26°–35° camera tilt + **cast ground shadows** + textured floor. |
| **Small drone pixel footprint** | A 13 cm quadrotor shrinks quickly at the far wall of a large room. | `2.0 m × 2.0 m` flight zone + Kreo Owl Lite `40.6°` `fovy` + `448×252` capture / `336×196` training + high-contrast top marker + visual frame inspection in Phase 1 before data gen. |
| **Sliding-window amnesia** | Dropping old frames in high-res (`448×252`) mode could erase Pad-1 completion memory. | Full-episode 8k context at `336×196` (~6.8k tokens for 60 steps); if `448×252` sliding window is used, drop only old **images** while keeping all `<think>` text spans. |
| **Latency spikes on `<think>`** | Long reasoning spans + 20 action tokens + 50 ms RTT can exceed 167 ms. | Cap `<think>` to **8–15 telegraphic tokens** and fire only on state transitions/recoveries. |
| **Sim-to-real & covariate shift** | Real LiteWing + room has latency, indoor clutter, exposure/blur, battery sag, yaw drift; pure SFT drifts in closed loop. | Bake room-clutter/lighting/blur + latency/mass/PID/yaw-drift DR + mid-flight impulses into Phase 1, and treat **Round-1 closed-loop DAgger (Phase 3)** as mandatory. |

---

## 8. Proposed Repository Layout

```text
drone_roma/
├── drone_roma_style_vla_project_spec.md
├── docs/
│   ├── README.md                # Docs index
│   ├── implementation_plan.md   # Master engineering plan (this file)
│   └── phases/                  # Detailed phase-wise execution plans
├── pyproject.toml
├── runpod-burst.toml            # RunPod pod, Network Volume, rsync, and EGL/HF env config
├── queues/
│   ├── phase1_datagen.json      # Generate 5k episodes + lint/stats + sample videos
│   ├── phase2_sft.json          # 10-ep overfit gate -> full SFT -> LoRA merge -> eval
│   └── phase3_dagger.json       # Closed-loop DAgger rollout -> fine-tune -> re-eval
├── configs/
│   ├── sim_default.yaml         # Room, camera, DR, PID gains, task weights
│   ├── tokenizer.yaml           # mu-law params, velocity bounds, vocab mapping
│   └── train_qwen25vl_3b.yaml   # LoRA, LR, context length, RunPod paths
├── sim/
│   ├── assets/                  # MuJoCo XML scene + bitcraze_crazyflie_2
│   ├── controller.py            # 240 Hz cascaded geometric SO(3) velocity controller
│   ├── env.py                   # Gymnasium-style MuJoCo env (EGL headless)
│   ├── tasks.py                 # 3 task generators + success/collision checks
│   └── expert.py                # Privileged planner + synthetic <think> generator
├── data/
│   ├── tokenizer.py             # 256-bin mu-law <-> Qwen vocab IDs + round-trip tests
│   ├── generate_dataset.py      # Multiprocessing EGL generator -> WebDataset shards
│   └── dataset.py               # PyTorch Dataset + collator + loss masking
├── train/
│   ├── train_sft.py             # Qwen2.5-VL-3B LoRA SFT + 10-ep overfit mode
│   └── export_merge.py          # Merge LoRA & export FP16/AWQ for vLLM
├── eval/
│   ├── eval_closed_loop.py      # Closed-loop MuJoCo benchmark + video/metric logger
│   └── collect_dagger.py        # Policy rollout + privileged expert relabeling
└── hardware/
    ├── watchdog.py              # Mandatory deterministic safety & failsafe layer
    └── litewing_bridge.py       # CRTP/Wi-Fi velocity commander + webcam loop
```

---

## 9. Phase-Start Gates (Skills & RunPod Budget)

> [!TIP]
> **Skill Gate Rule:** At the start of every phase (`Phase 1` → `Phase 4`), run a quick 1-minute check against the reference skill repositories below and install **only** skills that fill a genuine gap for that phase. Avoid installing overlapping skills to keep context lean.

> [!IMPORTANT]
> **RunPod Balance & Budget Gate (Mandatory Before Every Burst):** Before provisioning any RunPod pod (Phase 2 SFT, Phase 3 eval/DAgger, etc.), query the live RunPod account balance and compare it against `estimated_run_cost × 1.5` (safety margin). If the balance is insufficient, **stop immediately and inform the user** before creating any pod.

> [!IMPORTANT]
> **Branch, Pre-Commit & Merge Gates (Mandatory):**
> 1. **Phase Branching:** Every new phase (`Phase 2` → `Phase 4`) starts on a dedicated branch off `main` (never commit new phase work directly to `main`).
> 2. **Pre-Commit Gates:** Before every commit, pass (a) **Docs Consistency Gate** (all docs, configs, and queues consistent; zero `.env*` secrets staged) and (b) **Fresh-Agent Review Gate** (independent read-only `research` subagent review on `git status` and `git diff --cached`).
> 3. **Squash Merge to `main`:** Only squash-merge (`git merge --squash`) a phase branch into `main` after **explicit user approval**.

### Currently Active Stack
* **Marketplace Plugins:** `Robotics Simulation (MuJoCo)`, `Context7`
* **Workspace Skills (`.agents/skills/`):** `imitation-learning`, `robot-data-quality`, `robotics-software-principles`
* **RunPod Orchestration:** [`runpod-burst`](https://github.com/bhatakti-atama/runpod-burst)

### Reference Skill Repositories (Check at Each Phase Gate)
| Source | When to Pull From It |
| :--- | :--- |
| [arpitg1304/robotics-agent-skills](https://github.com/arpitg1304/robotics-agent-skills) | Phase 3 (`trial-evaluation`), Phase 4 (`physical-safety-protocol`, `robot-bringup`), or Tier 2 (`robot-reinforcement-learning`). |
| [rmyndharis/antigravity-skills](https://github.com/rmyndharis/antigravity-skills) | Phase 2 if extra PyTorch/packaging discipline is wanted (`ml-engineer`, `python-pro`). |
| [RunPod Agent Skills](https://docs.runpod.io/get-started/agent-skills) | Phase 2/4 only if debugging complex RunPod pod/endpoint issues beyond `runpod-burst` (`runpod-pod-doctor`). |
| Antigravity Marketplace (`Robotics Planning & Control`) | Phase 4 for real-world camera calibration and physical safety bring-up. |

---

## 10. Recommended Starting Sequence (Phase 1 First)

1. **Scaffold project & verify MuJoCo + Crazyflie locally** (CPU rendering works locally for debugging even without a working GPU!).
2. **Build & unit-test `sim/controller.py` + `sim/env.py`:** Verify the Crazyflie hovers stably, tracks `[vx, vy, vz, vyaw]` step commands cleanly, and inspect sample `448×252` / `336×196` rendered frames for visual clarity and shadow cues.
3. **Build `sim/tasks.py` + `sim/expert.py`:** Verify the privileged expert achieves >95% success across all 3 task families and generates clean telegraphic `<think>` annotations + sample rollout MP4 videos for visual inspection.
4. **Build `data/tokenizer.py`:** Verify unused Qwen2.5-VL token IDs and `< 0.005 m/s` round-trip accuracy.
5. **Run `data/generate_dataset.py` on RunPod** (5,000 episodes) and move to Phase 2 SFT.
