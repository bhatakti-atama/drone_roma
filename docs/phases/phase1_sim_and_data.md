# Phase 1 Execution Plan: Simulation & Data Pipeline

**Master Plan:** [implementation_plan.md](../implementation_plan.md)  
**Target:** Build and verify the MuJoCo `bitcraze_crazyflie_2` environment, 240 Hz inner-loop controller, 3-family task suite + privileged expert, 256-bin $\mu$-law tokenizer, and generate a linted **5,000-episode** WebDataset on RunPod via `runpod-burst` (pushed to `hf://datasets/bhataktiAtama/drone-roma-v1`).

---

## 1. Phase-Start Skill & Tooling Gate

| Check | Status |
| :--- | :--- |
| **MuJoCo authoring, stepping & EGL rendering** | Covered by official `Robotics Simulation (MuJoCo)` (`mujoco-python`, `mujoco-spec-editing`, `mujoco-rendering`) |
| **Dataset linting & quality auditing** | Covered by `.agents/skills/robot-data-quality` |
| **Modular sim/hardware architecture** | Covered by `.agents/skills/robotics-software-principles` |
| **Library API docs (`mujoco`, `transformers`)** | Covered by `Context7` |
| **RunPod job orchestration** | Covered by `runpod-burst` (`runpod-burst.toml` + `queues/phase1_datagen.json`) |
| **New skills needed for Phase 1?** | **None.** Proceeding with current lean stack. |

---

## 2. Workstreams & Technical Specifications

### Workstream 1A: Repo Scaffold & Configs
Create the core project layout and `uv`-managed environment:
* `pyproject.toml`: Python 3.11+, core deps (`mujoco`, `numpy`, `pillow`, `pyyaml`, `pyarrow`, `imageio[ffmpeg]`, `pytest`) + optional `[train]` group (`torch`, `transformers`, `peft`, `accelerate`, `qwen-vl-utils`, `webdataset`).
* `configs/sim_default.yaml`: Room dimensions (`2.0 × 2.0 × 1.6 m` active zone inside `4 × 4 × 2.4 m` room), Kreo Owl Lite camera (`fovy=40.6°`, pos `(0.0, -2.4, 1.5)`, target `(0.0, 0.0, 0.35)`), capture resolution `448 × 252`, JPEG `quality=92, subsampling=0`, physics `dt=1/240 s` (240 Hz), PID gains, DR ranges, and task weights (`40% / 35% / 25%`).
* `configs/tokenizer.yaml`: Velocity clamps (`vx, vy: ±0.5 m/s`, `vz: ±0.3 m/s`, `vyaw: ±0.5 rad/s`), $\mu = 8.0$, 256 bins, chunk length `5`, and Qwen2.5-VL unused token ID range (`151665..151920`).
* `runpod-burst.toml` & `queues/phase1_datagen.json` / `queues/phase1_validate_push.json`: Configured with `MUJOCO_GL=egl`, `HF_HOME=/workspace/hf_cache`, and 2-stage queues (`generate_5k` → `validate_and_samples`, plus `validate_and_samples` → `push_hf`).

### Workstream 1B: MuJoCo Scene (`MjSpec`) & Crazyflie Asset
* Vendor or fetch official `bitcraze_crazyflie_2` MJCF + meshes from `mujoco_menagerie` into `sim/assets/bitcraze_crazyflie_2/`.
* Build the room procedurally via **`mujoco.MjSpec`** (`sim/scene_builder.py`):
  * Attach `bitcraze_crazyflie_2` and add a **high-contrast top canopy marker** (bright orange/magenta disc/box, mass-neutral) for crisp fixed-camera visibility.
  * Configure `<visual><global offwidth="448" offheight="252"/>` and **enabled cast shadows** on the overhead directional/spot lights.
  * Add 4×4 m floor/walls with per-episode procedural textures (tile, wood, checker, noise), randomized background furniture/clutter blocks outside the `2.0 × 2.0 m` flight zone, 3–4 colored landing pads (red, blue, green, yellow; `0.28 m` diameter, `0.01 m` height), and 0–2 tall box/pillar obstacles.
  * Add fixed camera `room_cam` matching Kreo Owl Lite (`fovy = 40.6° ± 3°` DR, pose jitter `±10 cm` / `±4°`).
* **MuJoCo 3.x Hygiene:** Use strictly **named access** (`data.body('cf2').xpos`, `data.actuator('body_thrust').ctrl`) — never raw integer indexing or `mj_name2id`.

### Workstream 1C: 240 Hz Cascaded Inner-Loop Controller & Env (`sim/controller.py`, `sim/env.py`)
* **Cascaded Velocity → Attitude → Moment/Thrust Controller (`sim/controller.py`):**
  * Input: world/camera-frame velocity setpoint `[vx, vy, vz, vyaw]`.
  * Outer loop (240 Hz): velocity error → desired world acceleration → desired roll/pitch angles (rotated by current drone yaw) + gravity-compensated `body_thrust`.
  * Inner loop (240 Hz): SO(3) geometric attitude & angular-rate PD → `[x_moment, y_moment, z_moment]`.
  * Yaw-locked mode (default): holds initial yaw (`0 rad`, facing `+Y` away from camera) with optional slow gyro-drift perturbation (`±1–2°/s`) for LiteWing sim-to-real realism.
* **Environment Wrapper (`sim/env.py`):**
  * Supports `step_chunk(chunk_5x4)`: executes 5 actions at 30 Hz (8 physics substeps each = 40 substeps = `0.16 s` ≈ 6.25 Hz, or exact 6 Hz with `dt=0.004`, 42 substeps / 30 Hz interpolation — we'll lock exact `dt=1/240 s` so `240 / 30 = 8` substeps per 30 Hz action and `8 × 5 = 40` substeps = **exact 6.0 Hz**!).
  * **Sim-to-Real Dynamics DR:** Per-episode randomization of drone mass (`±10%`), PID gains (`±15%`), and **0–2 step action latency** (`0–66 ms` ring buffer).
  * **Headless Rendering:** Respect `MUJOCO_GL` (`osmesa` for local CPU dev, `egl` for RunPod GPU) **before** importing `mujoco`. Create a single `mujoco.Renderer(model, height=252, width=448)` context per worker and `.copy()` every rendered frame.
  * Optional post-render indoor camera augmentation (mild brightness/exposure jitter + slight Gaussian/motion blur matching Kreo Owl Lite).

### Workstream 1D: Task Suite, Privileged Expert & Telegraphic `<think>` (`sim/tasks.py`, `sim/expert.py`)
* **3 Task Families (5,000 episodes total):**
  1. `go_to_pad` (**40% / 2,000 eps**): Fly to specified colored pad and hover within `0.15 m` XY, `z ∈ [0.35, 0.65] m`, speed `< 0.12 m/s` for `1.0 s` (6 consecutive policy steps).
  2. `obstacle_avoid` (**35% / 1,750 eps**): 1–2 tall box/pillar obstacles placed between start and target pad. Collision with any obstacle or leaving the active flight zone fails the episode.
  3. `sequential_2pad` (**25% / 1,250 eps**): Reach `{color1}` pad (dwell `0.5 s`), then fly to `{color2}` pad and hover `1.0 s`.
* **Privileged Expert (`sim/expert.py`):**
  * Smooth PD + velocity-clamped waypoint tracker computing a 5-step lookahead chunk `[5, 4]` at 30 Hz.
  * **Anti-Mode-Averaging Rule (from `robot-data-quality`):** For obstacle detours, always choose the detour side **deterministically** (larger clearance margin; exact ties break right) and emit `<think>Box ahead; detouring right.</think>` *before* initiating the turn so the policy never averages left/right modes into the obstacle.
  * **Mid-Flight Perturbations (~35% of episodes):** Inject 1–2 velocity impulses (`0.25–0.45 m/s` for `0.2 s`) mid-flight; expert immediately recovers and emits `<think>Drifted {dir}; correcting {opp}.</think>`.
  * **Telegraphic `<think>` Budget:** Strictly **8–15 tokens max**, triggered only on step 0, obstacle detour, sub-goal switch, drift recovery, and arrival/completion.

### Workstream 1E: 256-Bin $\mu$-Law Tokenizer & Sequence Formatter (`data/tokenizer.py`)
* Implement `MuLawActionTokenizer`:
  * Normalize `a_t = [vx, vy, vz, vyaw]` by `[0.5, 0.5, 0.3, 0.5]` → clip `[-1, 1]` → $\mu$-law ($\mu=8.0$) → bins `0..255`.
  * Programmatically inspect `Qwen/Qwen2.5-VL-3B-Instruct`'s tokenizer (or offline vocab config) to lock **256 unused/reserved token IDs** without resizing `embed_tokens` / `lm_head`.
  * Provide `encode_chunk(5×4) -> list[int]` (20 IDs) and `decode_chunk(list[int]) -> np.ndarray(5, 4)`.
* Implement `EpisodeFormatter`:
  * Serializes an episode's frames, instruction, `<think>`, `<act>...</act>`, and `<done>` into the exact interleaved token sequence and `-100` loss mask.

### Workstream 1F: Parallel Generator & Quality Linter (`data/generate_dataset.py`, `data/validate_dataset.py`)
* **Generator (`data/generate_dataset.py`):**
  * Multiprocessing pool (`--workers 8..16`), deterministic per-episode seeds, writes WebDataset shards (`100` episodes/shard → 50 shards in `/workspace/data/v1/shards/`) + `episodes.parquet` with **episode-level 95/5 train/val split** (`4,750 train / 250 val`).
  * Skips and logs failed expert episodes; raises an alarm if expert failure rate exceeds **5%** (fix the expert rather than silently filtering!).
* **Quality Linter (`data/validate_dataset.py`, informed by `robot-data-quality`):**
  * Checks every shard for: NaN/Inf in actions or states, monotonic timestamps, JPEG decode integrity, idle head frames (flag if >1 s idle at start), action jerk/saturation spikes, task balance (`40/35/25`), workspace XY/Z coverage histograms, and zero train/val seed overlap.
  * Exports a JSON report + 6 sample annotated rollout MP4 videos (2 per task family) pulled locally by `runpod-burst` for visual sign-off.

---

## 3. Build Order & Verification Gates (Exit Criteria)

We execute Phase 1 in 5 incremental checkpoints — **no RunPod GPU spend until Checkpoints 1–4 pass locally**:

| Checkpoint | Verification Test | Pass Criterion |
| :--- | :--- | :--- |
| **1. Physics & PID** | `pytest tests/test_controller.py` | Crazyflie hovers within `< 2 cm` drift for 5 s and tracks step velocities `[vx, vy, vz]` within `< 0.05 m/s` steady-state error. |
| **2. Visual Optics** | Render sample `448×252` & `336×196` frames (center + far wall) | Human visual check: drone + top marker + ground shadow + pads + obstacles clearly visible at both center and far corner. |
| **3. Expert & Tasks** | Local 30-episode rollout (10 per family) + MP4 export | Expert success rate **≥ 95%**, zero obstacle collisions, telegraphic `<think>` ≤ 15 tokens, smooth perturbation recovery visible in MP4s. |
| **4. Tokenizer & Mask** | `pytest tests/test_tokenizer.py` | Max round-trip reconstruction error `< 0.005 m/s` across all 4 axes; 256 verified unused Qwen2.5-VL IDs; loss mask covers only `[ACT]` spans. |
| **5. RunPod 5k Burst** | `runpod-burst run --queue queues/phase1_datagen.json --dry-run` then live | 5,000 valid episodes in `/workspace/data/v1/`, `< 5%` drop rate, `validate_dataset.py` passes all integrity/coverage checks, sample MP4s pulled locally, pod auto-terminated. |

---

> **Ready to execute:** Once you approve Phase 1, we'll start with **Workstreams 1A–1C** (repo scaffold, `bitcraze_crazyflie_2` asset, `MjSpec` room builder, and 240 Hz inner-loop controller) and run Checkpoints 1 & 2 locally.
