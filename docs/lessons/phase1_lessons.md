# Phase 1 Lessons Learned: Simulation & Data Pipeline

**Outcome:** Generated and validated **5,000 episodes (148,704 frames)** with `0.00%` expert drop rate and `0` integrity issues, uploaded to `hf://datasets/bhataktiAtama/drone-roma-v1` for **~\$0.11** total RunPod spend.

---

## 1. Match Real Webcam Optics Early (`fovy` vs. Diagonal FOV)
* **What happened:** Initial plan assumed a generic `55°–60°` vertical FOV and `224×224` square frames. Checking the actual **Kreo Owl Lite** webcam revealed **74° diagonal FOV at 16:9**, which translates to **`fovy = 40.6°`** (`fovx ≈ 66.6°`).
* **Lesson:** Always convert real webcam diagonal FOV → MuJoCo vertical `fovy` before generating data. Matching 16:9 (`448×252` capture → `336×196` training = **84 visual tokens/frame**) eliminated aspect distortion, saved 12 tokens/frame, and made the ~13 cm Crazyflie/LiteWing ~40% larger in pixels.

## 2. Inspect Rendered Frames Before Generating 5,000 Episodes
* **What happened:** Visually checking our first `448×252` MuJoCo renders immediately caught two issues unit tests would never see:
  1. MuJoCo's default spot light created a harsh white circular washout on the floor that hid the ground shadow.
  2. Random RGB background clutter occasionally rolled bright red/blue tones that could be confused with landing pads.
* **Fix:** Switched to `mjLIGHT_DIRECTIONAL` with zero floor specular/reflectance (crisp ground shadow for monocular depth!) and constrained room clutter to neutral indoor wood/gray/beige tones.

## 3. Check Menagerie Actuator Gears & Signs (`bitcraze_crazyflie_2`)
* **What happened:** `mujoco_menagerie`'s `cf2.xml` defines moment actuators with `gear = -0.00001` (negative sign and ~100× weaker than a real Crazyflie's rotational authority).
* **Fix:** Overrode moment gears in `MjSpec` (`sim/scene_builder.py`) to positive `[0.0012, 0.0012, 0.0006]` N·m and built a **240 Hz** (`dt = 1/240 s`) geometric SO(3) velocity controller → exact 8 substeps per 30 Hz action and exact 40 substeps = `6.0 Hz` policy rate, `< 2 cm` hover drift, and `< 0.05 m/s` step tracking error.

## 4. Prevent Mode-Averaging & Idle Heads in Synthetic Experts
* **What happened:** Informed by `robot-data-quality`, symmetric obstacle detours (50% left / 50% right) cause behavior-cloning policies to average modes straight into the obstacle.
* **Fix:** Made obstacle detour selection deterministic by clearance/path score (ties always break camera-right) and emitted telegraphic `<think>Box blocks red; detour right.</think>` *before* initiating the turn.

## 5. Push Multi-GB Datasets Straight From RunPod to HF Hub (Not Home `rsync`)
* **What happened:** Generating 5,000 episodes took only **3.3 minutes** (`753 frames/s`), producing **4.2 GB** of shards. Pulling 4.2 GB over home internet (`3.9 MB/s`) exceeded `runpod-burst`'s 180 s auto-stop safety trap.
* **Fix:** Added `data_v1/` to `runpod-burst.toml` `excludes` (so `rsync --delete` never wipes remote datasets) and uploaded directly from the datacenter pod to a private HF dataset repo via `hf-xet` (`api.upload_folder`, since `huggingface-hub 2.8.0` removed `upload_large_folder`) — **35.6 seconds** instead of 18 minutes!
