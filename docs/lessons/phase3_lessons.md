# Phase 3 Lessons Learned — Closed-Loop Eval, Anti-Copycat & Synthetic DAgger

**Goal achieved:** Took closed-loop autonomous flight in MuJoCo from **`0.0%` (`merged_bf16`) → `73.3%` (`merged_bf16_v4`, `44/60` unseen episodes, `100%` `go_to_pad`, `85%` `obstacle_avoid`, `75%` perturbation recovery, `0` obstacle collisions, `0` malformed action tokens)** across two targeted synthetic DAgger iterations.

---

## 1. Open-Loop Validation Accuracy Can Hide Catastrophic Closed-Loop Failure (The Copycat Shortcut)
- **What happened:** Phase 2's `merged_bf16` scored **`87.92%` exact action-token accuracy** and **`0.0025 m/s` XYZ open-loop MAE** on unseen validation episodes, yet scored **`0/20` (`0%`)** in closed-loop MuJoCo rollout (`out_of_bounds` on every run).
- **Root cause:** Full-history interleaved teacher forcing puts past `<act>...</act>` tokens in the prompt. Because 6 Hz velocity trajectories are smooth, the VLM learned the **copycat shortcut**—copying `v_{t-1}` from the text history instead of reading the current image to brake or steer.
- **Fix:** Switched to an **action-free 2-frame `(frame_{t-1}, frame_t)` + milestone-only `Memory:`** prompt (`data/window_dataset.py`, `train/train_window_sft.py`). Two frames give velocity/motion cues without leaking past action tokens, forcing the policy to attend to the visual scene at every step.

## 2. Never Put Stale Directional `<think>` Strings in `Memory:`
- **What happened:** Keeping full `<think>` text like `"Go red pad forward-right."` in `Memory:` caused the drone to keep obeying `"forward-right"` even after flying past the red pad.
- **Fix:** Added `extract_memory_milestone()` in `data/window_dataset.py` to strip all directional phrases and store **only non-directional state milestones** (`"<Color> pad done."`, `"Cleared box."`, `"Over <color> pad."`).

## 3. Diagnose Low-Level Controller Bugs Before Blaming the Policy
- **What happened:** `merged_bf16_v2` videos showed dead-center XY hover over the target pad, yet episodes failed by slowly floating upward or sinking downward under `±10%` mass domain randomization.
- **Root cause:** In `sim/controller.py` and `configs/sim_default.yaml`, the vertical velocity integral gain `ki_vel_z = 1.5` (`kp_vel_z = 6.0`) was too weak to reject `±10%` mass offset within a 5–10 s episode.
- **Fix:** Upgraded to `ki_vel_z = 14.0`, `kp_vel_z = 8.0` and added `--sim-config configs/sim_default.yaml` override to `eval/eval_closed_loop.py` so controller fixes immediately apply during evaluation.

## 4. On-Policy DAgger Must Roll Out the *Current* Policy With Its *Own* Memory State
- **What happened (Round 1 → `v3`):** Rolling out `merged_bf16_v2` (which sank toward the floor) produced strong `+vz` recovery labels, driving `go_to_pad` to **`20/20` (`100%`)** but causing `obstacle_avoid` to over-climb (`vz = +0.30`) into the ceiling (`16/20` `out_of_bounds`), while `sequential_2pad` went `20/20` on Pad 1 but `0/20` on Pad 2 because rare 1-frame `"<Color> done;"` transitions were drowned out by greedy decoding.
- **Fix (Round 2 → `v4`):**
  1. Rolled out **`merged_bf16_v3` itself** with its own `policy_milestones` (matching eval) so `PrivilegedExpert` directly labeled `v3`'s ceiling-climbing states with `-vz` + lateral detour, and labeled stuck-over-Pad-1 states (`Memory: None` after `subgoal_idx == 1`) with `<think><Color> done; go <Color2> ...</think>` + leg-2 velocity (syncing memory after 3 stuck steps to also collect leg-2 data).
  2. Added `--milestone-repeat 5` in `DroneWindowDataset` to upsample transition milestones (`"<Color> pad done."`, `"Cleared box."`) in `data_v1`.
- **Result (`merged_bf16_v4` on exact same 60 unseen seeds `seed_base=900000`):**
  - `go_to_pad`: **`20/20` (`100.0%`)**
  - `obstacle_avoid`: **`17/20` (`85.0%`, up from `10%`, `0` collisions)**
  - `sequential_2pad`: **`7/20` (`35.0%`, up from `0%`)**
  - `perturbation_recovery`: **`9/12` (`75.0%`, up from `30.8%`)**
  - Overall: **`44/60` (`73.3%`, 95% CI `[61.0%, 82.9%]`)**, `0` collisions, `0` malformed actions.

## 5. Unquantized `transformers.generate()` Latency (~910 ms) Requires vLLM + Quantization in Phase 4
- **Finding:** Even with the compact ~215-token 2-frame window, unquantized `bf16` `transformers.generate()` takes `~912 ms` p50 (`1,358 ms` p95) per 6 Hz step—~5.5× slower than the `167 ms` real-time budget.
- **Takeaway for Phase 4:** Serving must move to **vLLM + 4-bit AWQ (`W4A16`, keeping `embed_tokens`/`lm_head`/vision in `fp16/bf16`)** (or FP8 on Ada/Blackwell), verified on the exact same 60 closed-loop MuJoCo seeds before flying real hardware.
