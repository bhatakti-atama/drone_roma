# Phase 3 Execution Plan: Closed-Loop MuJoCo Eval & Round-1 DAgger

**Master Plan:** [implementation_plan.md](../implementation_plan.md)  
**Input Model:** `hf://bhataktiAtama/drone-roma-qwen25vl-3b` (`ckpt_ep0.5`, `ckpt_ep1.0`, `merged_bf16`)  
**Target:** Measure true closed-loop autonomous flight performance, failure modes, and 6 Hz KV-cached inference latency in MuJoCo (Part A), then optionally run Round-1 synthetic DAgger on failures (Part B) based on Part A results.

---

## 1. Phase-Start Gates

| Check | Status |
| :--- | :--- |
| **Branch Gate** | Dedicated branch `phase3-closed-loop-eval` (keeping `main` untouched until explicit squash-merge approval). |
| **Skill Gate** | Covered by `.agents/skills/imitation-learning` (Decision 5 evaluation protocol & Wilson CIs), official `Robotics Simulation (MuJoCo)` (`mujoco-rendering`, `sim2real-gauntlet`), `Context7`, and `runpod-burst`. No new installs needed. |
| **Gate 0 (RunPod Balance)** | Part A est. **~\$0.15–\$0.25** (1.5× required = **\$0.38**); live balance **\$2.32** → **PASS**. Part B (~1.60–\$2.00) deferred until after Part A metrics are reviewed. |

---

## 2. Workstreams

### Part A: Closed-Loop MuJoCo Evaluation (`eval/eval_closed_loop.py`)
* **Strict Train/Deploy Parity:**
  * Loads `tokenizer.yaml` and `sim_default.yaml` directly from the downloaded HF checkpoint (`merged_bf16`), guaranteeing identical `336×196` resize, `84` visual tokens/frame, $\mu = 8.0$, velocity limits, and `[151665..151920]` vocab mapping.
* **Fast Autoregressive Streaming Loop (Exact ROMA Interleaved Format):**
  * Uses `Qwen2_5_VLForConditionalGeneration` in `bf16` with `use_kernels=False` and `use_cache=True` (KV-cache across all steps of an episode!).
  * At each 6 Hz step $t$:
    1. Render `448×252` RGB frame from MuJoCo EGL → resize `336×196` → `processor.image_processor` → append `[vision_start] + 84×[image_pad] + [vision_end]`.
    2. Autoregressively generate tokens (greedy decoding, `max_new_tokens=64`, stopping at `</act>` or `<done>`).
    3. Parse optional `<think>...</think>`, extract the 20 action token IDs in `[151665..151920]`, detokenize via `MuLawActionTokenizer.decode_chunk()` (with malformed/fallback safety clamp to zero velocity!), and execute the 5-step chunk at 30 Hz in MuJoCo.
    4. Record per-step wall-clock inference latency (ms), `<think>` frequency, and failure category (`collision`, `out_of_bounds`, `timeout`, `malformed_action`).
* **Evaluation Protocol (from `imitation-learning` Decision 5):**
  * Fixed held-out initial-condition seeds (`seed_base = 900_000`, completely unseen during Phase 1 training!).
  * **90 held-out episodes** (`30` `go_to_pad` + `30` `obstacle_avoid` + `30` `sequential_2pad`), including ~35% mid-flight velocity perturbations!
  * Reports per-family & overall **success rate with 95% Wilson confidence intervals**, failure breakdown, perturbation recovery rate, and **p50 / p95 inference latency (ms)** per 6 Hz step.
  * Exports **9 annotated closed-loop rollout MP4 videos** (both successes and failure cases, with live VLM `<think>` + commanded velocity burned in!) pulled locally to `outputs/phase3_eval_videos/`.

### Part B: Round-1 Synthetic DAgger *(Decision Gate After Part A)*
* Only run if Part A closed-loop success rate is `< 85%` (or a specific family like `obstacle_avoid` / `sequential_2pad` shows compounding drift).
* `eval/collect_dagger.py`: Rolls out `merged_bf16` in MuJoCo, queries `PrivilegedExpert` at every visited state on failure/near-miss episodes, collects ~1,000–1,500 corrective trajectories, fine-tunes 1 epoch from `ckpt_ep1.0`, and re-evaluates on the exact same 90 held-out seeds.

---

## 3. Exit Criteria (Part A)

| Gate | Verification | Target |
| :--- | :--- | :--- |
| **1. Local Parser & Safety Test** | `pytest tests/test_eval_parser.py` | Clean extraction of `<think>`, 20 action IDs, `<done>`, and zero-velocity fallback on malformed streams. |
| **2. RunPod 90-Ep Closed-Loop Eval** | `runpod-burst run --queue queues/phase3_eval.json` | 90 unseen episodes evaluated on `merged_bf16`, JSON metrics + 9 annotated rollout MP4s pulled locally, pod auto-terminated (`~$0.20`). |

---

## 4. Final Phase 3 Results (`merged_bf16_v4` — COMPLETED)

Closed-loop progression on fixed unseen seeds (`seed_base = 900_000`, `20` episodes/family = `60` episodes, `configs/sim_default.yaml` with `ki_vel_z = 14.0, kp_vel_z = 8.0`):

| Checkpoint | Prompt / Training | `go_to_pad` | `obstacle_avoid` | `sequential_2pad` | Overall | Perturb. Recovery | Collisions |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `merged_bf16` (v1) | Full interleaved history | `0/20` (`0%`) | — | — | `0%` | — | `0` |
| `merged_bf16_v2` | 2-frame action-free + fixed Z-PID | `2/10` (`20%`) | `1/10` (`10%`) | `0/10` (`0%`) | `10.0%` | — | `0` |
| `merged_bf16_v3` | Milestone-only `Memory:` + Round-1 DAgger (`v2` rollouts) | `20/20` (`100%`) | `2/20` (`10%`) | `0/20` (`0%`, `20/20` Pad 1) | `36.7%` | `30.8%` (`4/13`) | `0` |
| **`merged_bf16_v4`** | **On-policy `v3` DAgger + `5×` transition milestone upsampling** | **`20/20` (`100%`)** | **`17/20` (`85%`)** | **`7/20` (`35%`)** | **`73.3%` (`44/60`)** | **`75.0%` (`9/12`)** | **`0`** |

* **HF Hub Artifact:** `hf://bhataktiAtama/drone-roma-qwen25vl-3b` (`merged_bf16_v2`, `merged_bf16_v3`, `merged_bf16_v4`).
* **Unquantized `transformers` Latency:** `912.5 ms` p50 / `1,358.1 ms` p95 → Phase 4 will quantize to **4-bit AWQ (`W4A16`)** / **vLLM** to hit `< 167 ms` (6 Hz).
* **Lessons Learned:** [phase3_lessons.md](../lessons/phase3_lessons.md).
