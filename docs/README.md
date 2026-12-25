# Project Documentation

This directory holds the master engineering plan and detailed phase-wise execution plans for **Fixed-Camera Drone VLA (ROMA-Style)**.

## Documents

- [PROGRESS.md](./PROGRESS.md) — Current project status, verified benchmarks, cached models/hardware limits, and Phase 4B session handoff.
- [implementation_plan.md](./implementation_plan.md) — Master architecture, locked decisions, token format, and risk register.
- [Original Rough Spec](../drone_roma_style_vla_project_spec.md) — Initial project specification.

## Phase Plans (`docs/phases/`)

- [phase1_sim_and_data.md](./phases/phase1_sim_and_data.md) — MuJoCo Crazyflie environment, 240 Hz inner-loop controller, task suite, privileged expert, $\mu$-law tokenizer, and RunPod dataset generation.
- [phase2_sft_training.md](./phases/phase2_sft_training.md) — Qwen2.5-VL-3B LoRA SFT pipeline, 10-episode overfit gate, multi-checkpoint saving, and HF Hub export.
- [phase3_closed_loop_eval_dagger.md](./phases/phase3_closed_loop_eval_dagger.md) — Closed-loop MuJoCo benchmark, latency profiling, and Round-1 synthetic DAgger.
- [phase4_litewing_hardware.md](./phases/phase4_litewing_hardware.md) — 4-bit AWQ quantization, RTX 3080 VRAM stress test, Kreo Owl Lite live arrow check, LiteWing CRTP bridge, and safety watchdog.

## Lessons Learned (`docs/lessons/`)

- [lessons/README.md](./lessons/README.md) — Index of engineering lessons and failure-mode fixes from each phase.
- [phase1_lessons.md](./lessons/phase1_lessons.md) — Phase 1 lessons (Kreo Owl Lite optics, MuJoCo lighting/gears, HF datacenter uploads).
- [phase2_lessons.md](./lessons/phase2_lessons.md) — Phase 2 lessons (zero-unpack tar I/O, `torchvision` ABI, `transformers` 5.x kernels, budget gating).
- [phase3_lessons.md](./lessons/phase3_lessons.md) — Phase 3 lessons (anti-copycat 2-frame window, milestone-only memory, Z-PID fix, 2-round synthetic DAgger).
- [phase4_lessons.md](./lessons/phase4_lessons.md) — Phase 4 Part A lessons (`vLLM` logit-bias parity fix, RTX 3080 VRAM ceiling, live Kreo Owl Lite HUD).
