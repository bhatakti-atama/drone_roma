# Phase Lessons Learned

Engineering lessons, real failure modes encountered, and concrete fixes recorded at the end of each phase so future phases (and future robotics VLA projects) never hit the same traps twice.

## Index

- [phase1_lessons.md](./phase1_lessons.md) — Simulation, Kreo Owl Lite optics, MuJoCo lighting/actuators, and RunPod dataset generation.
- [phase2_lessons.md](./phase2_lessons.md) — Qwen2.5-VL-3B LoRA SFT, zero-unpack WebDataset I/O, `transformers` 5.x quirks, and budget-calibrated training.
- [phase3_lessons.md](./phase3_lessons.md) — Closed-loop MuJoCo rollout eval, anti-copycat 2-frame window, Z-PID fix, and 2-round synthetic DAgger (`0% → 73.3%`).
- [phase4_lessons.md](./phase4_lessons.md) — Phase 4 Part A: `vLLM` `<think>` logit-bias fix (`35% → 90%`), RTX 3080 VRAM mapping (`128 ms` / `7.8 Hz`), and live Kreo Owl Lite HUD *(Part B upcoming)*.
