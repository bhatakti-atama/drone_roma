# Workspace Rules — Drone ROMA

## Mandatory Gates

### 1. Phase-Start Gates
Before starting a new phase (`Phase 1` → `Phase 4`):
1. **Skill Gate:** Check the reference skill repos listed in `docs/implementation_plan.md` (Section 9) and install only skills that fill a genuine gap for that phase.
2. **RunPod Balance & Budget Gate:** Before provisioning any RunPod pod, verify live account balance `>= estimated_run_cost × 1.5`. If insufficient, stop and inform the user before creating a pod.

### 2. Pre-Commit Gates (Mandatory Before Every `git commit`)
1. **Docs Consistency Gate:** Verify that `docs/implementation_plan.md`, `docs/README.md`, `docs/phases/*.md`, `configs/*.yaml`, `runpod-burst.toml`, and `queues/*.json` agree on all key parameters (physics `dt`/rate, camera resolution & `fovy`, $\mu$-law & vocab IDs, HF repo IDs, file paths) and confirm no secrets (`.env*`) or large binaries are staged.
2. **Fresh-Agent Review Gate:** Invoke a fresh read-only `research` subagent to independently review `git status` and the staged diff (`git diff --cached`) for bugs, secret leaks, config/doc drift, and test gaps. Resolve any blockers before committing.
