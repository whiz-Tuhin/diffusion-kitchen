# Worklog

Daily progress log for the diffusion-kitchen project.

---

## Week 1

### Day 1 — Project Setup
- Consolidated `clip-model-profiling`, `diffusion-model-test`, and `pareto-space-characterization` into this repo
- Cleaned up helper scripts and organized directory structure

### Prior Work (pre-repo)
- **CLIP Profiling:** Profiled `clip-vit-large-patch14` across batch sizes 1-16. Throughput scales from 42.5 to 75.8 img/s.
- **Batch Profiling:** Ran SDXL and SDXL Turbo batch experiments (batch 1-8). Found super-linear batching efficiency for SDXL, optimal batch 4 for Turbo. Proved quality is batch-invariant.
- **Pareto Analysis:** Profiled SD 1.5, SD 2.1, SDXL Base, SDXL Turbo across 41 configurations with 30 prompts (1,230 evaluations). Generated Pareto frontier plots for raw latency and latency/megapixel.

---

<!-- Add new entries below, newest first -->

