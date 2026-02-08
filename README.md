# diffusion-kitchen

Profiling and benchmarking suite for diffusion model serving. This repo characterizes the latency-quality-throughput trade-offs across multiple Stable Diffusion variants to inform model selection and serving decisions (e.g., for [MetaServe](https://github.com/your-org/metaserve)-style SLO-aware scheduling).

## Repository Structure

```
diffusion-kitchen/
├── clip-profiling/        # CLIP model inference profiling
├── batch-profiling/       # SDXL & SDXL Turbo batch size experiments
├── pareto-analysis/       # Multi-model Pareto frontier characterization
├── WORKLOG.md             # Daily progress log
└── README.md              # You are here
```

## What's Inside

### 1. `clip-profiling/` — CLIP Scoring Baseline

Profiles OpenAI's `clip-vit-large-patch14` to measure the cost of computing quality scores (used as the "accuracy" metric in later experiments).

| Batch Size | Throughput (img/s) | Per-Image Latency (ms) |
|:---:|:---:|:---:|
| 1 | 42.5 | 23.5 |
| 8 | 65.2 | 15.3 |
| 16 | 75.8 | 13.2 |

**Key files:** `clip_score.py`, `profiling_experiments.ipynb`, `profiling_report.md`

### 2. `batch-profiling/` — Batch Size Experiments

Measures how batch size affects latency, throughput, GPU memory, and image quality for SDXL and SDXL Turbo.

**Key findings:**
- **SDXL:** 10.6% per-image latency reduction at batch 8 vs batch 1 (2.66s → 2.38s). Super-linear batching efficiency (111-114%).
- **SDXL Turbo:** Optimal at batch 4 (1.43s/image, 7.5% faster). Efficiency drops at batch 8.
- **Quality is batch-invariant:** CLIP score variation < 0.2% across all batch sizes for both models.
- **Memory:** Linear scaling — ~11 GB base + 4.7 GB per batch unit. OOM at batch 16 on 40 GB GPU.

**Key files:** `batch_profiling.ipynb`, `EXPERIMENT_ANALYSIS.md`, `SETUP_AND_METHODOLOGY.md`

### 3. `pareto-analysis/` — Pareto Frontier Characterization

The main event. Profiles 4 diffusion models across multiple step counts and guidance scales, then plots the Pareto frontier of **quality (ImageReward) vs. latency**.

**Models profiled:** SD 1.5, SD 2.1, SDXL Base, SDXL Turbo

**Configurations:** 41 (model, steps, CFG) combinations x 30 prompts = 1,230 image evaluations

| Model | Steps | CFG | Latency (s) | ImageReward Accuracy |
|:---:|:---:|:---:|:---:|:---:|
| SD 1.5 | 10 | 7.5 | 0.52 | 54.2% |
| SD 2.1 | 10 | 7.5 | 0.48 | 52.4% |
| SDXL Base | 10 | 7.5 | 2.44 | 65.0% |
| SDXL Turbo | 4 | 0.0 | 0.42 | 80.1% |

Two Pareto plots are generated:
- **Raw Latency** — for SLO-based model assignment
- **Latency/Megapixel** — fair cross-resolution efficiency comparison (SDXL generates 4x more pixels than SD 1.5/2.1)

**Key files:** `diffusion_profiler.py`, `diffusion_pareto_profiling.ipynb`, `diffusion_pareto_results_30prompts.csv`

## Hardware

All experiments run on NVIDIA GPUs (~40 GB VRAM) with CUDA, PyTorch, and HuggingFace Diffusers.

## Quick Start

```bash
# Install dependencies
pip install torch diffusers transformers accelerate image-reward

# Run CLIP profiling
cd clip-profiling && jupyter notebook profiling_experiments.ipynb

# Run batch profiling
cd batch-profiling && jupyter notebook batch_profiling.ipynb

# Run Pareto analysis
cd pareto-analysis && jupyter notebook diffusion_pareto_profiling.ipynb
```
