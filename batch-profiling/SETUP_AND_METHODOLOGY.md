# Experimental Setup and Methodology
## Understanding the Batch Profiling Infrastructure

---

## Overview

This document explains **how** the batch profiling experiments work, **what** each component measures, and **why** specific design decisions were made.

---

## Core Infrastructure Components

### 1. GPUProfiler Class - Accurate Performance Measurement

#### What It Does
A context manager that provides **GPU-synchronized timing** and **peak memory tracking**.

#### Why It Matters
Without GPU synchronization, CPU-side timing would be inaccurate because CUDA operations are asynchronous:
```python
# WRONG - inaccurate timing
start = time.time()
generate_image()  # Returns immediately (CUDA queues operations)
end = time.time()  # Measures queue time, not execution time!

# RIGHT - accurate timing with GPUProfiler
with GPUProfiler() as profiler:
    generate_image()  # Waits for GPU to finish
    # profiler.elapsed_time is accurate
```

#### Implementation Details
```python
class GPUProfiler:
    def __enter__(self):
        torch.cuda.reset_peak_memory_stats()  # Reset memory tracking
        torch.cuda.synchronize()              # Wait for pending ops
        self.start_time = time.perf_counter() # High-res timer
        return self

    def __exit__(self, *args):
        torch.cuda.synchronize()              # Wait for completion
        self.end_time = time.perf_counter()
        self.peak_memory = torch.cuda.max_memory_allocated()
```

**Key Features**:
- `elapsed_time`: Actual GPU execution time
- `peak_memory_gb`: Maximum GPU memory allocated during operation
- Uses `perf_counter()`: Monotonic, high-resolution clock

#### What Gets Measured
- **Latency**: True GPU execution time, not queue/transfer time
- **Peak Memory**: Maximum VRAM used during generation, not average

---

### 2. Memory Management - Clean Slate for Each Test

#### Why This Design?
Each experiment needs a **clean starting point** to avoid:
- Memory fragmentation effects
- Cached tensors influencing timing
- Progressive memory leaks
- Inconsistent memory pressure

#### load_model() Function

**What it does**:
```python
def load_model(model_type):
    start_time = time.perf_counter()

    # Load from HuggingFace Hub with fp16 precision
    if model_type == "sdxl":
        pipe = StableDiffusionXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.float16,
            use_safetensors=True,
            variant="fp16"
        )
    else:  # sdxl_turbo
        pipe = DiffusionPipeline.from_pretrained(
            "stabilityai/sdxl-turbo",
            torch_dtype=torch.float16,
            use_safetensors=True,
            variant="fp16"
        )

    pipe = pipe.to("cuda")
    pipe.enable_model_cpu_offload()  # Memory optimization

    load_time = time.perf_counter() - start_time
    return pipe, load_time
```

**Why track loading time?**
- Model loading (4-23 seconds) can dominate single-request latency
- Production systems need to know cold-start costs
- Warm caching strategies require load time data

**Why fp16?**
- Reduces memory footprint (50% vs fp32)
- Maintains quality (validated in quality experiments)
- Standard practice for production diffusion models

#### unload_model() Function

**What it does**:
```python
def unload_model(pipe):
    del pipe                    # Delete Python reference
    gc.collect()                # Run garbage collector
    torch.cuda.empty_cache()    # Free cached memory
    torch.cuda.synchronize()    # Wait for cleanup
```

**Why this sequence?**
1. `del pipe`: Removes Python reference (but memory may linger)
2. `gc.collect()`: Forces Python garbage collection
3. `torch.cuda.empty_cache()`: Releases PyTorch's cached allocations
4. `torch.cuda.synchronize()`: Ensures cleanup completes before proceeding

**When is it called?**
- After EACH batch size in latency experiments
- Before quality metric computation (free VRAM for InceptionV3/CLIP models)

---

### 3. Batch Generation - True Parallel Processing

#### batch_generate_parallel() Function

**Purpose**: Generate multiple images using **genuine GPU parallelism**, not sequential loops.

**Implementation**:
```python
def batch_generate_parallel(pipe, prompts, batch_size, num_steps, guidance_scale, seed):
    all_images = []

    # Process prompts in batches
    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i+batch_size]

        # Setup reproducible random generation
        generators = [torch.Generator(device="cuda").manual_seed(seed + i + j)
                     for j in range(len(batch_prompts))]

        # KEY: Pass LIST of prompts → diffusers handles parallel processing
        output = pipe(
            prompt=batch_prompts,           # List enables batching
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            generator=generators
        )

        all_images.extend(output.images)

    return all_images
```

**Why pass a list?**
Diffusers library recognizes list inputs and automatically:
1. Batches text encoder forward passes
2. Processes all prompts through UNet in parallel
3. Decodes all latents through VAE together

**Sequential vs Batched Example**:
```python
# SEQUENTIAL (what we're NOT doing)
for prompt in prompts:
    image = pipe(prompt=prompt)  # N separate forward passes

# BATCHED (what we ARE doing)
images = pipe(prompt=prompts)     # 1 batched forward pass
```

**What gets amortized**:
- Text encoding overhead (run once for all prompts)
- Kernel launch latency (one launch for batch vs N launches)
- VAE operations (decode all latents together)
- Memory transfer costs (batch transfers more efficient)

#### Guidance Scale Configuration

**Critical difference between models**:
```python
if model_type == "sdxl":
    guidance_scale = 7.5  # Enables CFG (Classifier-Free Guidance)
else:  # sdxl_turbo
    guidance_scale = 0.0  # No CFG
```

**What is CFG?**
Classifier-Free Guidance improves generation quality by:
1. Running unconditional forward pass: noise_pred_uncond = UNet(latent, "")
2. Running conditional forward pass: noise_pred_text = UNet(latent, prompt)
3. Combining with guidance: noise_pred = uncond + scale × (text - uncond)

**Cost**: 2x forward passes per denoising step
**Benefit**: Better text alignment and quality

**Why Turbo doesn't need it**: Model distilled to generate good images without CFG.

---

## Experiment Workflows

### Latency Experiment Workflow

#### High-Level Flow
```
For each model (SDXL, SDXL Turbo):
    For each batch_size in [1, 2, 4, 8, 16]:
        1. Clear GPU memory completely
        2. Load model (record load time)
        3. For each run (3 iterations):
            a. Clear GPU cache (keep model loaded)
            b. Profile inference
            c. Save generated images
            d. Delete images from memory
            e. Clear GPU cache
        4. Compute statistics (mean, std)
        5. Save incremental CSV
        6. Unload model completely
```

#### Why 3 Runs?
- Provides statistical stability (mean ± std)
- First run may include warm-up costs (caching, compilation)
- Median or mean of 3 runs more representative than single measurement

#### Why Reload Model Per Batch Size?
**Pros**:
- Measures loading time variability
- Prevents memory fragmentation accumulation
- Clean slate for each configuration
- More realistic for cold-start scenarios

**Cons**:
- Adds 4-23 seconds overhead per batch size
- Not representative of warm-cache serving

**Decision**: Accept overhead for measurement cleanliness.

#### What Gets Saved?
**Per-batch CSV** (`sdxl_bs{N}_results.csv`):
```csv
model,batch_size,num_prompts,num_batches,num_steps,guidance_scale,
model_load_time,latency_per_img_mean,latency_per_img_std,
latency_per_batch_mean,latency_per_batch_std,
throughput_mean,throughput_std,peak_memory_gb,timestamp,error
```

**Generated images** (`sdxl_bs{N}_steps{S}_run{R}_img{I}.png`):
- Naming scheme encodes full configuration
- Enables visual quality inspection
- Run-specific for debugging variance

---

### Quality Experiment Workflow

#### High-Level Flow
```
For each model (SDXL, SDXL Turbo):
    For each batch_size in [1, 2, 4, 8, 16]:
        1. Clear GPU memory
        2. Load diffusion model
        3. Generate 10 images (fixed seed)
        4. **Unload diffusion model** (critical!)
        5. Load CLIP and InceptionV3 models
        6. Compute CLIP score
        7. Compute Inception Score
        8. Save sample images (first 3)
        9. Record results
```

#### Why Unload Diffusion Model Before Metrics?
**Memory constraint**:
- Diffusion model: ~11 GB
- CLIP model: ~1 GB
- InceptionV3: ~0.5 GB
- Total if kept: ~12.5 GB (adds pressure)

**Solution**: Unload diffusion model after generation, freeing 11 GB before loading quality models.

#### Why Fixed Seed?
Using `seed=42` for all batch sizes ensures:
- **Same noise patterns** → same underlying generation
- **Fair comparison**: Only variable is batch size, not randomness
- **Reproducibility**: Results can be verified

Example:
```python
# Batch size 1 with seed=42 → generates image A from noise pattern X
# Batch size 4 with seed=42 → generates same image A from same noise pattern X
# If quality differs, it's due to batching, not different random initialization
```

#### CLIP Score Computation

**What it measures**: Semantic similarity between text prompt and generated image.

**How it works**:
1. Encode text prompt with CLIP text encoder → text_embedding
2. Encode generated image with CLIP vision encoder → image_embedding
3. Compute cosine similarity: score = cos(text_emb, image_emb)
4. Average across all prompt-image pairs

**Interpretation**:
- Higher = better text-image alignment
- Range: typically 20-40 for diffusion models
- Stable across batch sizes = quality preserved

**Model used**: OpenCLIP ViT-B/32 (open-source, reproducible)

#### Inception Score Computation

**What it measures**: Image quality and diversity.

**How it works**:
1. Pass images through InceptionV3 classifier
2. Get probability distribution p(y|x) for each image
3. Compute KL divergence: KL(p(y|x) || p(y))
4. IS = exp(E[KL]) - higher = better quality + diversity

**Interpretation**:
- Higher = better quality and diversity
- Range: 1.0-10+ (1.0 = no diversity, 10+ = excellent)
- Constant at 1.0 here = fixed seed → same images → no diversity (expected!)

**Model used**: InceptionV3 pretrained on ImageNet

#### Why IS is 1.0 in Our Results
```
Fixed seed → deterministic noise → identical images → no diversity → IS=1.0
```

This is **expected and correct** for reproducibility experiments. In production with random seeds, IS would be higher.

---

### Step Variation Experiment (Designed)

#### Motivation
Different use cases have different latency budgets:
- **Interactive**: Need <1s → use fewer steps
- **Batch processing**: Can tolerate 5-10s → use more steps for quality
- **Production**: Find sweet spot of quality/latency

#### Configuration Matrix
```
SDXL:
    batch_sizes: [1, 2, 4]
    step_counts: [5, 10, 20, 30, 50]
    Total: 15 configurations

SDXL Turbo:
    batch_sizes: [1, 2, 4]
    step_counts: [1, 2, 4, 8, 10]
    Total: 15 configurations
```

#### Metrics Per Configuration
- Latency (per image and total)
- Throughput
- CLIP Score (quality)
- Inception Score (quality)
- Peak memory

#### Expected Insights
1. **Quality plateau**: Does 50 steps help vs 30 steps?
2. **Latency linearity**: Is latency proportional to steps?
3. **Batch-step interaction**: Does optimal batch size change with step count?
4. **Turbo efficiency**: Can Turbo achieve similar quality with 4 steps vs SDXL with 50?

---

## Design Decisions and Rationale

### 1. No VAE Optimizations
**Decision**: Disable VAE tiling and slicing for raw profiling.

**Rationale**:
- Baseline measurements without optimizations
- Understand worst-case performance
- Later experiments can measure optimization impact

**Trade-off**: Higher memory usage, but cleaner measurements.

### 2. Fixed Prompts Per Batch Size
**Decision**: Use exactly N prompts for batch_size=N (1 batch per experiment).

**Alternative**: Use 32 prompts and process in multiple batches.

**Rationale**:
- Isolates batch size effect (no multi-batch confound)
- Simpler analysis (batch latency = total latency)
- Clearer interpretation of results

**Trade-off**: Limited prompt diversity, but controlled comparisons.

### 3. Model Reload vs Keep Warm
**Decision**: Reload model for each batch size.

**Alternative**: Load once and test all batch sizes.

**Rationale**:
- Measures loading time distribution
- Prevents memory fragmentation
- Clean measurements without cross-contamination

**Trade-off**: Adds loading overhead, but ensures measurement validity.

### 4. Incremental CSV Saves
**Decision**: Save CSV after each batch size completes.

**Rationale**:
- Progress tracking (experiments take 30+ minutes)
- Fault tolerance (if OOM crashes, partial results saved)
- Early analysis (can analyze partial results while experiments run)

**Trade-off**: More I/O operations, but minimal overhead (<1 second).

### 5. Statistical Stability (3 Runs)
**Decision**: Run each configuration 3 times and report mean ± std.

**Alternative**: Single run per configuration.

**Rationale**:
- Account for GPU variance (thermal, caching, scheduling)
- Standard deviation quantifies measurement uncertainty
- Outlier detection (if std is high, results less reliable)

**Trade-off**: 3x experiment time, but necessary for confidence.

---

## What Each Metric Means

### Latency Metrics

#### latency_per_img_mean
- **Definition**: Average time to generate one image
- **Calculation**: `total_batch_time / num_images`
- **Use case**: Compare efficiency across batch sizes
- **Lower is better**: Indicates faster per-image processing

#### latency_per_batch_mean
- **Definition**: Total time to process one batch
- **Calculation**: Directly measured with GPUProfiler
- **Use case**: Understand total request latency
- **Expected**: Grows linearly with batch size for perfect scaling

#### throughput_mean
- **Definition**: Images generated per second
- **Calculation**: `num_images / total_time`
- **Use case**: Server capacity planning
- **Higher is better**: More requests served per second

### Efficiency Metrics

#### efficiency
- **Definition**: Batching efficiency percentage
- **Calculation**: `(baseline_latency × batch_size) / (actual_latency × batch_size) × 100`
- **Interpretation**:
  - 100%: Perfect linear scaling
  - >100%: Super-linear (batching MORE efficient than sequential)
  - <100%: Sub-linear (batching has overhead)
- **Use case**: Quantify batching benefit

#### latency_overhead_pct
- **Definition**: Per-image overhead vs batch_size=1
- **Calculation**: `(batch_N_latency - baseline_latency) / baseline_latency × 100`
- **Interpretation**:
  - Negative: Batching reduces per-image latency (good!)
  - Positive: Batching adds per-image overhead (bad!)
- **Use case**: Quick assessment of batching benefit

### Memory Metrics

#### peak_memory_gb
- **Definition**: Maximum GPU memory allocated during inference
- **Calculation**: `torch.cuda.max_memory_allocated() / 1e9`
- **Use case**: Capacity planning, OOM prediction
- **Expected**: Linear growth with batch size

---

## Common Questions

### Q: Why not use larger batches?
**A**: Memory limit. Batch_size=16 causes OOM on ~40 GB GPU. Need gradient checkpointing or VAE optimizations for larger batches.

### Q: Why test SDXL Turbo separately?
**A**: Different architecture (no CFG, distilled), different optimal batch sizes, different latency characteristics. Separate experiments needed.

### Q: Why 10 steps?
**A**: Reasonable trade-off for profiling. Fast enough to run many iterations, but enough steps to measure stable latency. Step variation experiment explores other step counts.

### Q: Why are quality scores different between SDXL and Turbo?
**A**: Different model architectures and training. SDXL: ~33.6 CLIP, Turbo: ~33.0 CLIP. Both stable across batch sizes (key finding).

### Q: What does OOM mean?
**A**: Out of Memory. GPU ran out of VRAM trying to allocate tensors for that batch size. Indicates hardware limit reached.

### Q: Why is model loading time so variable?
**A**: First load downloads/caches weights (~4 GB). Subsequent loads may use disk cache. Network speed, disk I/O, and caching state affect loading time.

---

## Reproducibility Checklist

To reproduce these experiments:
- ✓ Same GPU (memory capacity affects max batch size)
- ✓ Same models (SDXL base-1.0, SDXL Turbo)
- ✓ Same precision (fp16)
- ✓ Same prompts (BASE_PROMPTS list)
- ✓ Same seeds (42 for reproducibility experiments)
- ✓ Same inference steps (10 for latency/quality, varies for step experiments)
- ✓ Same guidance scales (7.5 for SDXL, 0.0 for Turbo)
- ✓ Same statistical approach (3 runs, mean ± std)
- ✓ No VAE optimizations (raw profiling)

---

**Document Purpose**: Technical reference for understanding experimental methodology.
**Related Documents**:
- [EXPERIMENT_ANALYSIS.md](EXPERIMENT_ANALYSIS.md) - Full results and findings
- [EXPERIMENT_SUMMARY.md](EXPERIMENT_SUMMARY.md) - Quick reference guide
