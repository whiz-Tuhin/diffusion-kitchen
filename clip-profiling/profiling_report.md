# CLIP Model Profiling Report

## Experiment Setup
**Objective**: Evaluate the performance of the OpenAI CLIP model for calculating CLIP scores (image-text similarity) in a serving environment.
**Environment**:
- **Hardware**: GPU (CUDA)
- **Software**: Python 3.12, PyTorch, Hugging Face Transformers
- **Metric**: Inference time (latency) and throughput for computing CLIP scores.
- **Batches Evaluated**: 1, 2, 4, 8, 16.
- **Methodology**: 
    - The model is loaded onto the GPU.
    - Dummy images (random noise, 224x224) and text prompts ("a photo of a cat") are generated.
    - A warmup phase (3 runs) ensures the GPU is ready.
    - Profiling consists of 10 runs per batch size, measuring execution time with `torch.cuda.synchronize()` for accuracy.

## Model Details
- **Model Architecture**: `openai/clip-vit-large-patch14`
- **Framework**: Hugging Face Transformers (`CLIPModel`, `CLIPProcessor`)
- **License**: MIT (Open Source)
- **Model Size**: ~1.63 GB (Parameters + Buffers)
- **GPU Memory Footprint**: ~3.27 GB (Peak allocation during load/inference)

## Performance Trends
1.  **Latency vs. Batch Size**:
    - **Total Batch Latency** increases linearly with batch size (from ~23.5ms for batch 1 to ~211ms for batch 16).
    - **Per-Image Latency** decreases significantly as batch size increases. Processing a single image takes ~23.5ms in isolation, but drops to ~13.2ms per image when processed in a batch of 16. This indicates better GPU utilization at higher batch sizes.

2.  **Throughput**:
    - Throughput (images/second) improves with larger batches.
    - **Batch 1**: ~42.5 img/s
    - **Batch 16**: ~75.8 img/s
    - The diminishing returns suggests we might be approaching the compute/memory bandwidth limit or overhead saturation for this specific operation, but there is still a clear benefit to batching.

3.  **Model Loading**:
    - Loading the model takes approximately **3 seconds** (~3013 ms). This is a one-time cost but relevant for cold-start scenarios in a serving framework.
