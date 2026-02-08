import torch
import time
import pandas as pd
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline, DiffusionPipeline, AutoPipelineForText2Image, FluxPipeline
from transformers import CLIPModel, CLIPProcessor
from PIL import Image
import gc
import os

# Configuration
RESULTS_FILE = "diffusion_profiling_results.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLIP_MODEL_ID = "openai/clip-vit-large-patch14"
CACHE_DIR = "/coc/scratch/dgarg/metaserve_models/diffusion-models"

# Models to Profile (Phase 1)
MODELS = {
    # "sd1-5": {"id": "runwayml/stable-diffusion-v1-5", "type": "sd1-5"},
    "sdxl-base": {"id": "stabilityai/stable-diffusion-xl-base-1.0", "type": "sdxl"},
    "sdxl-turbo": {"id": "stabilityai/sdxl-turbo", "type": "sdxl-turbo"},
    # "sd2-1": {"id": "stabilityai/stable-diffusion-2-1", "type": "sd2"},
    
    # Custom / New Models (Phase 2)
    "qwen-image": {"id": "Qwen/Qwen-Image-2512", "type": "auto"},
    "z-image-turbo": {"id": "Tongyi-MAI/Z-Image-Turbo", "type": "auto"},
    "flux-2-klein": {"id": "black-forest-labs/FLUX.2-klein-4B", "type": "flux"},
    "bagel": {"id": "ByteDance-Seed/BAGEL-7B-MoT", "type": "auto"},
}

PROMPTS = [
    "A futuristic city with flying cars and neon lights",
    "A portrait of a cyberpunk warrior with glowing eyes",
    "A serene landscape with a mountain lake at sunset",
    "A cute astronaut cat floating in space",
    "A delicious plate of sushi with intricate details"
]

class DiffusionProfiler:
    def __init__(self):
        self.clip_model = None
        self.clip_processor = None
        self.results = []
    
    def load_clip(self):
        if self.clip_model is None:
            print(f"Loading Evaluator: {CLIP_MODEL_ID}...")
            self.clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID, cache_dir=CACHE_DIR).to(DEVICE)
            self.clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID, cache_dir=CACHE_DIR)
            self.clip_model.eval()

    def get_clip_score(self, image, text):
        self.load_clip()
        with torch.no_grad():
            inputs = self.clip_processor(text=[text], images=image, return_tensors="pt", padding=True).to(DEVICE)
            outputs = self.clip_model(**inputs)
            logits_per_image = outputs.logits_per_image
        return logits_per_image.item()

    def load_model(self, model_info):
        model_id = model_info["id"]
        model_type = model_info["type"]
        print(f"Loading Model: {model_id}...")
        
        pipeline = None
        if model_type == "sdxl" or model_type == "sdxl-turbo":
            pipeline = StableDiffusionXLPipeline.from_pretrained(model_id, torch_dtype=torch.float16, use_safetensors=True, cache_dir=CACHE_DIR)
        elif model_type == "sd1-5" or model_type == "sd2":
            pipeline = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16, use_safetensors=True, cache_dir=CACHE_DIR)
        elif model_type == "flux":
            pipeline = FluxPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16, use_safetensors=True, cache_dir=CACHE_DIR)
        elif model_type == "auto":
             pipeline = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=torch.float16, use_safetensors=True, cache_dir=CACHE_DIR)
        else:
             pipeline = DiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16, use_safetensors=True, cache_dir=CACHE_DIR)

        if pipeline:
            pipeline.to(DEVICE)
        
        return pipeline

    def measure_model_size(self, pipeline):
        # Rough estimate of parameter count
        params = 0
        for p in pipeline.unet.parameters():
            params += p.numel()
        return params / 1e9 # Billions

    def profile(self, dry_run=False):
        prompts = PROMPTS[:1] if dry_run else PROMPTS
        
        for name, info in MODELS.items():
            print(f"--- Profiling {name} ---")
            try:
                pipeline = self.load_model(info)
                if not pipeline:
                    print(f"Failed to load {name}")
                    continue
                
                # Warmup
                print("Warming up...")
                pipeline(prompt="warmup", num_inference_steps=1 if info["type"] == "sdxl-turbo" else 10)
                
                latencies = []
                clip_scores = []
                
                model_params_b = self.measure_model_size(pipeline)
                print(f"Model Size: {model_params_b:.2f} B Params (UNet)")

                steps = 1 if info["type"] == "sdxl-turbo" else 30 # Default steps
                
                for prompt in prompts:
                    torch.cuda.synchronize()
                    start_time = time.time()
                    
                    if info["type"] == "sdxl-turbo":
                        image = pipeline(prompt=prompt, num_inference_steps=1, guidance_scale=0.0).images[0]
                    else:
                        image = pipeline(prompt=prompt, num_inference_steps=steps).images[0]
                        
                    torch.cuda.synchronize()
                    end_time = time.time()
                    
                    latency = end_time - start_time
                    latencies.append(latency)
                    
                    score = self.get_clip_score(image, prompt)
                    clip_scores.append(score)
                    
                    print(f"Prompt: '{prompt[:20]}...' | Latency: {latency:.4f}s | CLIP: {score:.4f}")

                avg_latency = sum(latencies) / len(latencies)
                avg_clip = sum(clip_scores) / len(clip_scores)
                
                self.results.append({
                    "Model": name,
                    "Model ID": info["id"],
                    "Params (B)": model_params_b,
                    "Avg Latency (s)": avg_latency,
                    "Avg CLIP Score": avg_clip,
                    "Steps": steps
                })
                
                # Cleanup
                del pipeline
                torch.cuda.empty_cache()
                gc.collect()
                
            except Exception as e:
                print(f"Error profiling {name}: {e}")

        # Save
        df = pd.DataFrame(self.results)
        df.to_csv(RESULTS_FILE, index=False)
        print(f"Results saved to {RESULTS_FILE}")
        print(df)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    
    profiler = DiffusionProfiler()
    profiler.profile(dry_run=args.dry_run)
