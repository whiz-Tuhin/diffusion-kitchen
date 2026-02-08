import time
import torch
import pandas as pd
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np

class CLIPProfiler:
    def __init__(self, model_name="openai/clip-vit-large-patch14", device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading model {model_name} on {self.device}...")
        
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()

        start_load = time.time()
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        end_load = time.time()
        
        self.load_time_ms = (end_load - start_load) * 1000
        print(f"Model loaded in {self.load_time_ms:.2f} ms.")

        # Calculate model size in MB
        param_size = 0
        for param in self.model.parameters():
            param_size += param.nelement() * param.element_size()
        buffer_size = 0
        for buffer in self.model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
            
        self.model_size_mb = (param_size + buffer_size) / 1024**2
        print(f"Model Size: {self.model_size_mb:.2f} MB")

        if self.device == "cuda":
            self.gpu_memory_mb = torch.cuda.max_memory_allocated() / 1024**2
            print(f"Max GPU Memory Allocated during load: {self.gpu_memory_mb:.2f} MB")
        else:
            self.gpu_memory_mb = 0


    def get_dummy_data(self, batch_size):
        # Generate dummy images (random noise) and text
        images = [Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)) for _ in range(batch_size)]
        texts = ["a photo of a cat"] * batch_size
        return images, texts

    def compute_score(self, images, texts):
        inputs = self.processor(text=texts, images=images, return_tensors="pt", padding=True).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits_per_image = outputs.logits_per_image  # this is the image-text similarity score
            # CLIP score is usually logits_per_image, sometimes scaled. 
            # We just want the calculation time, so the raw output is fine.
        
        return logits_per_image

    def profile(self, batch_sizes=[1, 2, 4, 8, 16], num_runs=10, warmup_runs=3):
        results = []
        
        for bs in batch_sizes:
            print(f"Profiling batch size: {bs}")
            images, texts = self.get_dummy_data(bs)
            
            # Warmup
            for _ in range(warmup_runs):
                self.compute_score(images, texts)
                
            # Benchmark
            latencies = []
            for _ in range(num_runs):
                if self.device == "cuda":
                    torch.cuda.synchronize()
                start_time = time.time()
                
                self.compute_score(images, texts)
                
                if self.device == "cuda":
                    torch.cuda.synchronize()
                end_time = time.time()
                latencies.append((end_time - start_time) * 1000) # ms
            
            avg_latency = np.mean(latencies)
            std_latency = np.std(latencies)
            throughput = bs / (avg_latency / 1000)
            
            print(f"Batch Size {bs}: Avg Time {avg_latency:.2f} ms, Throughput {throughput:.2f} img/s")
            
            results.append({
                "batch_size": bs,
                "avg_latency_ms": avg_latency,
                "std_latency_ms": std_latency,
                "throughput_img_per_sec": throughput,
                "device": self.device,
                "model_load_time_ms": self.load_time_ms,
                "model_size_mb": self.model_size_mb,
                "gpu_memory_mb": self.gpu_memory_mb
            })
            
        return pd.DataFrame(results)

if __name__ == "__main__":
    profiler = CLIPProfiler()
    df = profiler.profile()
    df.to_csv("clip_profiling_results.csv", index=False)
    print("Results saved to clip_profiling_results.csv")
