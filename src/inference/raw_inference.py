from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import time

class RawInference:
    def __init__(self, model_name):
        self.model_name = model_name

        # Clear cache before starting
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        # Get initial memory
        initial_memory = torch.cuda.memory_allocated() / 1024**2  # Convert to MB

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16, device_map="auto")

        # Get memory after loading model
        loaded_memory = torch.cuda.memory_allocated() / 1024**2  # Convert to MB
        peak_memory = torch.cuda.max_memory_allocated() / 1024**2
        print(f"Model loaded. Initial memory: {initial_memory:.2f} MB, Loaded memory: {loaded_memory:.2f} MB, Peak memory: {peak_memory:.2f} MB")

    def generate(self, prompt):
        start = time.time()
        start_mem = torch.cuda.memory_allocated() / (1024 ** 2) 
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(**inputs, max_new_tokens=100)
        end = time.time()
        end_mem = torch.cuda.memory_allocated() / (1024 ** 2)
        peak_mem = torch.cuda.max_memory_allocated() / (1024 ** 2)
        memory_reserved = torch.cuda.memory_reserved() / (1024 ** 2)  # Get reserved memory in MB
        return {
            "generated_text": self.tokenizer.decode(outputs[0], skip_special_tokens=True), 
            "generation_time": end - start, 
            "memory_used": end_mem - start_mem, 
            "peak_memory": peak_mem, 
            "memory_reserved_mb": memory_reserved,
            "prompt_tokens": len(inputs.input_ids[0]),
            "generated_tokens": len(outputs[0]),
            }

    def get_vocab_size(self):
        return len(self.tokenizer)
    
    def get_context_length(self):
        return self.model.config.max_position_embeddings

if __name__ == "__main__":
    # Example usage      
    model_name = "meta-llama/Llama-3.2-1B-Instruct"
    inference = RawInference(model_name)
    prompt = "Write a short story about a cat?"
    result = inference.generate(prompt)
    print("Generated Text:", result["generated_text"])
    print("\nGeneration Details:")
    print("Generation Time:", result["generation_time"])
    print("Memory Used:", result["memory_used"])
    print("Peak Memory:", result["peak_memory"])
    print("Memory Reserved (MB):", result["memory_reserved_mb"])
    print("Prompt Tokens:", result["prompt_tokens"])
    print("Generated Tokens:", result["generated_tokens"])


