from vllm import LLM, SamplingParams
import torch
import time
import os
os.environ['VLLM_LOGGING_LEVEL'] = 'ERROR'

class VLLMOfflineInference:
    def __init__(self, model_name):
        self.model_name = model_name

        self.llm = LLM(
            model=model_name,
            max_model_len=1024,
            dtype="float16",
            max_num_batched_tokens=512,
            max_num_seqs=32,
            gpu_memory_utilization=0.7,
        )

    def generate(self, prompt):
        # Force GPU synchronization before timing
        torch.cuda.synchronize()
        start = time.time()
        outputs = self.llm.generate([prompt], SamplingParams(temperature=0.8, top_p=0.95, max_tokens=256))
        # Force GPU synchronization after generation
        torch.cuda.synchronize()
        end = time.time()
        return {
            "generated_text": outputs[0].outputs[0].text,
            "generation_time": end - start,
            "prompt_tokens": len(outputs[0].prompt_token_ids),
            "generated_tokens": len(outputs[0].outputs[0].token_ids),
        }
    def get_vocab_size(self):
        return len(self.llm.tokenizer)
    
    def get_context_length(self):
        return self.llm.model.config.max_position_embeddings
    
if __name__ == "__main__":
    # Example usage   
    model_name = "meta-llama/Llama-3.2-1B-Instruct"
    inference = VLLMOfflineInference(model_name)
    prompt = "Write a short story about a cat?"
    result = inference.generate(prompt)
    print("Generated Text:", result["generated_text"])
    print("\nGeneration Details:")
    print("Generation Time:", result["generation_time"])
    print("Prompt Tokens:", result["prompt_tokens"])
    print("Generated Tokens:", result["generated_tokens"])   