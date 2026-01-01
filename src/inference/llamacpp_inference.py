import time
from llama_cpp import Llama

class LlamaCppInference:
    def __init__(self, model_path):
        # model_path: path to the GGUF or compatible model file
        self.model = Llama(
            model_path=model_path,
            n_ctx = 2048,
            n_gpu_layers = -1,
            verbose=True,
            )

    def generate(self, prompt, max_new_tokens=100):
        start = time.time()
        output = self.model(
            prompt,
            max_tokens=max_new_tokens,
            echo=False,
            stream=False,
        )
        end = time.time()
        generated_text = output["choices"][0]["text"]
        prompt_tokens = output["usage"]["prompt_tokens"]
        generated_tokens = output["usage"]["completion_tokens"]
        return {
            "generated_text": generated_text.strip(),
            "generation_time": end - start,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
        }

if __name__ == "__main__":
    model_path = "weights/Llama-3.2-1B-Instruct-f16.gguf"  # Update this path to your GGUF model
    inference = LlamaCppInference(model_path)
    prompt = "Write a short story about a cat?"
    result = inference.generate(prompt)
    print("Generated Text:", result["generated_text"])
    print("\nGeneration Details:")
    print("Generation Time:", result["generation_time"])
    print("Prompt Tokens:", result["prompt_tokens"])
    print("Generated Tokens:", result["generated_tokens"])