import requests
import time

class OllamaInference:
    def __init__(self, model_name, host="http://localhost:11434"):
        self.model_name = model_name
        self.host = host

    def generate(self, prompt, max_new_tokens=100):
        url = f"{self.host}/api/generate"
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "options": {
                "num_predict": max_new_tokens
            }
        }
        start = time.time()
        response = requests.post(url, json=payload, stream=True)
        generated_text = ""
        prompt_tokens = 0
        generated_tokens = 0

        # Ollama streams responses line by line (JSON per line)
        for line in response.iter_lines():
            if line:
                data = line.decode("utf-8")
                if '"response":' in data:
                    # Extract the generated text chunk
                    import json
                    chunk = json.loads(data)
                    generated_text += chunk.get("response", "")
                    prompt_tokens = chunk.get("prompt_eval_count", prompt_tokens)
                    generated_tokens = chunk.get("eval_count", generated_tokens)
        end = time.time()
        return {
            "generated_text": generated_text.strip(),
            "generation_time": end - start,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens
        }

if __name__ == "__main__":
    model_name = "llama3.2:1b"
    inference = OllamaInference(model_name)
    prompt = "Write a short story about a cat?"
    result = inference.generate(prompt)
    print("Generated Text:", result["generated_text"])
    print("\nGeneration Details:")
    print("Generation Time:", result["generation_time"])
    print("Prompt Tokens:", result["prompt_tokens"])
    print("Generated Tokens:", result["generated_tokens"])