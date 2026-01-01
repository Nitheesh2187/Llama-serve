#!/bin/bash

# Start Ollama server in the background
ollama serve &

sleep 5

# Pull and prepare the Meta-Llama model
ollama pull llama3.2:1b

echo "Ollama server started and llama3.2:1b is ready."

