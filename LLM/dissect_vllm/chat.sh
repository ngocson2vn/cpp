
#!/bin/bash

export LLAMA_MODEL_NAME=llama-3.1-8b
export LLAMA_SECRET_KEY=${LLAMA_MODEL_NAME}

vllm chat --api-key ${LLAMA_SECRET_KEY} --system-prompt "You are a concise assistant."