export CUDA_VISIBLE_DEVICES=14,15
export LLAMA_MODEL_NAME=llama-3.1-8b
export LLAMA_SECRET_KEY=${LLAMA_MODEL_NAME}
export LLAMA_GPU_MEM_PERCENT=0.5
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --max-model-len 8192 \
  --gpu-memory-utilization ${LLAMA_GPU_MEM_PERCENT} \
  --served-model-name ${LLAMA_MODEL_NAME} \
  --tensor-parallel-size 2 \
  --api-key ${LLAMA_SECRET_KEY}
