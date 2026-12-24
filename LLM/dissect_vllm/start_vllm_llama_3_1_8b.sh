export CUDA_VISIBLE_DEVICES=0,1,2,3
export LLAMA_MODEL_NAME=llama-3.1-8b
export LLAMA_SECRET_KEY=${LLAMA_MODEL_NAME}
export LLAMA_GPU_MEM_PERCENT=0.5
export HF_HUB_OFFLINE=1
export PYTHONPATH=$(pwd)
vllm serve custom_models/llama_3_1_8b \
  --model-class-overrides '{"SonyLlamaForCausalLM": "custom_models.llama_3_1_8b.llama:SonyLlamaForCausalLM"}' \
  --max-model-len 8192 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 2 \
  --gpu-memory-utilization ${LLAMA_GPU_MEM_PERCENT} \
  --served-model-name ${LLAMA_MODEL_NAME} \
  --api-key ${LLAMA_SECRET_KEY}


# Other options:
# --model-class-overrides '{"SonyLlamaForCausalLM": "custom_models.llama_3_1_8b.llama:SonyLlamaForCausalLM"}' \