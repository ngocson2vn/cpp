#!/bin/bash

export CUDA_VISIBLE_DEVICES=14,15

export HF_HUB_OFFLINE=1
export CWD=$(pwd)

python build_worker_and_load.py \
  --tp 2 \
  --model models/llama_3_1_8b \
  --model-code models/llama_3_1_8b/llama.py
