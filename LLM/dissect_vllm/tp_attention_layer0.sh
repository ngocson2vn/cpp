#!/bin/bash

export NCCL_DEBUG=INFO
export CUDA_VISIBLE_DEVICES=14,15
export OMP_NUM_THREADS=1

torchrun --nproc-per-node 2 tp_attention_layer0.py \
  --weights custom_models/llama_3_1_8b --prompt "The capital of France is"

