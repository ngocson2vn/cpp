#!/bin/bash

export CUDA_VISIBLE_DEVICES=14,15
export NCCL_DEBUG=INFO
NCCL_DEBUG_SUBSYS=INIT,P2P

echo "=========================================="
echo "NCCL_P2P_DISABLE=0"
echo "=========================================="
export NCCL_P2P_DISABLE=0
./main
echo

# echo "=========================================="
# echo "NCCL_P2P_DISABLE=1"
# echo "=========================================="
# export NCCL_P2P_DISABLE=1
# ./main
