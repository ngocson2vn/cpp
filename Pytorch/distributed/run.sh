#!/bin/bash

export OMP_NUM_THREADS=1
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=9696
torchrun --nproc-per-node 4 --tee 3 broadcast.py
