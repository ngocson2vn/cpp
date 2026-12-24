#!/bin/bash

export NCCL_DEBUG=INFO
python pp_initialize.py --pp 2 --tp 2
