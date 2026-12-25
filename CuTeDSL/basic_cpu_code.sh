#!/bin/bash

export CUTE_DSL_CACHE_DIR=./cutedsl_cache
mkdir -p ${CUTE_DSL_CACHE_DIR}

python basic_cpu_code.py
