#!/bin/bash

export CUTE_DSL_CACHE_DIR=./cutedsl_cache
mkdir -p ${CUTE_DSL_CACHE_DIR}

python cutedsl_layout.py
