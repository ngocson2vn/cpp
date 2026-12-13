CUDA_DIR := /usr/local/cuda-13.1
NVCC := $(CUDA_DIR)/bin/nvcc
GENCODE_FLAGS := -gencode arch=compute_100a,code=sm_100a

paged_attention_gpu: paged_attention_gpu.cu
	$(NVCC) -g -O0 $(GENCODE_FLAGS) -o $@ paged_attention_gpu.cu
