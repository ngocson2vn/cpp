CUDA_DIR := /usr/local/cuda-13.1
NVCC := $(CUDA_DIR)/bin/nvcc
GENCODE_FLAGS := -gencode arch=compute_100a,code=sm_100a -gencode arch=compute_120a,code=sm_120a

LIB_DIRS := -L$(CUDA_DIR)/lib64

main: main.cu
	$(NVCC) $(GENCODE_FLAGS) $(LIB_DIRS) -o $@ main.cu -lnccl
