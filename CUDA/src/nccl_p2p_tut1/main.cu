#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <nccl.h>
#include <vector>

// Standard error-checking macros for CUDA and NCCL
#define CUDACHECK(cmd)                                                         \
  do {                                                                         \
    cudaError_t e = cmd;                                                       \
    if (e != cudaSuccess) {                                                    \
      printf("Failed: Cuda error %s:%d '%s'\n", __FILE__, __LINE__,            \
             cudaGetErrorString(e));                                           \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

#define NCCLCHECK(cmd)                                                         \
  do {                                                                         \
    ncclResult_t r = cmd;                                                      \
    if (r != ncclSuccess) {                                                    \
      printf("Failed: NCCL error %s:%d '%s'\n", __FILE__, __LINE__,            \
             ncclGetErrorString(r));                                           \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  } while (0)

int main() {
  const int nDev = 2;
  int devs[nDev] = {0, 1};
  const size_t count = 1024 * 1024; // 1M floats (~4 MB)
  const size_t sizeBytes = count * sizeof(float);

  // 1. Initialize NCCL communicators for both GPUs in one process
  ncclComm_t comms[nDev];
  NCCLCHECK(ncclCommInitAll(comms, nDev, devs));

  // 2. Allocate GPU buffers and CUDA streams
  float *d_buff[nDev];
  cudaStream_t streams[nDev];

  for (int i = 0; i < nDev; ++i) {
    CUDACHECK(cudaSetDevice(devs[i]));
    CUDACHECK(cudaMalloc(&d_buff[i], sizeBytes));
    CUDACHECK(cudaStreamCreate(&streams[i]));
  }

  // 3. Initialize data on GPU 0 (fill with 42.0f) and zero out GPU 1
  std::vector<float> h_send(count, 42.0f);
  std::vector<float> h_recv(count, 0.0f);

  CUDACHECK(cudaSetDevice(0));
  CUDACHECK(
      cudaMemcpy(d_buff[0], h_send.data(), sizeBytes, cudaMemcpyHostToDevice));

  CUDACHECK(cudaSetDevice(1));
  CUDACHECK(cudaMemset(d_buff[1], 0, sizeBytes));

  // 4. Perform Point-to-Point transfer (GPU 0 -> GPU 1)
  // ncclGroupStart/End is REQUIRED when managing multiple GPUs from one thread
  // so that Send and Recv are launched together without deadlocking.
  NCCLCHECK(ncclGroupStart());
  NCCLCHECK(
      ncclSend(d_buff[0], count, ncclFloat, /*peer=*/1, comms[0], streams[0]));
  NCCLCHECK(
      ncclRecv(d_buff[1], count, ncclFloat, /*peer=*/0, comms[1], streams[1]));
  NCCLCHECK(ncclGroupEnd());

  // 5. Wait for both GPUs to finish
  for (int i = 0; i < nDev; ++i) {
    CUDACHECK(cudaSetDevice(devs[i]));
    CUDACHECK(cudaStreamSynchronize(streams[i]));
  }

  // 6. Verify data arrived on GPU 1
  CUDACHECK(cudaSetDevice(1));
  CUDACHECK(
      cudaMemcpy(h_recv.data(), d_buff[1], sizeBytes, cudaMemcpyDeviceToHost));

  printf("GPU 1 received h_recv[0] = %.1f (expected 42.0)\n", h_recv[0]);

  // 7. Clean up resources
  for (int i = 0; i < nDev; ++i) {
    CUDACHECK(cudaSetDevice(devs[i]));
    CUDACHECK(cudaFree(d_buff[i]));
    CUDACHECK(cudaStreamDestroy(streams[i]));
    NCCLCHECK(ncclCommDestroy(comms[i]));
  }

  return 0;
}