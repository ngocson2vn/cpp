#include <common/common.h>
#include <cfloat>

#include <cuda_runtime.h>

// Softmax formula:
// softmax(x) = exp(x - max) / sum(exp(x - max))
__global__ void softmaxKernel(float* data,
                              const uint32_t M,
                              const uint32_t N,
                              const uint32_t dim,
                              const uint32_t NUM_WARPS) {
  // Shared Memory
  extern __shared__ char globalSmem[];
  float* maxVals = reinterpret_cast<float*>(globalSmem);
  float* sumVals = maxVals + NUM_WARPS;

  // Each CTA will process one row/col
  const uint32_t NUM_WORKS = (dim == 0 ? N : M);
  const uint32_t NUM_ITEMS = (dim == 0 ? M : N);
  uint32_t blkIdx = blockIdx.x;
  uint32_t stride = (dim == 0 ? N : 1);

  while (blkIdx < NUM_WORKS) {
    float* ctaData = data + blkIdx * (dim == 0 ? 1 : N);
    
    uint32_t idx = threadIdx.x;

    // Each thread may process more than one element
    float m = -FLT_MAX;
    float s = 0;
    while (idx < NUM_ITEMS) {
      float x = ctaData[idx * stride];
      float newM = max(m, x);
      s = s * exp(m - newM) + exp(x - newM);
      m = newM;

      idx += blockDim.x;
    }

    // Each thread has (m, s)
    // Reduce (m, s) at warp level
    for (uint32_t laneMask = 16; laneMask > 0; laneMask >>= 1) {
      float otherM = __shfl_xor_sync(0xFFFFFFFF, m, laneMask);
      float otherS = __shfl_xor_sync(0xFFFFFFFF, s, laneMask);
      float newM = max(m, otherM);
      s = s * exp(m - newM) + otherS * exp(otherM - newM);
      m = newM;
    }



    blkIdx += gridDim.x;
  }
  
}

HVec<float> gpuSoftmax(const HVec<float>& hInp, const uint32_t M, const uint32_t N) {

}