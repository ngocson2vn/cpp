// paged_attention.cu
//
// GPU version of paged_attention.cpp: vLLM's paged KV cache on CUDA, for learning.
//
//   Build:  nvcc -O2 -std=c++17 -arch=sm_80 -o paged_attention paged_attention.cu
//           (use your GPU's arch, e.g. sm_86, sm_89, sm_90)
//   Run:    ./paged_attention
//
// What runs on the GPU, per layer, per scheduler step:
//   1. gemm_tiled               X[NUM_TOKENS, hidden] . W_qkv[hidden, (QUERY_HEADS+2*KV_HEADS)*HEAD_SIZE] -> QKV[NUM_TOKENS, ...]
//                               classic 16x16 shared-memory tiled GEMM (no tensor cores)
//   2. reshape_and_cache_kernel writes each token's new K/V into its slot
//                               (vLLM: csrc/cache_kernels.cu, reshape_and_cache_flash)
//   3. paged_attention_kernel   causal GQA attention that reads K/V through the
//                               block table, one KV block at a time, staged in shared
//                               memory, with an online softmax (FlashAttention-style)
//
// The host side (block pool, block tables, slot_mapping) is the same as the CPU
// version: the scheduler and the bookkeeping stay on the CPU in vLLM too.
//
// The "model" is synthetic: each layer gets a random W_qkv and each token a random
// hidden state, so the test isolates the projection, the cache and the attention.
// Every layer's GPU output is checked against a plain CPU implementation.

#include <cuda_runtime.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <random>
#include <string>
#include <vector>
#include <thread>
#include <chrono>

#define CUDA_CHECK(call)                                                         \
  do {                                                                           \
    cudaError_t err_ = (call);                                                   \
    if (err_ != cudaSuccess) {                                                   \
      std::fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(err_), \
                   __FILE__, __LINE__);                                          \
      std::exit(1);                                                              \
    }                                                                            \
  } while (0)

static int cdiv(int a, int b) { return (a + b - 1) / b; }

// Compile-time sizes the kernels are instantiated with.
constexpr int kHeadDim = 32;
constexpr int kBlockSize = 16;

// ------------------------------------------------------------------ config
struct Config {
  int num_layers = 4;
  int num_q_heads = 32;
  int num_kv_heads = 8;  // GQA_SIZE: 4 query heads share each KV head
  int head_dim = kHeadDim;
  int block_size = kBlockSize;
  int num_blocks = 8;   // size of the pool (fixed at startup)
  int max_model_len = 256;
  int d_model() const { return num_q_heads * head_dim; }
  int qkv_size() const { return (num_q_heads + 2 * num_kv_heads) * head_dim; }
  int max_blocks_per_req() const { return cdiv(max_model_len, block_size); }
};

// Offset of element (kv, block, offset, head, 0) inside one layer's cache tensor,
// laid out as [2][num_blocks][block_size][num_kv_heads][head_dim].
__host__ __device__ inline size_t kv_index(int kv, int block, int off, int head, int num_blocks,
                                           int block_size, int num_kv_heads, int head_dim) {
  return ((((size_t)kv * num_blocks + block) * block_size + off) * num_kv_heads + head) *
         head_dim;
}

__host__ __device__ inline int imin(int a, int b) { return a < b ? a : b; }

// ===================================================================== kernels

// ---------------------------------------------------------- 1. tiled GEMM
// C[M,N] = A[M,K] . B[K,N], all row-major. Each 16x16 thread block owns a
// 16x16 tile of C. It walks along K, loading a 16x16 tile of A and of B into
// shared memory, and every thread accumulates its own C element from them.
constexpr int TILE = 16;

__global__ void gemm_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
  __shared__ float As[TILE][TILE];
  __shared__ float Bs[TILE][TILE];
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;
  const int row = blockIdx.y * TILE + ty;
  const int col = blockIdx.x * TILE + tx;
  float acc = 0.f;

  for (int k0 = 0; k0 < K; k0 += TILE) {
    As[ty][tx] = (row < M && k0 + tx < K) ? A[(size_t)row * K + k0 + tx] : 0.f;
    Bs[ty][tx] = (k0 + ty < K && col < N) ? B[(size_t)(k0 + ty) * N + col] : 0.f;
    __syncthreads();
    for (int kk = 0; kk < TILE; ++kk) acc += As[ty][kk] * Bs[kk][tx];
    __syncthreads();
  }
  if (row < M && col < N) C[(size_t)row * N + col] = acc;
}

// ------------------------------------------------------ 2. cache write
// One thread block per token. key/value rows are [num_kv_heads * HEAD_SIZE]
// floats, `kv_stride` apart (they are column slices of the QKV buffer).
template <int HEAD_SIZE, int BLOCK_SIZE>
__global__ void reshape_and_cache_kernel(const float* key, const float* val, int kv_stride,
                                         const int64_t* slot_mapping, float* kv_cache_layer,
                                         int num_blocks, int num_kv_heads) {
  // Each thread block is responsible for 1 token's K and V pair
  const int t = blockIdx.x;

  // token index -> slot
  // A slot is physical location of a token in KV cache for every layer
  // A slot number encodes a physical block index and an offset in the block
  const int64_t slot = slot_mapping[t];
  if (slot < 0) return;  // padding token

  const int blk = (int)(slot / BLOCK_SIZE);
  const int off = (int)(slot % BLOCK_SIZE);
  const int row_size = num_kv_heads * HEAD_SIZE;  // one token's heads are contiguous
  float* k_dst = kv_cache_layer + kv_index(0, blk, off, 0, num_blocks, BLOCK_SIZE, num_kv_heads, HEAD_SIZE);
  float* v_dst = kv_cache_layer + kv_index(1, blk, off, 0, num_blocks, BLOCK_SIZE, num_kv_heads, HEAD_SIZE);
  for (int i = threadIdx.x; i < row_size; i += blockDim.x) {
    k_dst[i] = key[(size_t)t * kv_stride + i];
    v_dst[i] = val[(size_t)t * kv_stride + i];
  }
}

// ------------------------------------------------- 3. paged attention
// Names follow vLLM. Arguments use the FlashAttention backend's metadata names
// (vllm/v1/attention/backends/flash_attn.py); index variables follow vLLM's
// paged-attention CUDA kernel (seq_idx, kv_head_idx, GQA_SIZE, ...).
//
//   query_start_loc  [num_seqs + 1]  where each sequence's queries start
//                                    (FlashAttention: cu_seqlens_q)
//   seq_lens         [num_seqs]      keys per sequence; its queries are the last ones
//                                    (FlashAttention: seqused_k)
//   block_table      [num_seqs][max_num_blocks_per_seq]
//   max_query_len    most queries any one sequence has (FlashAttention: max_seqlen_q)
//   key_cache,       the two halves of one layer's kv_cache (kv_cache.unbind(0)),
//   val_cache      each [num_blocks][BLOCK_SIZE][num_kv_heads][HEAD_SIZE]
//
// The kernel knows nothing about requests or scheduler steps, only sequences.
//
// Grid: (query tiles of the longest sequence, num_seqs, num_kv_heads).
//   blockIdx.x = which tile of the sequence's queries
//   blockIdx.y = seq_idx
//   blockIdx.z = kv_head_idx
// Sequences shorter than the longest one get some tiles with no work; those
// thread blocks exit immediately (as FlashAttention's varlen kernels do).
//
// A tile holds tokens_per_tile = MAX_ROWS / GQA_SIZE query tokens of
// ONE sequence, for the query heads that share KV head kv_head_idx. That is up
// to MAX_ROWS query rows:
//     row <->  token (tile_start + row / GQA_SIZE),
//              head  (kv_head_idx * GQA_SIZE + row % GQA_SIZE)
// so each K/V block is loaded once and reused by every row (GQA_SIZE reuse).
//
// For each of the sequence's KV blocks, in logical order:
//   a. look up the physical block in the block table, stage its K and V in smem
//   b. S = Q . K^T * scale, with the causal mask          (small GEMM from smem)
//   c. online softmax per row: new max, rescale factor, P = exp(S - max)
//   d. O = O * rescale + P . V                            (small GEMM from smem)
// Finally O / l is written out.
constexpr int NUM_THREADS = 128;

// Maximum number of query heads that one CTA can handle.
// 
// Kernel grid = (num_token_tiles, num_sequences, num_kv_heads).
// One CTA handles 1 tile of tokens that belongs to the same sequence and shares the same kv head.
// One token has `num_q_heads // num_kv_heads` rows (query heads) that share the same kv head, 
// so `MAX_ROWS` is the maximum number of query heads that belong to 
// `cdiv(MAX_ROWS, num_q_heads // num_kv_heads)` different tokens.
constexpr int MAX_ROWS = 64;

#define REMARK_paged_attention_kernel

// NUM_TOKENS = num_actual_tokens + num_padding_tokens
// output: [NUM_TOKENS * QUERY_HEADS * HEAD_SIZE]
// output_stride = QUERY_HEADS * HEAD_SIZE
// query: query tensor for this batch of new tokens; 
//        key and value tensors were already copied to cache
// q_stride = (QUERY_HEADS + 2 * KV_HEADS) * HEAD_SIZE
template <int HEAD_SIZE, int BLOCK_SIZE>
__global__ void paged_attention_kernel(
    float* output, int output_stride,  // [NUM_TOKENS][output_stride]
    const float* query, int q_stride,  // [NUM_TOKENS][q_stride]; head h at column h*HEAD_SIZE
    const float* key_cache,            // [num_blocks][BLOCK_SIZE][num_kv_heads][HEAD_SIZE]
    const float* val_cache,            // same layout as key_cache
    int num_q_heads, int num_kv_heads, // num_q_heads = number of query heads
    const int* query_start_loc,        // [num_seqs + 1]
    const int* seq_lens,               // [num_seqs]
    const int* block_table,            // [num_seqs][max_num_blocks_per_seq]
    int max_num_blocks_per_seq, float scale) {
  __shared__ float Qs[MAX_ROWS][HEAD_SIZE];
  __shared__ float Os[MAX_ROWS][HEAD_SIZE];
  __shared__ float Ks[BLOCK_SIZE][HEAD_SIZE + 1];  // +1 avoids bank conflicts in step b
  __shared__ float Vs[BLOCK_SIZE][HEAD_SIZE];
  __shared__ float Ps[MAX_ROWS][BLOCK_SIZE];       // scores, then probabilities
  __shared__ float row_m[MAX_ROWS], row_l[MAX_ROWS], row_alpha[MAX_ROWS];
  __shared__ int row_pos[MAX_ROWS];                // query position, -1 = unused row

  const int tid = threadIdx.x, CTA_THREADS = blockDim.x;
  const int GQA_SIZE = num_q_heads / num_kv_heads;
  const int tokens_per_tile = MAX_ROWS / GQA_SIZE;
  const int QUERY_ROWS = tokens_per_tile * GQA_SIZE;

  // Which tile of tokens
  const int tile_idx = blockIdx.x;

  // This kernel may handle a batch of different sequences,
  // blockIdx.y identifies which sequence this CTA handles.
  const int seq_idx = blockIdx.y;

  // blockIdx.z identifies which kv head this CTA handles
  const int kv_head_idx = blockIdx.z;

  // query_start_loc is an array of cumulative sequence lengths.
  // For example, given a batch of 3 sequences with lengths 40, 7, 20,
  // query_start_loc starts with 0, then 40 + 0 = 40, then 7 + 40 = 47, finally 20 + 47 = 67
  // => query_start_loc = [0, 40, 47, 67]
  const int query_start = query_start_loc[seq_idx];
  const int query_len = query_start_loc[seq_idx + 1] - query_start;

  // Since one CTA handles `tokens_per_tile` tokens that belongs to the same sequence, 
  // we can derive the position of the first token of this tile from `tile_idx * tokens_per_tile`.
  // The value of `tile_start` is local to each sequence. 
  // tile_start = 0 means this tile starts at the first token in this sequence `seq_idx`.
  const int tile_start = tile_idx * tokens_per_tile;

  // For a batch of sequences, the number of tiles is cdiv(max_query_len, tokens_per_tile).
  // So there may exist some extra tiles that don't belong to a short query.
  // See README.md
  if (tile_start >= query_len) return;  // this sequence is shorter: no work (whole block exits)

  // seq_lens contains the latest length of each sequence.
  // For example, 
  //   step 1, n_computed_tokens =  0, n_new_tokens = 40 => seq_lens[0] = 40.
  //   step 2, n_computed_tokens = 40, n_new_tokens =  1 => seq_lens[0] = 40 + 1 = 41.
  const int seq_len = seq_lens[seq_idx];

  // For an ordinary prefill where the whole prompt is processed in one step. 
  // Nothing is cached before it, so seq_len == query_len and context_len = 0. 
  // Step 1 in the program is like that: req0 has 40 − 40 = 0.
  // 
  // Later query_len = 1, seq_len = 41, then context_len = 41 - 1 = 40
  // So `context_len` is the number of already computed tokens in this sequence
  const int context_len = seq_len - query_len;  // keys before the first query

  // The actual number of tokens that this tile contains
  // Given query_len = 40, tokens_per_tile = 16
  //   tile_start =  0, query_len - tile_start = 40 -> num_tile_tokens = 16
  //   tile_start = 16, query_len - tile_start = 24 -> num_tile_tokens = 16
  //   tile_start = 32, query_len - tile_start =  8 -> num_tile_tokens =  8
  const int num_tile_tokens = imin(tokens_per_tile, query_len - tile_start);

  // block_table includes physical blocks for all sequences.
  // Each sequence occupies `max_num_blocks_per_seq` slots of `block_table`.
  // block_table_row is the block table for this specific sequence.
  const int* block_table_row = block_table + (size_t)seq_idx * max_num_blocks_per_seq;

  // For a token, this is the number of elements that its K/V tensor spans
  const int kv_token_stride = num_kv_heads * HEAD_SIZE;  // one slot

  // One K or V block consists of `BLOCK_SIZE * kv_token_stride` elements
  const int kv_block_stride = BLOCK_SIZE * kv_token_stride;

  // Load the Q tile, clear the accumulator and per-row softmax state.
  // One CTA has CTA_THREADS and they share QUERY_ROWS * HEAD_SIZE works.
  for (int i = tid; i < QUERY_ROWS * HEAD_SIZE; i += CTA_THREADS) {
    // i represent the linear index of one element in this tile query tensor.
    const int row = i / HEAD_SIZE;
    const int   d = i % HEAD_SIZE;

    // One token contributes GQA_SIZE rows and tokens are consecutive,
    // Given GQA_SIZE = 4, then
    //   row 0-3 -> token 0
    //   row 4-7 -> token 1
    //   ...
    const int row_token_idx = row / GQA_SIZE;

    // For any token, its query head indices depend on `kv_head_idx`
    // Given GQA_SIZE = 4, then
    //   query_head_idx =   0..3 maps with kv_head_idx = 0
    //   query_head_idx =   4..7 maps with kv_head_idx = 1
    //   query_head_idx =  8..11 maps with kv_head_idx = 2
    //   query_head_idx = 12..14 maps with kv_head_idx = 3
    // 
    // query_head_idx = kv_head_idx * GQA_SIZE + 0 ... (GQA_SIZE - 1)
    // row % GQA_SIZE = 0 ... (GQA_SIZE - 1)
    const int query_head_idx = kv_head_idx * GQA_SIZE + row % GQA_SIZE;

    // query.shape = [num_tokens, q_stride], where num_tokens is total number of tokens in this batch of sequences
    // query_start: the start location of this sequence within this batch
    // tile_start: tile_idx * tokens_per_tile, which is the start location of this tile within this sequence
    // row_token_idx: is the token index within this tile
    auto batch_token_idx = (size_t)(query_start + tile_start + row_token_idx);
    auto elem_idx = batch_token_idx * q_stride + query_head_idx * HEAD_SIZE + d;

    // num_tile_tokens is the actual number of tokens in this tile.
    // For a sequence of 40 tokens, GQA_SIZE = 4, and QUERY_ROWS = 64:
    //   tile_idx = 0, num_tile_tokens = 16
    //   tile_idx = 1, num_tile_tokens = 16
    //   tile_idx = 2, num_tile_tokens = 8
    // 
    // For tile_idx = 2, rows 32 ~ 63:
    //   row_token_idx >= num_tile_tokens, then elements should be zero
    Qs[row][d] = row_token_idx < num_tile_tokens ? query[elem_idx] : 0.f;

    Os[row][d] = 0.f;
  }

  // QUERY_ROWS = 64
  // CTA_THREADS = 128
  // => Only threads 0..63 run this for loop
  for (int row = tid; row < QUERY_ROWS; row += CTA_THREADS) {
    const int row_token_idx = row / GQA_SIZE;

    // Compute the token position within this sequence for this row.
    // A group of 4 rows should have the same position.
    // Padding rows are assigned position -1.
    row_pos[row] = row_token_idx < num_tile_tokens ? context_len + tile_start + row_token_idx : -1;

    // Initialize the maximum score value for this row to -INFINITY
    row_m[row] = -INFINITY;

    // Initialize the sum of e^(s_j − m) to zero
    row_l[row] = 0.f;
  }

  __syncthreads();

  // The total number of tokens in this sequence
  const int num_keys = context_len + tile_start + num_tile_tokens;  // seen by the tile's last query

  // Each kv block has BLOCK_SIZE slots
  // This is the ceiling number of kv blocks
  const int num_kv_blocks = (num_keys + BLOCK_SIZE - 1) / BLOCK_SIZE;

  // Loop over num_kv_blocks
  // One logical_block maps with one physical block in KV cache of this Transformer layer
  for (int logical_block = 0; logical_block < num_kv_blocks; ++logical_block) {
    // a. logical block -> physical block, stage K and V for our KV head
    const int physical_block = block_table_row[logical_block];

    // One physical block contains consecutive KV_HEADS,
    // where each kv head has HEAD_SIZE elements
    const size_t block_base = (size_t)physical_block * kv_block_stride + kv_head_idx * HEAD_SIZE;

    // Load K and V from this physical block
    // Ks: [BLOCK_SIZE][HEAD_SIZE]
    // Vs: [BLOCK_SIZE][HEAD_SIZE]
    // NOTE: kv_token_stride = KV_HEADS * HEAD_SIZE
    for (int i = tid; i < BLOCK_SIZE * HEAD_SIZE; i += CTA_THREADS) {
      const int offset = i / HEAD_SIZE;
      const int d = i % HEAD_SIZE;
      Ks[offset][d] = key_cache[block_base + (size_t)offset * kv_token_stride + d];
      Vs[offset][d] = val_cache[block_base + (size_t)offset * kv_token_stride + d];
    }

    __syncthreads();

    // b. S = Q . K^T * scale; masked (future or unused) entries get -inf
    // Every query row multiplies with valid keys in this block to produce a score
    for (int i = tid; i < QUERY_ROWS * BLOCK_SIZE; i += CTA_THREADS) {
      // Query row
      const int row = i / BLOCK_SIZE;

      // Each offset corresponds to one token
      const int offset = i % BLOCK_SIZE;

      // Key position within this sequence
      const int key_pos = logical_block * BLOCK_SIZE + offset;

      // Initialize attention score
      float s = -INFINITY;

      // If this key is valid, compute attention score
      if (row_pos[row] >= 0 && key_pos <= row_pos[row]) {
        float acc = 0.f;
        for (int d = 0; d < HEAD_SIZE; ++d) {
          acc += Qs[row][d] * Ks[offset][d];
        }

        s = acc * scale;
      } else {
        // attention score is masked with -INFINITY
      }

      Ps[row][offset] = s;
    }

    __syncthreads();

    // 
    // By this point, Ps[QUERY_ROWS][BLOCK_SIZE] contains attention scores 
    // against all keys of this physical block
    // 

    // c. online softmax, one thread per row
    // NOTE: Ps[QUERY_ROWS][BLOCK_SIZE] will be updated to softmax's numerator values
    for (int row = tid; row < QUERY_ROWS; row += CTA_THREADS) {
      float m_new = row_m[row];
      for (int offset = 0; offset < BLOCK_SIZE; ++offset) {
        m_new = fmaxf(m_new, Ps[row][offset]);
      }

      // By this point, m_new is the maximum attention score seen so far

      float alpha = 1.f;
      float sum = 0.f;

      // NOTE: Ps[QUERY_ROWS][BLOCK_SIZE] will be re-used to store softmax's numerator values from now on.
      // 
      // If m_new is -INFINITY, it means all attention scores for this row is -INFINITY.
      // Then, we can conclude that this row is a padding row 
      // and we can directly set Ps[row][offset] to zero so that they will produce attention outputs 
      // as zero values
      if (m_new == -INFINITY) {
        for (int offset = 0; offset < BLOCK_SIZE; ++offset) {
          Ps[row][offset] = 0.f;
        }
      }

      // Compute softmax's numerator values
      else {
        alpha = expf(row_m[row] - m_new);  // 0 on the row's first block
        for (int offset = 0; offset < BLOCK_SIZE; ++offset) {
          const float p = expf(Ps[row][offset] - m_new);  // masked: exp(-inf) = 0
          Ps[row][offset] = p;
          sum += p;
        }
      }

      row_alpha[row] = alpha;

      // Update running sum
      row_l[row] = row_l[row] * alpha + sum;

      // Update the maximum attention score seen so far
      row_m[row] = m_new;
    }

    __syncthreads();

    // d. O = O * alpha + P . V
    // NOTE: O is zero for the first block
    // To deeply understand this formula, read paged_attention_kernel.md
    // 
    // Ps: [QUERY_ROWS][BLOCK_SIZE]
    // Vs:             [BLOCK_SIZE][HEAD_SIZE]
    // Os: [QUERY_ROWS][HEAD_SIZE]
    for (int i = tid; i < QUERY_ROWS * HEAD_SIZE; i += CTA_THREADS) {
      const int row = i / HEAD_SIZE;
      const int   d = i % HEAD_SIZE;
      float acc = Os[row][d] * row_alpha[row];
      for (int offset = 0; offset < BLOCK_SIZE; ++offset) {
        acc += Ps[row][offset] * Vs[offset][d];
      }

      Os[row][d] = acc;
    }

    __syncthreads();

    // Ks/Vs/Ps get overwritten by the next block
  } // for (int logical_block = 0; logical_block < num_kv_blocks; ++logical_block)


  // Normalize and write [token][head][d].
  for (int i = tid; i < QUERY_ROWS * HEAD_SIZE; i += CTA_THREADS) {
    const int row = i / HEAD_SIZE;
    const int d = i % HEAD_SIZE;

    // If row_pos[row] is negative, row_l[row] is zero. So we need to skip it
    if (row_pos[row] < 0) {
      continue;
    }

    const int row_token_idx = row / GQA_SIZE;
    const int query_head_idx = kv_head_idx * GQA_SIZE + row % GQA_SIZE;
    const auto batch_token_idx = (size_t)(query_start + tile_start + row_token_idx);

    // output_stride = QUERY_HEADS * HEAD_SIZE
    const int elem_idx = batch_token_idx * output_stride + query_head_idx * HEAD_SIZE + d;

    // output: [NUM_TOKENS * QUERY_HEADS * HEAD_SIZE]
    output[elem_idx] = Os[row][d] / row_l[row];
  }
}


// Host-side launcher. Splits the layer's kv_cache into key_cache and
// val_cache (vLLM: kv_cache.unbind(0)) and sizes the grid from max_query_len.
void paged_attention(float* output, int output_stride, const float* query, int q_stride,
                     const float* kv_cache, int num_blocks, int num_q_heads, int num_kv_heads,
                     const int* query_start_loc, const int* seq_lens, const int* block_table,
                     int max_num_blocks_per_seq, int num_seqs, int max_query_len, float scale) {
  const float* key_cache = kv_cache;
  const float* val_cache = kv_cache + (size_t)num_blocks * kBlockSize * num_kv_heads * kHeadDim;
  const int tokens_per_tile = MAX_ROWS / (num_q_heads / num_kv_heads);
  const dim3 grid(cdiv(max_query_len, tokens_per_tile), num_seqs, num_kv_heads);
  paged_attention_kernel<kHeadDim, kBlockSize><<<grid, NUM_THREADS>>>(
    output, output_stride, query, q_stride, key_cache, val_cache, 
    num_q_heads, num_kv_heads, query_start_loc, seq_lens, block_table, 
    max_num_blocks_per_seq, scale
  );
}

// ================================================================ host side

// --------------------------------------------------------- block pool
class BlockPool {
 public:
  explicit BlockPool(int n) {
    for (int i = 0; i < n; ++i) free_.push_back(i);
  }

  int num_free() const { return (int)free_.size(); }

  int allocate() {
    // What if free_ is empty?
    assert(!free_.empty() && "BlockPool::num_free() should be checked before calling this method.");

    auto block_id = free_.front();
    free_.pop_front();

    return block_id;
  }

  void release(int block_id) { free_.push_back(block_id); }

 private:
  // For keeping free block ids
  std::deque<int> free_;
};

// ------------------------------------------------------------ requests
struct Request {
  int id = 0;
  std::string name;
  int n_new_tokens = 0;
  int n_computed_tokens = 0;     // tokens whose K/V are already in the cache
  std::vector<int> block_table;  // logical block i -> physical block id
  Request(int i, std::string n) : id(i), name(std::move(n)) {}
};

class KVCacheManager {
 public:
  // BlockPool pool_ is initialized with num_blocks
  explicit KVCacheManager(const Config& c)
    : cfg_(c), pool_(c.num_blocks) {}


  bool allocate_blocks(Request& req) {
    // Total number of tokens
    const int total = req.n_computed_tokens + req.n_new_tokens;
    if (total > cfg_.max_model_len) return false;

    // The number of required blocks
    const int required_blocks = cdiv(total, cfg_.block_size) - (int)req.block_table.size();
    if (required_blocks > pool_.num_free()) return false;

    // If required_blocks > 0, allocate required_blocks from the BlockPool
    printf("  %s requires %d additional blocks\n", req.name.c_str(), required_blocks);
    for (int i = 0; i < required_blocks; ++i) {
      req.block_table.push_back(pool_.allocate());
    }

    return true;
  }

  void free(Request& req) {
    for (int b : req.block_table) pool_.release(b);
    req.block_table.clear();
  }

  int num_free_blocks() const { return pool_.num_free(); }

 private:
  Config cfg_;
  BlockPool pool_;
};

// ------------------------------------------------------ step metadata
struct Scheduled {
  Request* req;
};

struct AttnMetadata {
  int num_reqs = 0;
  int num_actual_tokens = 0;

  // num_actual_tokens + padded tokens
  int num_tokens = 0;

  int max_query_len = 0;              // longest request's new tokens this step

  // Since the `positions` vector below includes positions of tokens request-by-request.
  // This `query_start_loc` remembers the start location of each request.
  // Given a request index, we can derive its start location in the `positions` vector.
  std::vector<int> query_start_loc;   // [num_reqs + 1]

  std::vector<int> seq_lens;          // [num_reqs]
  std::vector<int> block_table;       // [num_reqs][max_blocks_per_req]
  std::vector<int> positions;         // [num_tokens]
  std::vector<int64_t> slot_mapping;  // [num_tokens], -1 = padding
};

AttnMetadata build_metadata(const std::vector<Scheduled>& batch, const Config& c, int pad_to) {
  AttnMetadata md;
  const int mbpr = c.max_blocks_per_req();
  md.num_reqs = (int)batch.size();

  // The GQA group size `num_q_heads / num_kv_heads`: how many query heads share each KV head.
  // A thread block handles one KV head, so each token brings `num_q_heads / num_kv_heads` rows to it.
  // md.tokens_per_tile = MAX_ROWS / (c.num_q_heads / c.num_kv_heads);

  md.query_start_loc.push_back(0);
  md.block_table.assign((size_t)md.num_reqs * mbpr, 0);

  for (int ridx = 0; ridx < md.num_reqs; ++ridx) {
    const Request& req = *batch[ridx].req;
    std::copy(req.block_table.begin(), req.block_table.end(),
              md.block_table.begin() + (size_t)ridx * mbpr);
    for (int i = 0; i < req.n_new_tokens; ++i) {
      const int pos = req.n_computed_tokens + i;
      md.positions.push_back(pos);
      auto block_id = (int64_t)req.block_table[pos / c.block_size];

      // Physical location of this token
      auto slot = block_id * c.block_size + pos % c.block_size;
      md.slot_mapping.push_back(slot);
    }

    md.max_query_len = std::max(md.max_query_len, req.n_new_tokens);
    md.query_start_loc.push_back((int)md.positions.size());
    md.seq_lens.push_back(req.n_computed_tokens + req.n_new_tokens);
  }

  md.num_actual_tokens = (int)md.positions.size();
  md.num_tokens = cdiv(md.num_actual_tokens, pad_to) * pad_to;
  md.positions.resize(md.num_tokens, 0);
  md.slot_mapping.resize(md.num_tokens, -1);

  return md;
}

// Grow-only device buffer.
template <typename T>
struct DevBuf {
  T* ptr = nullptr;
  size_t cap = 0;
  DevBuf() = default;
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  ~DevBuf() {
    if (ptr) cudaFree(ptr);
  }

  void alloc(size_t n) {
    if (n <= cap) return;
    if (ptr) CUDA_CHECK(cudaFree(ptr));
    CUDA_CHECK(cudaMalloc((void**)&ptr, n * sizeof(T)));
    cap = n;
  }

  void copy_h2d(const std::vector<T>& h) {
    if (!h.empty()) {
      alloc(h.size());
      CUDA_CHECK(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
  }

  void copy_d2h(std::vector<T>& h, size_t n) const {
    h.resize(n);
    CUDA_CHECK(cudaMemcpy(h.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

// ===================================================== test harness only

// Deterministic random hidden state for (request, position, layer).
static void make_hidden(int d_model, int req_id, int pos, int layer, float* x) {
  std::mt19937 rng((uint32_t)(req_id * 1000003u + pos * 9176u + layer * 131u + 7u));
  std::normal_distribution<float> nd(0.f, 1.f);
  for (int i = 0; i < d_model; ++i) x[i] = nd(rng);
}

// // Plain attention for one token and head over a contiguous history.
// static void naive_attention(const Config& c, const float* q, int kvh, const std::vector<float>& hk,
//                             const std::vector<float>& hv, int kv_len, float* out) {
//   const int HEAD_SIZE = c.head_dim, row = c.num_kv_heads * HEAD_SIZE;
//   const double scale = 1.0 / std::sqrt((double)HEAD_SIZE);
//   std::vector<double> s(kv_len);
//   double mx = -1e300, sum = 0.0;
//   for (int p = 0; p < kv_len; ++p) {
//     double dot = 0.0;
//     for (int d = 0; d < HEAD_SIZE; ++d) dot += (double)q[d] * hk[(size_t)p * row + kvh * HEAD_SIZE + d];
//     s[p] = dot * scale;
//     mx = std::max(mx, s[p]);
//   }
//   for (int p = 0; p < kv_len; ++p) sum += (s[p] = std::exp(s[p] - mx));
//   for (int d = 0; d < HEAD_SIZE; ++d) {
//     double offset = 0.0;
//     for (int p = 0; p < kv_len; ++p) offset += s[p] / sum * hv[(size_t)p * row + kvh * HEAD_SIZE + d];
//     out[d] = (float)o;
//   }
// }

struct Engine {
  Config cfg;
  KVCacheManager cache_mgr;
  std::vector<float*> d_kv;            // per-layer cache tensors, allocated once
  std::vector<float*> d_w;             // per-layer W_qkv [hidden][qkv_size]
  std::vector<std::vector<float>> w;   // host copy for the reference
  DevBuf<float> d_x, d_qkv, d_out;
  DevBuf<int> d_qsl, d_seq, d_bt, d_tile_req, d_tile_start;
  DevBuf<int64_t> d_slots;
  std::vector<std::vector<std::vector<float>>> ref_k, ref_v;  // [req][layer] history
  double worst_gemm = 0.0, worst_attn = 0.0;
  int step_no = 0;

  explicit Engine(const Config& c)
      : cfg(c), cache_mgr(c),
        ref_k(16, std::vector<std::vector<float>>(c.num_layers)),
        ref_v(16, std::vector<std::vector<float>>(c.num_layers)) {
    const size_t layer_numel =
        (size_t)2 * c.num_blocks * c.block_size * c.num_kv_heads * c.head_dim;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f / std::sqrt((float)c.d_model()));
    for (int l = 0; l < c.num_layers; ++l) {
      // Allocate per-layer KV cache tensor
      float* kv = nullptr;
      CUDA_CHECK(cudaMalloc((void**)&kv, layer_numel * sizeof(float)));
      CUDA_CHECK(cudaMemset(kv, 0, layer_numel * sizeof(float)));
      d_kv.push_back(kv);

      // 1 token -> Embedding lookup -> 1 vector of [MODEL_DIM] elements (x)
      // x = [MODEL_DIM]
      //
      // Weight tensor for Q
      // wq.shape = [MODEL_DIM, MODEL_DIM]
      // Q = x . wq
      // Q.shape = [1, MODEL_DIM]
      //
      // Weight tensor for K
      // wk.shape = [MODEL_DIM, KV_HEADS * HEAD_SIZE]
      // K = x . wk
      // K.shape = [1, KV_HEADS * HEAD_SIZE]
      //
      // Weight tensor for V
      // wv.shape = [MODEL_DIM, KV_HEADS * HEAD_SIZE]
      // V = x . wv
      // V.shape = [1, KV_HEADS * HEAD_SIZE]
      //
      // w = torch.cat(wq, wk, wv)
      // w.shape = [MODEL_DIM, MODEL_DIM + 2 * KV_HEADS * HEAD_SIZE]
      // 
      // CPU QKV weight with shape = [d_model, qkv_size]
      w.emplace_back((size_t)c.d_model() * c.qkv_size());

      // NOTE: w.back() is a std::vector<float>
      for (auto& f : w.back()) f = nd(rng);

      // GPU QKV weight
      float* dw = nullptr;
      CUDA_CHECK(cudaMalloc((void**)&dw, w.back().size() * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(dw, w.back().data(), w.back().size() * sizeof(float),
                            cudaMemcpyHostToDevice));
      d_w.push_back(dw);
    }
  }

  ~Engine() {
    for (float* p : d_kv) cudaFree(p);
    for (float* p : d_w) cudaFree(p);
  }

  // Every request in batch moves forward by its n_new_tokens tokens through all 4 layers. 
  // Here's its outline, then each part:
  bool step(const std::vector<Scheduled>& batch) {
    ++step_no;
    for (const auto& s : batch)
      if (!cache_mgr.allocate_blocks(*(s.req))) {
        std::printf("infer step %d: out of blocks for %s\n\n", step_no, s.req->name.c_str());
        return false;
      }

    // Metadata is built and uploaded once per step and shared by every layer.
    const AttnMetadata md = build_metadata(batch, cfg, /*pad_to=*/8);

    // Start location of each request in `md.positions` vector.
    d_qsl.copy_h2d(md.query_start_loc);

    // md.seq_lens is a vector of sequence lengths for this batch of requests. 
    // Each request contribute one sequence length
    d_seq.copy_h2d(md.seq_lens);

    // md.block_table is a vector of block ids
    // Each request contributes a range of block ids
    d_bt.copy_h2d(md.block_table);

    // md.slot_mapping is a vector of slot indices for this batch of requests.
    // Each request contributes `req.n_new_tokens` elements.
    // From a slot index, we can derive the start address of a K or V tensor for every Transformer layer.
    // `slot = block_id * block_size + offset`, where `offset` is local to the current block (offset = 0..15)
    // `offset = pos % block_size`, where `pos` is position of a token in a sequence.
    d_slots.copy_h2d(md.slot_mapping);

    // Total number of tokens (padded to multiple of 8) for this batch of requests
    const int NUM_TOKENS = md.num_tokens;

    // Model Dimension
    const int MODEL_DIM = cfg.d_model();

    // Total number of elements of 3 tensors Q, K, V.
    const int QKV_SIZE = cfg.qkv_size();

    // Q heads
    const int QUERY_HEADS = cfg.num_q_heads;

    // KV heads
    const int KV_HEADS = cfg.num_kv_heads;
    
    // Head Dimension
    const int HEAD_SIZE = cfg.head_dim;

    assert(QUERY_HEADS % KV_HEADS == 0 && "query heads should be divisible by kv heads");
    const int GQA_SIZE = QUERY_HEADS / KV_HEADS;

    // NOTE: MAX_ROWS is not required to be divisible by GQA_SIZE
    const int tiles_per_req = cdiv(md.max_query_len, MAX_ROWS / GQA_SIZE);

    // Why scaling is needed?
    // 
    // 1. Variance grows with dimension: Suppose query and key entries have mean 0 and variance 1. 
    // Summing \(d_{k}\) (head_dim) independent products gives a dot product with variance \(d_{k}\) 
    // and standard deviation \(\sqrt{d_{k}}\).
    // 
    // 2. Dividing by \(\sqrt{d_{k}}\) restores unit variance: Dividing by a constant c scales variance by 1/c². 
    // Setting \(c = \sqrt{d_k}\) brings the variance back to \(d_k / d_k = 1\).
    // 
    // 3. Softmax saturation and vanishing gradients: Without scaling, large head_dim values produce large raw scores. 
    // Softmax then turns into near-one-hot probabilities where gradients become tiny, slowing or stalling learning.
    const float scale = 1.f / std::sqrt((float)HEAD_SIZE);

    double step_gemm = 0.0, step_attn = 0.0;

    for (int layer = 0; layer < cfg.num_layers; ++layer) {
      // Input hidden states for this layer (padding rows stay 0).
      // x includes embedding vectors of all tokens of this batch of requests
      std::vector<float> x((size_t)NUM_TOKENS * MODEL_DIM, 0.f);

      // NOTE: `md.positions` contains positions of real tokens, not positions of padded tokens.
      for (int ridx = 0; ridx < md.num_reqs; ++ridx)
        for (int tidx = md.query_start_loc[ridx]; tidx < md.query_start_loc[ridx + 1]; ++tidx)
          make_hidden(MODEL_DIM, batch[ridx].req->id, md.positions[tidx], layer, &x[(size_t)tidx * MODEL_DIM]);

      d_x.copy_h2d(x);
      d_qkv.alloc((size_t)NUM_TOKENS * QKV_SIZE);
      d_out.alloc((size_t)NUM_TOKENS * QUERY_HEADS * HEAD_SIZE);

      // 1. QKV projection.
      const dim3 gemm_block(TILE, TILE);
      const dim3 gemm_grid(cdiv(QKV_SIZE, TILE), cdiv(NUM_TOKENS, TILE));

      // d_x.shape        = [NUM_TOKENS, MODEL_DIM]
      // d_w[layer].shape = [MODEL_DIM, (QUERY_HEADS + 2 * KV_HEADS) * HEAD_SIZE]
      // d_qkv.shape      = [NUM_TOKENS, (QUERY_HEADS + 2 * KV_HEADS) * HEAD_SIZE]
      gemm_tiled<<<gemm_grid, gemm_block>>>(d_x.ptr, d_w[layer], d_qkv.ptr, NUM_TOKENS, QKV_SIZE, MODEL_DIM);
      CUDA_CHECK(cudaGetLastError());

      // 2. Write K/V into the paged cache. K and V are column slices of QKV.
      // NOTE: d_qkv = [Q|K|V]
      const float* d_k = d_qkv.ptr + QUERY_HEADS * HEAD_SIZE;
      const float* d_v = d_qkv.ptr + (QUERY_HEADS + KV_HEADS) * HEAD_SIZE;
      reshape_and_cache_kernel<kHeadDim, kBlockSize><<<NUM_TOKENS, 128>>>(d_k, d_v, QKV_SIZE, d_slots.ptr, d_kv[layer], cfg.num_blocks, KV_HEADS);
      CUDA_CHECK(cudaGetLastError());

      // 3. Paged attention, reading Q from the first columns of QKV.
      #define REMARK_paged_attention
      paged_attention(/*output=*/d_out.ptr, QUERY_HEADS * HEAD_SIZE, /*query=*/d_qkv.ptr, QKV_SIZE,
                      /*kv_cache=*/d_kv[layer], cfg.num_blocks, QUERY_HEADS, KV_HEADS,
                      /*query_start_loc=*/d_qsl.ptr, /*seq_lens=*/d_seq.ptr,
                      /*block_table=*/d_bt.ptr, cfg.max_blocks_per_req(), md.num_reqs,
                      /*max_query_len=*/md.max_query_len, scale);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());

      // // ---- reference check on the CPU
      // std::vector<float> qkv, out;
      // d_qkv.copy_d2h(qkv, (size_t)NUM_TOKENS * QKV_SIZE);
      // d_out.copy_d2h(out, (size_t)NUM_TOKENS * QUERY_HEADS * HEAD_SIZE);

      // for (int ridx = 0; ridx < md.num_reqs; ++ridx) {
      //   const int id = batch[ridx].req->id;
      //   auto& hk = ref_k[id][layer];
      //   auto& hv = ref_v[id][layer];
      //   const int t_begin = md.query_start_loc[ridx], t_end = md.query_start_loc[ridx + 1];
      //   std::vector<float> ref_qkv((size_t)(t_end - t_begin) * QKV_SIZE);

      //   for (int t = t_begin; t < t_end; ++t) {  // reference projection
      //     float* row = &ref_qkv[(size_t)(t - t_begin) * QKV_SIZE];
      //     for (int n = 0; n < QKV_SIZE; ++n) {
      //       double acc = 0.0;
      //       for (int k = 0; k < MODEL_DIM; ++k) acc += (double)x[(size_t)t * MODEL_DIM + k] * w[layer][(size_t)k * QKV_SIZE + n];
      //       row[n] = (float)acc;
      //       step_gemm = std::max(step_gemm, (double)std::fabs(row[n] - qkv[(size_t)t * QKV_SIZE + n]));
      //     }
      //     hk.insert(hk.end(), row + QUERY_HEADS * HEAD_SIZE, row + (QUERY_HEADS + KV_HEADS) * HEAD_SIZE);
      //     hv.insert(hv.end(), row + (QUERY_HEADS + KV_HEADS) * HEAD_SIZE, row + QKV_SIZE);
      //   }
      //   for (int t = t_begin; t < t_end; ++t)  // reference attention
      //     for (int h = 0; h < QUERY_HEADS; ++h) {
      //       std::vector<float> ref(HEAD_SIZE);
      //       naive_attention(cfg, &ref_qkv[(size_t)(t - t_begin) * QKV_SIZE + h * HEAD_SIZE], h / (QUERY_HEADS / KV_HEADS), hk,
      //                       hv, md.positions[t] + 1, ref.data());
      //       for (int d = 0; d < HEAD_SIZE; ++d)
      //         step_attn = std::max(
      //             step_attn, (double)std::fabs(ref[d] - out[(size_t)t * QUERY_HEADS * HEAD_SIZE + h * HEAD_SIZE + d]));
      //     }
      // }
    }

    for (const auto& s : batch) s.req->n_computed_tokens += s.req->n_new_tokens;
    worst_gemm = std::max(worst_gemm, step_gemm);
    worst_attn = std::max(worst_attn, step_attn);

    std::printf("infer step %2d: %2d tokens (+%d pad), %2d attn tiles, free blocks %2d, "
                "max|err| qkv %.1e attn %.1e  [",
                step_no, md.num_actual_tokens, md.num_tokens - md.num_actual_tokens,
                tiles_per_req, cache_mgr.num_free_blocks(), step_gemm, step_attn);
    for (size_t i = 0; i < batch.size(); ++i)
      std::printf("%s%s:%d", i ? " " : "", batch[i].req->name.c_str(), batch[i].req->n_new_tokens);
    std::printf("]\n\n");

    return true;
  }

  void finish(Request& req) {
    cache_mgr.free(req);
    std::printf("  %s finished, blocks returned -> free blocks %d\n\n", req.name.c_str(),
                cache_mgr.num_free_blocks());
  }
};

static void print_table(const Request& req, int block_size) {
  std::printf("  %s block_table = [", req.name.c_str());
  for (size_t i = 0; i < req.block_table.size(); ++i)
    std::printf("%s%d", i ? ", " : "", req.block_table[i]);
  std::printf("]  (tokens %d)\n", req.n_computed_tokens);
  for (size_t i = 0; i < req.block_table.size(); ++i) {
    const int first = (int)i * block_size;
    const int last = std::min(req.n_computed_tokens, first + block_size) - 1;
    if (last < first) break;
    std::printf("    tokens %3d-%3d -> block %2d -> slots %3d-%3d\n", first, last,
                req.block_table[i], req.block_table[i] * block_size,
                req.block_table[i] * block_size + (last - first));
  }
}

int main() {
  Config cfg;
  if (cfg.num_q_heads % cfg.num_kv_heads != 0 ||
      cfg.num_q_heads / cfg.num_kv_heads > MAX_ROWS) {
    std::fprintf(stderr, "unsupported head configuration\n");
    return 1;
  }

  int dev = 0;
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("device: %s\n", prop.name);

  Engine eng(cfg);
  Request req0{0, "req0"}, req1{1, "req1"}, req2{2, "req2"}, req3{3, "req3"}, req4{4, "req4"};

  std::printf("pool: %d blocks x %d tokens, %d layers, %d q heads / %d kv heads, head_dim %d\n\n",
              cfg.num_blocks, cfg.block_size, cfg.num_layers, cfg.num_q_heads,
              cfg.num_kv_heads, cfg.head_dim);

  // 1) Three prompts prefilled together in one mixed batch.
  req0.n_new_tokens = 40;
  req1.n_new_tokens = 7;
  req2.n_new_tokens = 20;
  std::vector<Scheduled> batch0 = {{&req0}, {&req1}, {&req2}};
  eng.step(batch0);

  printf("batch0 block_table of requests:\n");
  print_table(req0, cfg.block_size);
  print_table(req1, cfg.block_size);
  print_table(req2, cfg.block_size);
  printf("\n");

  // 2) Decode: one token per request per step. req0 crosses into a 4th block at token 48.
  req0.n_new_tokens = 1;
  req1.n_new_tokens = 1;
  req2.n_new_tokens = 1;
  bool ok = true;
  while (ok) {
    ok = eng.step(batch0);
  }

  // 3) req0 finishes; its blocks go back to the pool.
  eng.finish(req0);

  // 4) req3 arrives with a 30-token prompt, prefilled in two chunks (16 + 14)
  //    alongside req1 and req2's decodes, then decodes.
  req1.n_new_tokens = 1;
  req2.n_new_tokens = 1;
  req3.n_new_tokens = 16;
  std::vector<Scheduled> batch1 = {{&req1}, {&req2}, {&req3}};
  eng.step(batch1);

  req3.n_new_tokens = 14;
  eng.step(batch1);

  req3.n_new_tokens = 1;

  printf("batch1 block_table of requests:\n");
  print_table(req1, cfg.block_size);
  print_table(req2, cfg.block_size);
  print_table(req3, cfg.block_size);
  printf("\n");

  ok = true;
  while (ok) {
    ok = eng.step(batch1);
  }

  printf("batch1 block_table of requests:\n");
  print_table(req1, cfg.block_size);
  print_table(req2, cfg.block_size);
  print_table(req3, cfg.block_size);

  // // 5) A prompt too large for the remaining pool is refused, not partially placed.
  // const int free_before = eng.cache_mgr.num_free_blocks();
  // const bool ok = eng.cache_mgr.allocate_blocks(req4, 200);
  // std::printf("\nE asks for 200 tokens (%d blocks), %d free -> %s\n", cdiv(200, cfg.block_size),
  //             free_before, ok ? "allocated" : "refused (scheduler would wait or preempt)");

  const bool pass = eng.worst_gemm < 1e-3 && eng.worst_attn < 1e-3;
  // std::printf("\nworst error vs. CPU: qkv %.2e, attention %.2e -> %s\n", eng.worst_gemm,
  //             eng.worst_attn, pass ? "PASS" : "FAIL");
  return pass ? 0 : 1;
}
