# Prologue
Read more [Transformer_block.md](../../../LLM/Transformer_block.md)

**Setup:** T = 5 tokens ("The cat sat on the"), `d_model = 4096`, `32 query heads` and `8 key/value heads` (grouped-query attention), head dimension `d = 128`, MLP hidden size = 14,336.

Compute Q, K, and V:
```
# Tokens → hidden states
tokens  [The, ␣cat, ␣sat, ␣on, ␣the]
ids     [5]
E       [128256, 4096]   embedding table
x       [5, 4096]        E[ids]
x_norm  [5, 4096]        RMSNorm (weight [4096])

# Project to Q and K
W_q   [4096, 4096]
W_k   [1024, 4096]    8 heads × 128 (Group Query Attention)
Q = x_norm · W_qᵀ   → [5, 4096]
K = x_norm · W_kᵀ   → [5, 1024]

# Split into heads
Q  [5, 4096] → [5, 32, 128]
K  [5, 1024] → [5,  8, 128]

# Permute and repeat
Q  [5, 32, 128] → [32, 5, 128]
K  [5,  8, 128] → [ 8, 5, 128] -> repeat each row 4x -> [32, 5, 128] -> [32, 128, 5]

# Final Q and K
Q  [32, 5, 128]
K  [32, 128, 5]
```

<br/>

# Self-attention
**Formula**: $`O = \text{softmax}\bigg(\frac{Q \cdot K^T}{\sqrt{d}}\bigg) \cdot V`$

Self-attention takes Q, K, and V as input tensors and then performs only the following operations:

### 1. Attention scores
$`S = \frac{Q \cdot K^T}{\sqrt{d}}`$

For each query head:
```
S[h, i, j] = Q[i, h] · K[j, h//4] / sqrt(128)     # S [32, 5, 5]
```
Each of the 8 KV heads is shared by 4 query heads (32 / 8). Every query is scored against every key.

Here is each symbol, with its range in the 5-token example:

| Symbol | Meaning | Range / shape |
|---|---|---|
| `h` | Which **query head** | 0 … 31 |
| `i` | The **query position**: the position doing the looking | 0 … 4 |
| `j` | The **key position**: the position being looked at | 0 … 4 |
| `Q[i, h]` | Query vector of position *i* for head *h* | 128 numbers |
| `K[j, h//4]` | Key vector of position *j* from KV head *h//4* | 128 numbers |



**The result: one number per (head, looker, lookee)**

`S[h, i, j]` is a single scalar: how strongly position *i*, through head *h*, wants to read from position *j*. This is before masking and softmax. The full tensor holds 32 × 5 × 5 = 800 of these numbers.

A concrete entry is `S[6, 4, 1]`:
- head 6,
- the query comes from position 4 ("the"),
- the key comes from position 1 ("cat"),
- the KV head used is 6 // 4 = 1.

```
S[6, 4, 1] = Q[4, 6, :] · K[1, 1, :] / sqrt(128)
```

Two properties are worth noting:

- **Asymmetry.** `S[h, i, j]` is generally not equal to `S[h, j, i]`. One side uses a query and the other a key, and those come from different weight matrices (W_Q vs. W_K). "How much *the* wants *cat*" is a different question from "how much *cat* wants *the*". With the causal mask, `S[h, 1, 4]` gets set to −∞ anyway.
- **Matrix form.** For one head, the whole `[5, 5]` slice is a single matrix multiply, with rows indexed by *i* and columns by *j*:
  ```
  S[h] = Q[:, h, :] @ K[:, h//4, :].T      # [5, 128] @ [128, 5] → [5, 5]
  ```

**2. Causal mask**
`S[h, i, j] = −∞` wherever `j > i`:
```
            keys:  The  cat  sat  on   the
query The           ✓    ·    ·    ·    ·
query cat           ✓    ✓    ·    ·    ·
query sat           ✓    ✓    ✓    ·    ·
query on            ✓    ✓    ✓    ✓    ·
query the           ✓    ✓    ✓    ✓    ✓
```

**3. Softmax, row by row**
```
P = softmax(S, axis=-1)                            # [32, 5, 5]
```
NOTE: P means probabilities.

Row `i` becomes a set of weights over positions 0..i that sum to 1. For example, one head's row for "the" might come out as [0.05, 0.60, 0.15, 0.10, 0.10] (numbers made up for illustration). That head would be mostly "looking at" "cat".

**4. Weighted sum of values: the step where information moves**
```
V  [8, 5, 128] → repeat each row 4x -> [32, 5, 128]
```

Formula:
```
O[i, h] = Σⱼ P[h, i, j] · V[j, h//4]               # [5, 32, 128]

# V.shape = [5,  8, 128]
```
- `V[j, h//4]` is the 128-d vector for position j in KV head `h//4`
- For `Σⱼ A[h, i, j] · V[j, h//4]`, `j` runs from 0 to 4, so the sum has 5 terms. Each term is one scalar weight times one 128-d vector, and the result is one 128-d vector. Note that `A[h, i, j] = 0` for `j > i`.

Position `i` receives a blend of value vectors from earlier positions. **This is the only operation in the whole block that moves information between positions.**



# Llama-3.1-8B-Instruct
```bash
pip install -U huggingface_hub
hf auth login          # paste your token when prompted
hf auth whoami         # confirms which account is active

hf download meta-llama/Llama-3.1-8B-Instruct --exclude "original/*"
# The --exclude skips the original/ folder, which holds a second copy of the weights in Meta’s own format that you don’t need.

# The model's weights will be downloaded to `~/.cache/huggingface/hub/`
ls -l ~/.cache/huggingface/hub/
```

## Weight map
```bash
find ${HOME}/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659/model.safetensors.index.json
```

## The token embedding table 
It is `model.embed_tokens.weight`, stored in **`model-00001-of-00004.safetensors`**.

- **Shape and size:** `[128256, 4096]` in bf16, about 1.05 GB.
- **Output projection is a separate file:** Llama 3.1 8B doesn't tie its input and output embeddings, so the output projection `lm_head.weight` is its own tensor. It lives in `model-00004-of-00004.safetensors`, while `model.embed_tokens.weight` is in `model-00001-of-00004.safetensors`.
- **Meta's original checkpoint:** if you use the `original/` folder instead, the same table is `tok_embeddings.weight` inside `consolidated.00.pth`.
- **Token strings:** if you meant the vocabulary itself rather than the embedding weights, that's in `tokenizer.json`.

```bash
find ${HOME}/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659/model-00001-of-00004.safetensors
```

# paged_attention_gpu.cu
## Tiling logic
The kernel tiles in **two directions**. Those two lines set up the first one: how queries are split into tiles, one tile per thread block. Inside each tile, a loop then walks over keys one KV block at a time.

### 1. One thread block's job

One thread block handles **one sequence × one KV head × a run of consecutive query tokens**:

```
num_queries_per_kv = num_heads / num_kv_heads = 8 / 2 = 4
tokens_per_tile    = MAX_ROWS / num_queries_per_kv = 64 / 4 = 16
```

- `num_queries_per_kv`: 4 query heads share each KV head, so every token brings 4 rows to this block.
- `tokens_per_tile`: the block has 64 row slots, so 16 tokens fit.

This tile shape is chosen so that **every row needs the same K and V**: same sequence, same KV head. A K/V block loaded once is used by all 64 rows.

### 2. Cutting a sequence into tiles

`blockIdx.x` picks the tile:

```
tile_start      = blockIdx.x × 16
num_tile_tokens = min(16, query_len − tile_start)   ← the last tile can be partial
```

For step 1 (A = 40, B = 7, C = 23 new tokens), `max_query_len = 40`, so each sequence gets `ceil(40 / 16) = 3` tiles. The grid is 3 × 3 sequences × 2 KV heads = 18 blocks:

| blockIdx.x | A (40) | B (7) | C (23) |
|---|---|---|---|
| 0 | tokens 0–15 (64 rows) | tokens 0–6 (28 rows) | tokens 0–15 (64 rows) |
| 1 | tokens 16–31 (64 rows) | exits | tokens 16–22 (28 rows) |
| 2 | tokens 32–39 (32 rows) | exits | exits |

Partial tiles leave some rows unused (`row_pos = −1`). Tiles that start past the sequence's end exit immediately.

### 3. Second tiling: walking the keys

Inside a tile, keys are processed one KV block (16 keys) at a time. Each pass is a small matrix multiply out of shared memory:

```
Qs [64 rows × 64]  ·  Ks [16 keys × 64]ᵀ  →  Ps [64 × 16 scores]
```

How many blocks a tile visits depends on its **last** query, because of the causal mask:

```
num_keys      = context_len + tile_start + num_tile_tokens
num_kv_blocks = ceil(num_keys / 16)
```

For A's tiles (context_len = 0 in prefill):

```
                       key block 0   key block 1   key block 2
tile 0 (tok 0–15)      [  ◣  ]
tile 1 (tok 16–31)     [ ███ ]       [  ◣  ]
tile 2 (tok 32–39)     [ ███ ]       [ ███ ]       [ ◣ ]

███ = fully visible     ◣ = diagonal block, partly masked
```

Later tiles do more work, and blocks above the diagonal are never visited at all, which is where causal attention saves about half the compute. In decode, `context_len` is large and the single query sees the whole history, so its one tile walks every block.

**Why tile 0 (tok 0–15) cannot see full key block 0?**
Tile 0 loads all of key block 0, and every key in it is visible to at least one query. But the causal mask applies **per query**, and each query sees a different amount:

```
query 0   sees key 0                     (1 key)
query 1   sees keys 0–1                  (2 keys)
…
query 15  sees keys 0–15                 (all 16)
```

Laid out as the 16 × 16 score block (✓ = visible, · = masked to −∞), shown here for the first 4 queries and keys:

```
           key 0  key 1  key 2  key 3 …
query 0      ✓      ·      ·      ·
query 1      ✓      ✓      ·      ·
query 2      ✓      ✓      ✓      ·
query 3      ✓      ✓      ✓      ✓
…
```

Only the bottom row (query 15) sees the whole block. Above the diagonal, 120 of the 256 scores are masked, which is why it's labelled "diagonal, partly masked". In the kernel that's the check `key_pos <= row_pos[r]` in step b.

The "all visible" blocks are different. In tile 1, every query (16–31) comes after every key in block 0 (0–15), so no score there needs masking.

Here are two diagrams, one for each direction of tiling. First, how the grid splits queries into tiles, using step 1 (A = 40, B = 7, C = 23 new tokens):
<img src="./images/token_tiles.png">

Second, what each of A's tiles does inside: it walks the key blocks, and the causal mask decides how many it visits.
<img src="./images/kv_tiles.png">

Together, the first diagram decides which rows a thread block owns, and the second decides how much of the cache each block reads. In decode, `context_len` is large, so a single tile's row in the second diagram would be all coral up to one final diagonal block.

### 4. Why tile like this

- **Reuse:** each K/V block is loaded from the cache once per tile and shared by up to 64 rows. With one block per row, it would be loaded 64 times.
- **Fits in shared memory:** 64 rows is the most that fits in 48 KB with head size 64 (the 46,144 bytes from before).
- **Parallelism:** tiles from different sequences, KV heads and positions are independent, so they run on different processors at the same time.

