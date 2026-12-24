I've written `tp_attention_layer0.py` in plain PyTorch and `torch.distributed`, without vLLM, so every split and every bit of communication is in code you can read. Each GPU reads only its own slice of the weights from your safetensors files. The script runs the embedding and layer 0's self-attention split the way vLLM splits them. Then rank 0 recomputes everything on one GPU with the full weights and compares.

```bash
pip install tokenizers   # Hugging Face's small tokenizer library, not transformers
CUDA_VISIBLE_DEVICES=14,15 torchrun --nproc-per-node 2 tp_attention_layer0.py \
    --weights ~/models/llama_3_1_8b/weights --prompt "The capital of France is"
```

**How I tested it.** I couldn't use your GPUs or the real weights, so I made a tiny synthetic Llama with the same file layout, Llama 3.1's RoPE settings and grouped-query attention (GQA). On it:
- The script ran correctly with 2 and 4 processes on CPU, in both bfloat16 and float32.
- Its math matched Hugging Face's own Llama code to 7.6e-6 in float32.
- Its RoPE frequencies, including Llama 3.1's scaling, were identical.

## The idea the output walks through

Tensor parallelism pairs two ways of splitting a matrix multiply, so that communication happens only once per pair:

- **Column-parallel (step 6, q/k/v).** Each GPU holds some rows of `W_q`, `W_k` and `W_v`, which means some output columns. Every GPU already has the full input, so each one computes complete values for its own 16 query heads and 4 KV heads, with no communication.
- **Work that stays local (steps 7–8).** RoPE and attention work one head at a time, so they need nothing from the other GPU. This is why vLLM splits KV heads in step with query heads: query head *h* reads KV head *h* // 4. GPU 0's query heads 0–15 need exactly KV heads 0–3, which GPU 0 holds. GPU 1's query heads 16–31 need KV heads 4–7.
- **Row-parallel (step 9, `o_proj`).** Each GPU now has the attention output for only its heads, which is half of `o_proj`'s input. Multiplying that by its half of `W_o`'s columns gives a correct-shaped (T, 4096) result, but it's only a partial sum. The output prints both partials and shows that adding them gives the true result. That addition is all-reduce #2.

The embedding (step 4) is split by vocabulary. Each GPU looks up only the tokens in its half of the vocabulary and writes zeros for the rest, so all-reduce #1 assembles the full embeddings. The output shows which GPU owned which token.

With the real model, expect these per-GPU pieces:
- embedding shard (64128, 4096), about 501 MiB
- merged q/k/v shard (3072, 4096): 2048 q rows, 512 k rows and 512 v rows
- `o_proj` shard (4096, 2048)
- KV cache of 2,048 bytes per token for this layer, half of the 4,096 the full model would need

## Reading the final check

Everything up to the attention output should say **identical**, because those steps involve no communication. Only `o_proj` and the residual should differ slightly. In bfloat16, each GPU rounds its partial sum before the all-reduce adds the two, while a single GPU rounds once at the end. On my test, the largest difference was exactly one bfloat16 step. With `--dtype float32` the differences shrink to about 1e-5, which shows they're rounding and not a logic error.

The last section counts the bytes moved: two all-reduces of T × 4096 × 2 bytes each. In the real model, each layer's MLP adds one more all-reduce of the same size. That's the cost that the PCIe link between your two GPUs has to carry.

---

<br/>

```
I found the following classes in llama.py:
MergedColumnParallelLinear
QKVParallelLinear
RowParallelLinear
ParallelLMHead
VocabParallelEmbedding

Are these classes responsible for handling parallel logics as in tp_attention_layer0.py?
```

Yes. Those five classes contain the parallel logic that `tp_attention_layer0.py` writes out by hand: which slice of a weight each GPU keeps, what each GPU computes, and when the GPUs communicate. I checked each one in the vLLM 0.35 source. Here's how they line up with the script's steps and with Llama's layers:

| vLLM class | Used in `llama.py` for | Script step | What its `forward` does | Communication |
|---|---|---|---|---|
| `VocabParallelEmbedding` | `embed_tokens` | 4 | Looks up only the token IDs in this GPU's vocabulary range and fills the other rows with zeros | all-reduce |
| `QKVParallelLinear` | `self_attn.qkv_proj` | 6 | One matmul with this GPU's merged rows of `W_q`, `W_k` and `W_v` | none |
| `RowParallelLinear` | `self_attn.o_proj` and `mlp.down_proj` | 9 | Matmul with this GPU's columns, producing a partial sum | all-reduce |
| `MergedColumnParallelLinear` | `mlp.gate_up_proj` | the MLP, not in the script | Like `QKVParallelLinear`, with `gate_proj` and `up_proj` merged | none |
| `ParallelLMHead` | `lm_head` | not in the script | Holds this GPU's vocabulary rows; a separate logits processor uses them | all-gather |

## The code matches the script almost line for line

`RowParallelLinear.forward` in `vllm/model_executor/layers/linear.py`, shortened:

```python
input_parallel = input_                    # input_is_parallel=True: already split by head
bias_ = None if self.tp_rank > 0 else self.bias   # add a bias only once, on rank 0
output_parallel = self.quant_method.apply(self, input_parallel, bias=bias_)
if self.reduce_results and self.tp_size > 1:
    output = tensor_model_parallel_all_reduce(output_parallel)   # = script's all-reduce #2
```

The column-parallel classes (`QKVParallelLinear`, `MergedColumnParallelLinear`) share their parent class's `forward`. They only all-gather when `gather_output=True`, and Llama sets it to False. So their split output flows straight into the next layer, which is the "no communication" part of steps 6–8.

`VocabParallelEmbedding.forward` (in `vocab_parallel_embedding.py`) does step 4. It masks the IDs that belong to other GPUs, looks up the rest, applies `masked_fill_(mask, 0)`, and then all-reduces. vLLM can also do the mask and lookup in one fused CUDA kernel (`ops.vocab_parallel_embedding`).

Two flags make the column-then-row pairing explicit:
- `gather_output=False` on the column-parallel side
- `input_is_parallel=True` on the row-parallel side

Together they mean the split activations are never reassembled between the two matmuls. The only communication is the single all-reduce at the end.

## Parallel work that isn't in these classes

- **Splitting the heads.** `LlamaAttention.__init__` divides the head counts by the TP size: `self.num_heads = 32 // 2` and `self.num_kv_heads = max(1, 8 // 2)`. If there are fewer KV heads than GPUs, each KV head is copied to several GPUs instead of split. Its `forward` is the script's steps 6–9 in miniature:
  ```python
  qkv, _ = self.qkv_proj(hidden_states)
  q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
  q, k = self.rotary_emb(positions, q, k)
  attn_output = self.attn(q, k, v)        # only this GPU's 16 + 4 heads
  output, _ = self.o_proj(attn_output)    # RowParallelLinear: all-reduce inside
  ```
- **RoPE, attention, RMSNorm and SiLU** are ordinary layers, because they work one head or one element at a time on data each GPU already has. The attention layer just gets the smaller head counts.
- **The actual communication.** `tensor_model_parallel_all_reduce` calls `get_tp_group().all_reduce`, which reaches the `CudaCommunicator` we looked at earlier. That's where vLLM chooses between its custom all-reduce, NCCL and the other methods, so the `SymmMemCommunicator` warning came from underneath these layer classes.
- **The logits.** `ParallelLMHead.forward` deliberately raises an error. Instead, the `LogitsProcessor` multiplies the hidden states by the head's weight to get each GPU's half of the vocabulary logits, (T, 64128). Then it all-gathers them so every GPU has all 128,256 logits before sampling. On NVIDIA GPUs, vLLM uses all-gather here rather than gathering only to rank 0.

## Two differences from the script

- **Weight loading.** Each class also has a `weight_loader` that cuts out this GPU's rows or columns. That's the same job as the script's `get_slice` calls, but vLLM reads each full tensor and then slices it, while the script reads only its slice from disk.
- **Vocabulary padding.** `VocabParallelEmbedding` pads the vocabulary to a multiple of 64 before splitting it, and it supports extra tokens added by LoRA adapters. For Llama's 128,256 tokens the padding happens to be zero, so the slices match the script exactly.

One last note on vLLM 0.35's default Transformers backend: the code that swaps in vLLM's layers inserts these same classes into Hugging Face's model. So whichever path you use, the parallel logic lives in these classes.


---

<br/>

# Attention Output Projection
```python
out = attn @ wo.T
```
PyTorch stores a linear layer's weight as `(output size, input size)`. In this case, `output size == input size` coincidently.

We transpose because the weight and the data are stored in different orientations. The weight is stored for the textbook formula, where the input is a **column**, but PyTorch keeps each token as a **row**.

**Step 1: the textbook formula, one token**

The usual formula is `y = W x`. Take 3 inputs and 2 outputs:

```
        in0 in1 in2
out0  [  1   0   2 ]     [1]     [1·1 + 0·2 + 2·3]     [ 7]
out1  [  0   1   3 ]  @  [2]  =  [0·1 + 1·2 + 3·3]  =  [11]
                         [3]
      W: (2, 3)         x: (3, 1)                      y: (2, 1)
```

Each **row** of `W` holds the weights for one output, and each **column** belongs to one input. That is why the shape is `(output size, input size)`.

**Step 2: real data has tokens as rows**

In PyTorch, several tokens are stacked as rows, so `X` has shape `(T, input size)`:

```
X = [1  2  3]   token 0
    [4  5  6]   token 1       shape (2, 3)
```

Matrix multiplication takes each **row of the left** matrix with each **column of the right** matrix. The tokens are already rows on the left. For a token to meet one output's weights, those weights must be a column on the right, but in `W` they are a row. Transposing fixes that:

```
              out0 out1
W.T =   in0  [  1    0 ]
        in1  [  0    1 ]
        in2  [  2    3 ]      shape (3, 2)

X @ W.T = [ 7  11]   token 0  (same as step 1)
          [16  23]   token 1
```

In shapes, the two input sizes must be next to each other:

```
(T, in) @ (in, out) -> (T, out)     works: X @ W.T
(T, in) @ (out, in)                 inner sizes don't match: X @ W
```

**Step 3: your script**

```
attn:   (6, 2048)      6 tokens, this rank's 2048 input values
wo:     (4096, 2048)   (output, input)
wo.T:   (2048, 4096)   (input, output)

attn @ wo.T:  (6, 2048) @ (2048, 4096) -> (6, 4096)
```

Without `.T`, it would be `(6, 2048) @ (4096, 2048)`, which is an error.

**A trap with square weights**

The full `o_proj.weight` is `(4096, 4096)`, so on one GPU `attn @ Wo` without `.T` runs **without an error but gives wrong numbers**. The shapes can't warn you, so you need to remember which dimension is the input.

<br/>

**Why `all_reduce_sum(out, "o_proj output (row-parallel)")` gives the right answer**

A matrix multiplication can be split along its input dimension and added up afterwards:

```
[a0 | a1] @ [W0 | W1]^T  =  a0 @ W0^T  +  a1 @ W1^T
                            └ rank 0 ┘    └ rank 1 ┘
```

Each rank computes one term, and all-reduce #2 does the `+`. A small example with 4 inputs and 2 outputs:

```
attn = [1, 2 | 3, 4]        W_o = [[1, 0 | 2, 0],
                                   [0, 1 | 0, 3]]

rank 0: [1, 2] with the left columns   -> [1,  2]
rank 1: [3, 4] with the right columns  -> [6, 12]
sum                                    -> [7, 14]   same as the full multiplication
```

<br/>

# Row Parallel and Column Parallel
The same split looks like a "row" split or a "column" split depending on which way round you write the weight matrix.

Nothing changes in the math; only the label depends on how the weight is written down.

**Step 1: there are two ways to write the same layer**

| | Formula | Weight shape | Who writes it this way |
|---|---|---|---|
| PyTorch code | `Y = X @ W.T` | `W` is `(output, input)` | your script, `nn.Linear`, the safetensors file |
| The paper | `Y = X A` | `A` is `(input, output)` | Megatron-LM, the paper that named these splits |

`A` is just `W.T`. The paper writes the weight already transposed, so its formula needs no `.T`.

**Step 2: transposing swaps rows and columns**

Here is a tiny layer with 3 inputs and 2 outputs, written both ways:

```
W (PyTorch, stored on disk)       A = W.T (paper)

         in0  in1  in2                    out0  out1
out0  [   a    b    c  ]          in0  [   a     d  ]
out1  [   d    e    f  ]          in1  [   b     e  ]
                                  in2  [   c     f  ]
```

They hold the same six numbers. Look at the weights for input `in0`, which are `a` and `d`:

- in `W` they form a **column**
- in `A` they form a **row**

So "the weights for some inputs" are columns in `W` and rows in `A`.

**Step 3: apply it to `o_proj`**

For `o_proj`, each rank keeps the weights for **its own inputs** (its heads' outputs):

- The paper looks at `A`, where inputs are rows, so it says **split by rows**. That gives the name *row-parallel*.
- Your script reads `W` from disk, where inputs are columns, so the code says `cols=...`.

Both describe the same numbers going to the same rank.

**Step 4: q/k/v is the mirror image**

For q/k/v, each rank keeps the weights for **its own outputs** (its heads):

- In `A`, outputs are columns, so the name is *column-parallel*.
- In `W`, outputs are rows, so the code says `rows=...`.

**Everything side by side**

| Layer | Each rank keeps | Code reads (`W`) | Paper splits (`A`) | Name |
|---|---|---|---|---|
| q/k/v | some **outputs** | rows | columns | column-parallel |
| `o_proj` | some **inputs** | columns | rows | row-parallel |

This mismatch is already in your script's header, which says "output rows (column-parallel)" for step 6 and "input columns (row-parallel)" for step 9.

**An easier way to remember it**

Don't worry about rows and columns at all. Ask whether the layer is split by **outputs** or by **inputs**:

- **Split by outputs (column-parallel):** each rank computes some complete output values, so no communication is needed.
- **Split by inputs (row-parallel):** each rank computes a partial sum for every output, so an all-reduce adds them up.

vLLM's classes are named `ColumnParallelLinear` and `RowParallelLinear` after the paper, even though vLLM stores weights the PyTorch way, `(output, input)`. So when you read vLLM code, expect the same flip: in `RowParallelLinear` the weight is split along its input dimension, which is dimension 1, the columns.