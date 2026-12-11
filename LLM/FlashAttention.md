# FlashAttention
FlashAttention fuses the following operations and never writes the full score matrix to GPU memory, and it does each step tile by tile:

1. **Attention scores:** for a tile of queries and a tile of keys held in fast on-chip SRAM, it computes `S = Q·Kᵀ` with the `1/√d` scale applied.
2. **Causal mask:** applied in place. Tiles entirely above the diagonal are **skipped**, which saves about half the work. Only tiles on the diagonal need per-element masking (masked scores are set to −∞).
3. **Softmax:** done as an **online softmax**. It keeps a running row max and running sum, and when a new tile raises the max it rescales what it has accumulated so far. The final result is exactly the same as an ordinary softmax.
4. **Weighted sum of values:** each tile's probabilities are multiplied by that tile's V block and added to an output accumulator. One division by the running sum at the end gives the final output.

It doesn't do anything outside that core: the Q/K/V projections, RoPE (some variants can fuse it), the output projection, norms and the MLP all stay as separate ops.

In a nutshell, FA fuses matmul -> softmax -> matmul ops.


## Can the weighted sum of values be implemented as matmul ops?
Yes. It's exactly a matrix multiply:

```
O = P · V
[seq_q × seq_k] · [seq_k × d]  →  [seq_q × d]
```

Each output row is a weighted sum of the V rows, with that query's softmax probabilities as the weights, which is what a row of a matmul computes. Over all heads and the whole batch it becomes a **batched matmul**, one per (batch, head).

How it looks in different settings:
- **Naive / eager code:** one big batched matmul over the full P matrix (e.g. `torch.matmul(P, V)` or `ggml_mul_mat`).
- **Inside FlashAttention:** many small matmuls, one per tile: `O_acc = O_acc·rescale + P_tile · V_tile`. These run on tensor cores, so P_tile is cast to fp16/bf16 first. Both Q·Kᵀ and P·V are tensor-core matmuls; only the softmax in between runs on ordinary CUDA cores.
- **GQA (Llama 3 8B):** 4 query heads share each KV head, so their P matrices can be stacked and multiplied against the same V. Either fold the group into the M dimension or broadcast V. There's no need to copy V four times.
- **Decode:** with one new token, seq_q = 1, so P·V shrinks to a vector–matrix product (a GEMV). It's memory-bound, so speed depends on how fast V is read from the KV cache rather than on compute. That's why decode kernels are tuned differently from prefill kernels.


## Llama3 in vLLM
```
O = Q·Kᵀ / √d  →  + causal mask  →  softmax  →  P·V
```
Does the llama3 computation graph in vLLM already swap these ops with one fused op?

Yes, though nothing gets swapped: vLLM's Llama code never contains those separate ops. The fused attention call is built into the model definition from the start.

In vLLM's `llama.py`, each layer's attention looks roughly like this:

```python
qkv = self.qkv_proj(x)
q, k, v = qkv.split(...)
q, k = self.rotary_emb(positions, q, k)
o = self.attn(q, k, v)        # vLLM's Attention layer
out = self.o_proj(o)
```

There's no `Q·Kᵀ`, mask, softmax or `P·V` anywhere. `self.attn` is vLLM's generic `Attention` layer, and it:

1. **writes the new K/V into the paged KV cache**, into the slots the scheduler assigned;
2. **calls the selected backend's kernel** (FA3 on Hopper, FA4 on Blackwell, FlashInfer and so on), which reads the cache through the block table and does scores, mask, softmax and P·V in one kernel. The causal mask comes from the batch metadata (sequence lengths), not from a mask tensor.

**In the compiled graph:** when vLLM runs `torch.compile`, attention appears as a single opaque custom op (`unified_attention_with_output`). It's also a *split point*: vLLM compiles and CUDA-graphs the parts between attention ops, and runs attention itself outside those graphs, because its shapes and metadata change at every step.

So it's not a rewrite pass that finds and fuses the pattern, as you'd do in your own compiler. Every model in vLLM is written against the fused `Attention` interface to begin with.