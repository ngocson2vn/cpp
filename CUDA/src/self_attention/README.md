# Self-attention
Read more [Transformer_block.md](../../../LLM/Transformer_block.md)

**Setup:** T = 5 tokens ("The cat sat on the"), `d_model = 4096`, `32 query heads` and `8 key/value heads` (grouped-query attention), `head_dim = 128`, MLP hidden size = 14,336.

Self-attention takes Q, K, and V as input tensors and then performs only the following operations:

### 1. Attention scores
```
S[h, i, j] = Q[i, h] · K[j, h//4] / sqrt(128)     # [32, 5, 5]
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
