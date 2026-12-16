# NOTE: attention scores
>S = Q @ Kᵀ
This means query 0 can see keys 0-3?

Yes, in the raw product. `Q @ Kᵀ` doesn't know about order, so it computes all 16 scores, including query 0 against keys 1, 2 and 3. The causal mask applied next is what stops query 0 from using them.

```
Q @ Kᵀ (raw)          after mask
q0: s00 s01 s02 s03   s00  −∞  −∞  −∞
q1: s10 s11 s12 s13   s10 s11  −∞  −∞
q2: s20 s21 s22 s23   s20 s21 s22  −∞
q3: s30 s31 s32 s33   s30 s31 s32 s33
```

Softmax turns −∞ into exactly 0, since e^(−∞) = 0. So row 0 becomes [1, 0, 0, 0]: in every head, BOS attends only to itself, and its output is just V[0]. In general, query i only sees keys 0…i.

- **Wasted work:** scores like s01, s02 and s03 are computed and then thrown away. FlashAttention and other optimized causal kernels skip those blocks entirely, which saves almost half the work for long prompts.
- **Decoding:** the issue doesn't come up. When token 5 is generated, the cache only holds keys 0–4, so there are no future keys to see.
- **Encoders without a mask** (like BERT): there, query 0 really does use keys 0–3.

# paged_attention_kernel
Here's the derivation for **one query row**. Every row does the same thing independently.

---

**Step 1: what attention computes for one row**

The row has scores $s_1 … s_N$ (one per key) and value vectors $v_1 … v_N$. The output is the softmax-weighted average:

$O = Σ_j w_j * v_j$ where $w_j = \frac{e^{s_j}}{Σ_i e^{s_i}}$


**Step 2: subtracting a constant doesn't change softmax**

For any number `c`:

$`\frac{e^{s_j − c}}{Σ_i e^{s_i − c}} = \frac{e^{s_j}e^{−c}}{(Σ_i e^{s_i})e^{−c}} = \frac{e^{s_j}}{Σ_i e^{s_i}}`$


The $e^{−c}$ cancels top and bottom. Kernels use `c = M`, the largest score, so every exponent is ≤ 0 and `exp` never overflows:

$O = \frac{Σ_j e^{s_j − M} * v_j}{Σ_j e^{s_j − M}}$


**Step 3: the problem with blocks**

The keys arrive one block at a time, so `M` isn't known until the last block. 
You can't compute $e^{s_j − M}$ for the early blocks yet.

**Step 4: keep un-divided sums using the max seen so far**

Define three running values:

```
m = largest score seen so far
l = Σ (seen keys)  e^(s_j − m)             ← bottom of the fraction
O = Σ (seen keys)  e^(s_j − m) · v_j       ← top of the fraction
```

`O` here is not yet divided by anything. 
By Step 2, if every block has been seen (so `m = M`), the answer is simply `O / l`.

**Step 5: a new block arrives**

The new block has scores $s_j$ for its 16 keys. The new max is:
```
m_new = max(m, largest score in the new block)
```

Now write what `O` must become, the same definition over all keys seen, using `m_new`:

```
O_new = Σ (old keys) e^(s_j − m_new) * v_j + Σ (new keys) e^(s_j − m_new) * v_j
```

**Step 6: rewrite the old part in terms of the old `O`**

Split the exponent:

```
e^(s_j − m_new) = e^(s_j − m) · e^(m − m_new)
```

The second factor `e^(m − m_new)` is the same for every old key, so it comes out of the sum:

```
Σ (old keys) e^(s_j − m_new) · v_j  =  e^(m − m_new) · Σ (old keys) e^(s_j − m) · v_j
                                    =  alpha · O
                                    where alpha = e^(m − m_new)
```

**Step 7: the new part is P · V**

Define `P_j = e^(s_j − m_new)` for the block's keys. Then:

```
Σ (new keys) P_j · v_j  =  P · V       (a row-vector × matrix product)

P   : [1 × 16]     one weight e^(s_j − m_new) per key in this block
V   : [16 × 64]    one value vector (head_size 64) per key
```

**Step 8: put them together**

```
O_new = alpha · O  +  P · V
```

Exactly the same argument for the bottom gives:

```
l_new = alpha · l  +  Σ P_j
m     ← m_new
```

**Step 9: starting values**

Before any block: `m = −∞`, `l = 0`, `O = 0`. On the first block `alpha = e^(−∞ − m_new) = 0`, which multiplies zeros, so the formula needs no special case.

**Step 10: finishing**

After the last block, `m = M`, so by Step 4:

```
answer = O / l
```

---

**How this maps to the kernel:**

| Derivation | Kernel line |
|---|---|
| `m_new = max(m, block max)` | `m_new = fmaxf(m_new, Ps[r][o])` |
| `alpha = e^(m − m_new)` | `alpha = expf(row_m[r] - m_new)` |
| `P_j = e^(s_j − m_new)` | `Ps[r][o] = expf(Ps[r][o] - m_new)` |
| `l_new = alpha·l + Σ P` | `row_l[r] = row_l[r] * alpha + sum` |
| `O_new = alpha·O + P·V` | `Os[r][d] = Os[r][d] * row_alpha[r] + Σ Ps[r][o] * Vs[o][d]` |
| `answer = O / l` | `output[…] = Os[r][d] / row_l[r]` |

The division is postponed to the very end, which is why `O` and `l` are kept as separate running sums. Dividing after every block would just have to be undone at the next one.