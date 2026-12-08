import math
import torch
torch.set_default_device("cuda")

prompt = "the cat sat"
# Compute self-attention for each token

# The number of heads: 32
H = 32

# The dimension for each head: 128
D = 128

wo = torch.randn(H * D, H * D, dtype=torch.float32)

cache_k = []
cache_v = []

# For the purpose of understanding the self-attention mechanism,
# we suppose that Normalize -> Project -> RoPE are already done 
# x_i = E[token_i]                                  # [4096]  embedding = layer-1 input
# n_i = RMSNorm(x_i)                                # [4096]
# q_i = RoPE((n_i @ W_Q).view(32, 128), pos=i)      # [32, 128]  32 query heads
# k_i = RoPE((n_i @ W_K).view(8, 128),  pos=i)      # [ 8, 128]   8 KV heads
# v_i =      (n_i @ W_V).view(8, 128)               # [ 8, 128]
#
# and Q, K, V tensors are available right away


#============================================================
# Token 0: 'the' (position 0)
#============================================================
q0 = torch.randn(H,    D, dtype=torch.float32)    # [32, 128]
k0 = torch.randn(H//4, D, dtype=torch.float32)    # [ 8, 128]
v0 = torch.randn(H//4, D, dtype=torch.float32)    # [ 8, 128]

# Repeat each head row 4 times
# Interleave means 
# - repeating row 0 4 times
# ...
# - repeating row 7 4 times
k0 = k0.repeat_interleave(4, dim=0)              # [32, 128]
v0 = v0.repeat_interleave(4, dim=0)
cache_v.append(v0)

# 1. Compute Attention Scores
# s0[h, 0] = q0[h] . k0[h]
q0 = q0.reshape(H, 1, D).contiguous()
k0 = k0.reshape(H, D, 1).contiguous()
cache_k.append(k0)
s0 = torch.bmm(q0, k0).reshape(-1, 1) / math.sqrt(128)          # [32, 1]
print("Token 0 Attention Scores:")
print(f"s0.shape = {s0.shape}")
print()


# 2. Compute Softmax
a0 = s0.softmax(dim=-1)                          # [32, 1]
print("Token 0 Softmax:")
print(f"a0.shape = {a0.shape}")
print(f"a0:\n{a0}\n")


# 3. Compute Weighted Sum of Values
# a0.shape = [32, 1]
# v0.shape = [32, 128]
# o0[h] = a0[h, 0] * v0[h]
o0 = torch.zeros(H, D, dtype=torch.float32)
for h in range(H):
  o0[h] = a0[h] * v0[h] # 128-term vector


# 4. Concatenate heads and project
o0 = o0.reshape(-1, H * D).contiguous()
attn_out_0 = torch.matmul(o0, wo).flatten()
print("Token 0 Attention Output:")
print(f"attn_out_0.shape = {attn_out_0.shape}")
print("-" * 50)
print()


#============================================================
# Token 1: 'cat' (position 1)
#============================================================
q1 = torch.randn(H,    D, dtype=torch.float32)    # [32, 128]
k1 = torch.randn(H//4, D, dtype=torch.float32)    # [ 8, 128]
v1 = torch.randn(H//4, D, dtype=torch.float32)    # [ 8, 128]

# Repeat each head row 4 times
k1 = k1.repeat_interleave(4, dim=0)              # [32, 128]
v1 = v1.repeat_interleave(4, dim=0)
cache_v.append(v1)

# 1. Compute Attention Scores
# s1[h, 0] = q1[h] . k0[h]
# s1[h, 1] = q1[h] . k1[h]
q1 = q1.reshape(H, 1, D).contiguous()
k1 = k1.reshape(H, D, 1).contiguous()
cache_k.append(k1)
s1 = torch.cat(
  [
    torch.bmm(q1, kj).reshape(-1, 1) / math.sqrt(128) 
    for kj in cache_k
  ],
  dim=-1
)
print("Token 1 Attention Scores:")
print(f"s1.shape = {s1.shape}\n")


# 2. Compute Softmax
a1 = s1.softmax(dim=-1)                                         # [32, 2]
print("Token 1 Softmax:")
print(f"a1.shape = {a1.shape}")
print(f"a1:\n{a1}\n")


# 3. Compute Weighted Sum of Values
# a1.shape   = [32, 2]
# v{i}.shape = [32, 128], i = 0, 1
# o1[h] = a1[h, 0] * v0[h] + a1[h, 1] * v1[h]
o1 = torch.zeros(H, D, dtype=torch.float32)
for h in range(H):
  for j, vj in enumerate(cache_v):
    o1[h] += a1[h, j] * vj[h]


# 4. Concatenate heads and project
print("Token 1 Attention Output:")
o1 = o1.reshape(-1, H * D).contiguous()          # [1, 4096]
attn_out_1 = torch.matmul(o1, wo).flatten()
print(f"attn_out_1.shape = {attn_out_1.shape}")
print("-" * 50)
print()

#============================================================
# Token 2: 'sat' (position 2)
#============================================================
q2 = torch.randn(H,    D, dtype=torch.float32)    # [32, 128]
k2 = torch.randn(H//4, D, dtype=torch.float32)    # [ 8, 128]
v2 = torch.randn(H//4, D, dtype=torch.float32)    # [ 8, 128]

# Repeat each head row 4 times
k2 = k2.repeat_interleave(4, dim=0)              # [32, 128]
v2 = v2.repeat_interleave(4, dim=0)
cache_v.append(v2)

# 1. Compute Attention Scores
# s2[h, 0] = q2[h] . k0[h]
# s2[h, 1] = q2[h] . k1[h]
# s2[h, 2] = q2[h] . k2[h]
# Note that q2[h] and k{i}[h] are 128-term vectors.
q2 = q2.reshape(H, 1, D).contiguous()
k2 = k2.reshape(H, D, 1).contiguous()
cache_k.append(k2)
s2 = torch.cat(
  [
    torch.bmm(q2, kj).reshape(-1, 1) / math.sqrt(128) 
    for kj in cache_k
  ],
  dim=-1
)
print("Token 2 Attention Scores:")
print(f"s2.shape = {s2.shape}\n")

# 2. Compute Softmax
a2 = s2.softmax(dim=-1)
print("Token 2 Softmax:")
print(f"a2.shape = {a2.shape}")
print(f"a2:\n{a2}\n")

# 3. Compute Weighted Sum of Values
# o2[h] = a2[h, 0] * v0[h] + a2[h, 1] * v1[h] + a2[h, 2] * v2[h]
# v{i}[h] are 128-term vectors
o2 = torch.zeros(H, D, dtype=torch.float32)
for h in range(H):
  for j, vj in enumerate(cache_v):
    o2[h] += a2[h, j] * vj[h]

# 4. Concatenate heads and project
print("Token 2 Attention Output:")
o2 = o2.reshape(-1, H * D).contiguous()
attn_out_2 = torch.matmul(o2, wo).flatten()
print(f"attn_out_2.shape = {attn_out_2.shape}")
