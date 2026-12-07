import math
import torch
torch.set_default_device("cuda")

# Given sequence: "the cat sat"
# Compute self-attention for each token

# The number of heads: 32
H = 32

# The dimension for each head: 128
D = 128

# For the purpose of understanding the self-attention mechanism,
# we suppose that Normalize -> Project -> RoPE are already done 
# x_i = E[token_i]                                  # [4096]  embedding = layer-1 input
# ĥ_i = RMSNorm(x_i)                                # [4096]
# q_i = RoPE((ĥ_i @ W_Q).view(32, 128), pos=i)      # [32, 128]  32 query heads
# k_i = RoPE((ĥ_i @ W_K).view(8, 128),  pos=i)      # [ 8, 128]   8 KV heads
# v_i =      (ĥ_i @ W_V).view(8, 128)               # [ 8, 128]
#
# and Q, K, V tensors are available right away

# Token 0: 'the' (position 0)
q0 = torch.rand(H,    D, dtype=torch.float32)    # [32, 128]
k0 = torch.rand(H//4, D, dtype=torch.float32)    # [ 8, 128]
v0 = torch.rand(H//4, D, dtype=torch.float32)    # [ 8, 128]

#================================================================================
# Compute Attention Scores
# Formula: S[h] = torch.matmul(Q[h, :], K[h//4, :].T) / math.sqrt(128)
# Note that Q[h, :] and K[h//4, :] are 128-term vectors.
#================================================================================
s = torch.empty(H, 3, dtype=torch.float32)
s[:, :] = -torch.inf

q0b = q0.reshape(H, 1, D).contiguous()

# Repeat each head row 4 times
# Interleave means 
# - repeating row 0 4 times
# - repeating row 1 4 times
# - repeating row 2 4 times
# ...
# - repeating row 7 4 times
k0r = k0.repeat_interleave(4, dim=0)              # [32, 128]

k0b = k0r.reshape(H, D, 1).contiguous()

# bmm
s0 = torch.bmm(q0b, k0b) / math.sqrt(128)    # [32, 1, 1]
s0 = s0.reshape(-1, 1)
print("Attention Scores s0:")
print(f"s0.shape = {s0.shape}")
print()

#================================================================================
# Compute Softmax
#================================================================================
a0 = s0.softmax(dim=-1)
print("Softmax a0:")
print(a0)

#================================================================================
# Compute Weighted Sum of Values
# Formula: O[i, h] = Σⱼ A[h, i, j] · V[j, h//4]               # [5, 32, 128]
# A.shape = [32, 5, 5]
# V.shape = [5,  8, 128]
#================================================================================

# O = torch.zeros()
# for h in range(32):
#   for i in range(5):
#     for j in range(5):
#       O[i, h] += A[h, i, j] * V[j, h//4]
