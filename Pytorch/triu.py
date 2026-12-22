import torch

T = 6
device = torch.device("cuda", 0)

"""
The argument `diagonal` controls which diagonal to consider. 
If `diagonal` = 0, all elements on and above the main diagonal are
retained.
"""
mask0 = torch.ones(T, T, dtype=torch.bool, device=device).triu(diagonal=0)
print("mask0:")
print(mask0)
# mask0:
# tensor([[ True,  True,  True,  True,  True,  True],
#         [False,  True,  True,  True,  True,  True],
#         [False, False,  True,  True,  True,  True],
#         [False, False, False,  True,  True,  True],
#         [False, False, False, False,  True,  True],
#         [False, False, False, False, False,  True]], device='cuda:0')

print()

"""
A positive value of `diagonal` excludes just as many diagonals above the main
diagonal, and similarly a negative value includes just as many diagonals below
the main diagonal.

If `diagonal` = 1, all elements on the main diagonal are excluded.
"""
mask1 = torch.ones(T, T, dtype=torch.bool, device=device).triu(diagonal=1)
print("mask1:")
print(mask1)
# mask1:
# tensor([[False,  True,  True,  True,  True,  True],
#         [False, False,  True,  True,  True,  True],
#         [False, False, False,  True,  True,  True],
#         [False, False, False, False,  True,  True],
#         [False, False, False, False, False,  True],
#         [False, False, False, False, False, False]], device='cuda:0')

