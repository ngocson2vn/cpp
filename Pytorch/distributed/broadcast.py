import os
import torch
import torch.distributed as dist


# torchrun sets these; the defaults let `python tp_attention_layer0.py` run as TP=1.
rank = int(os.environ.get("RANK", "0"))
world_size = int(os.environ.get("WORLD_SIZE", "2"))
local_rank = int(os.environ.get("LOCAL_RANK", "0"))

torch.cuda.set_device(local_rank)
device = torch.device("cuda", local_rank)
dist.init_process_group("nccl", device_id=device)

n = torch.tensor([6] if rank == 0 else [0], device=device)
print(f"[rank={rank}] BEFORE dist.broadcast(n): n = {n.item()}")

# rank 0 returns immediately
# other ranks wait for rank0's data
dist.broadcast(n, src=0)

# Force all ranks to wait here
dist.barrier()

print(f"[rank={rank}] AFTER dist.broadcast(n): n = {n.item()}")
