With TP=2 and PP=2, vLLM starts 4 worker processes, one per GPU. Each worker works out its place in a 2×2 grid, joins a PP group with its partner, and builds only its share of the model. I traced this through the same vLLM commit as before (`1c7be15`), assuming one machine and no Ray.

## Where you end up

```
                 TP rank 0          TP rank 1
PP rank 0        rank 0 / GPU 0     rank 1 / GPU 1     layers 0–15 + embed_tokens
                    │                  │
PP rank 1        rank 2 / GPU 2     rank 3 / GPU 3     layers 16–31 + norm + lm_head

TP groups (rows):     [0, 1]  [2, 3]
PP groups (columns):  [0, 2]  [1, 3]
```

There are **two** PP groups: rank 0 sends to rank 2, and rank 1 sends to rank 3.

## Step 1: Config computes the world size
`vllm/config/parallel.py`, `__post_init__`

`world_size = PP × TP = 4`. Since that is more than 1, the executor backend defaults to `"mp"` (multiprocessing). vLLM raises an error here if fewer than 4 GPUs are visible.

## Step 2: The engine starts 4 workers
`vllm/v1/executor/multiproc_executor.py`, `_init_executor`

The `EngineCore` process creates `MultiprocExecutor`, which:
1. Picks a rendezvous address, a temporary file such as `file:///tmp/vllm_dist_<id>`. The workers use it to find each other.
2. Starts one process per rank, passing each its `rank`, `local_rank` and that address.
3. Waits in `wait_for_ready` until every worker reports ready.

A worker knows its rank at this point, but not its PP rank. All workers must be started before the engine waits, because Step 3 blocks until all 4 have joined.

## Step 3: Workers join one world group
`vllm/v1/worker/gpu_worker.py`, `init_device`

Each worker selects its GPU, then calls `init_worker_distributed_environment`, which does two things:

```python
init_distributed_environment(world_size=4, rank, ...)   # all 4 ranks together
ensure_model_parallel_initialized(tp=2, pp=2, ...)      # split into subgroups
```

The first calls PyTorch's `init_process_group` with the NCCL backend.

## Step 4: The world is split into PP groups
`vllm/distributed/parallel_state.py`, `initialize_model_parallel`

**This is the core of PP initialization.** Leaving out the dimensions that are 1 here:

```python
all_ranks = torch.arange(4).reshape(pp=2, tp=2)
# [[0, 1],
#  [2, 3]]

TP groups = rows              → [0, 1], [2, 3]
PP groups = transpose, rows   → [0, 2], [1, 3]
```

TP is the last dimension, so TP partners get neighbouring ranks.

Each worker then builds a `GroupCoordinator` for PP:

```python
for ranks in [[0, 2], [1, 3]]:
    device_group = torch.distributed.new_group(ranks, backend="nccl")
    cpu_group    = torch.distributed.new_group(ranks, backend="gloo")
    if self.rank in ranks:
        self.ranks = ranks
        self.rank_in_group = ranks.index(self.rank)
        # ...and keep these two groups
```

- **Every rank loops over every group**, even ones it isn't in. PyTorch requires all processes to call `new_group` in the same order.
- **There are two groups per list.** NCCL moves GPU tensors, and Gloo carries CPU-side metadata such as shapes and dtypes.

The result is stored in a global, `_PP`, which `get_pp_group()` returns:

| Rank | `ranks` | `rank_in_group` | `is_first_rank` | `is_last_rank` |
|---|---|---|---|---|
| 0 | [0, 2] | 0 | True | False |
| 1 | [1, 3] | 0 | True | False |
| 2 | [0, 2] | 1 | False | True |
| 3 | [1, 3] | 1 | False | True |

vLLM also creates a separate `_PP_BROADCAST` group with the same ranks. It carries sampled tokens back, so they don't queue behind the hidden-state transfers.

## Step 5: The model runner is created
Still in `init_device`, the worker builds its model runner. The runner saves `is_first_pp_rank` and `is_last_pp_rank`, and creates the `PPHandler` that broadcasts and receives sampled tokens.

## Step 6: Your `llama.py` runs
`load_model` constructs `LlamaForCausalLM`. `get_pp_group()` now has an answer, so `make_layers` gives:

- **Ranks 0 and 1:** `start_layer, end_layer = 0, 16`
- **Ranks 2 and 3:** `start_layer, end_layer = 16, 32`

This is why the groups must exist **before** the model. TP also applies here: ranks 0 and 1 own the same layers, but each holds about half of every large weight matrix.

## Step 7: The PP connection is prepared
- Ranks 2 and 3 allocate permanent receive buffers for `hidden_states` and `residual`, using `make_empty_intermediate_tensors`.
- Every rank calls `create_pp_transport`, which chooses how tensors will move.

**A correction to my last answer:** I said NCCL is the default transport. The default is actually `auto`, which tries GPU copy engines first and falls back to NCCL. Copy engines need NVLink, which your L20s don't have, so you should still end up on NCCL. The startup log has a `PP transport: ...` line that confirms it.

## Step 8: The engine finishes setup
Once all workers are ready, the engine:
- **Sizes the KV cache.** Every worker gets the same number of blocks, set by the stage that can fit the fewest.
- **Creates the batch queue** that keeps several batches in flight.

## Check it on your machine
Look for these log lines, one per rank in full:

```
rank 2 in world size 4 is assigned as DP rank 0, PP rank 1, PCP rank 0, TP rank 0, ...
```

After Step 4, worker logs are also prefixed with names like `Worker_PP1_TP0`.

If startup hangs, it's often in Step 3 or 4, where every rank waits for the others. Setting `NCCL_DEBUG=INFO` helps show which rank is stuck.
