"""Simulate how vLLM creates its pipeline-parallel (PP) groups at startup.

    Step 2  the engine starts one worker process per rank   (MultiprocExecutor)
    Step 3  the workers join one world group                (init_distributed_environment)
    Step 4  the world is split into TP and PP groups        (initialize_model_parallel)

Names follow vLLM where possible, but this is a simplified model, not vLLM code.
It runs on CPU by default, so no GPU is needed:

    python simulate_pp_init.py                   # TP=2, PP=2
    python simulate_pp_init.py --tp 2 --pp 4     # the 8-rank example in vLLM's docstring
    python simulate_pp_init.py --backend nccl    # real GPUs, one per rank
"""

import argparse
import multiprocessing as mp
import os
import tempfile
import time
import uuid
import setproctitle

import torch
import torch.distributed as dist

# Spawned workers re-import this file, so share one start time through the
# environment. That makes timestamps comparable across processes.
START = float(os.environ.setdefault("SIM_START", str(time.time())))


def log(who: str, msg: str) -> None:
    print(f"[{time.time() - START:5.2f}s] {who:<15} {msg}", flush=True)


# =============================================================================
# Step 4 helper: one worker's view of one kind of group
# =============================================================================
class GroupCoordinator:
    """Simplified vllm.distributed.parallel_state.GroupCoordinator."""

    def __init__(self, group_ranks: list[list[int]], backend: str):
        self.rank = dist.get_rank()  # global rank

        # EVERY rank loops over EVERY group, including those it is not in.
        # PyTorch requires all processes to call new_group() in the same order.
        for ranks in group_ranks:
            device_group = dist.new_group(ranks, backend=backend)  # GPU tensors
            cpu_group = dist.new_group(ranks, backend="gloo")  # CPU metadata

            if self.rank in ranks:  # keep only the group this rank belongs to
                self.ranks = ranks
                self.world_size = len(ranks)
                self.rank_in_group = ranks.index(self.rank)
                self.device_group = device_group
                self.cpu_group = cpu_group

    @property
    def is_first_rank(self) -> bool:
        return self.rank == self.ranks[0]

    @property
    def is_last_rank(self) -> bool:
        return self.rank == self.ranks[-1]

    @property
    def next_rank(self) -> int:  # global rank of the next member
        return self.ranks[(self.rank_in_group + 1) % self.world_size]

    @property
    def prev_rank(self) -> int:
        return self.ranks[(self.rank_in_group - 1) % self.world_size]


# Like vLLM, keep the result in module globals. Each worker is a separate
# process, so each one has its OWN _TP and _PP with different contents.
_TP: GroupCoordinator | None = None
_PP: GroupCoordinator | None = None


def get_tp_group() -> GroupCoordinator:
    assert _TP is not None, "TP group is not initialized"
    return _TP


def get_pp_group() -> GroupCoordinator:
    assert _PP is not None, "PP group is not initialized"
    return _PP


def compute_group_ranks(tp_size: int, pp_size: int):
    """The rank arithmetic. Pure tensor reshaping, with no communication."""
    # vLLM's full layout is ExternalDP x DP x PP x PCP x TP. The others are 1.
    all_ranks = torch.arange(pp_size * tp_size).reshape(pp_size, tp_size)
    tp_groups = all_ranks.tolist()  # rows
    pp_groups = all_ranks.transpose(0, 1).tolist()  # columns
    return all_ranks, tp_groups, pp_groups


# =============================================================================
# Step 3: join the world group
# =============================================================================
def init_distributed_environment(
    rank: int, world_size: int, init_method: str, backend: str
) -> None:
    # Blocks until all `world_size` processes have joined.
    dist.init_process_group(
        backend=backend, init_method=init_method, world_size=world_size, rank=rank
    )


# =============================================================================
# Step 4: split the world into TP and PP groups
# =============================================================================
def initialize_model_parallel(tp_size: int, pp_size: int, backend: str) -> None:
    global _TP, _PP
    _, tp_groups, pp_groups = compute_group_ranks(tp_size, pp_size)
    _TP = GroupCoordinator(tp_groups, backend)
    _PP = GroupCoordinator(pp_groups, backend)


# =============================================================================
# Proof that the groups work: pass a tensor down each PP group
# =============================================================================
def check_pp_group(device: torch.device) -> str:
    """Each stage appends its rank to a 'path' tensor and passes it on."""
    pp = get_pp_group()
    path = torch.full((pp.world_size,), -1, dtype=torch.int64, device=device)

    if not pp.is_first_rank:
        dist.recv(path, src=pp.prev_rank, group=pp.device_group)
    path[pp.rank_in_group] = pp.rank  # "run my layers"
    if not pp.is_last_rank:
        dist.send(path, dst=pp.next_rank, group=pp.device_group)
        return f"sent {path.tolist()} to rank {pp.next_rank}"
    return f"last stage, final path = {path.tolist()}"


# =============================================================================
# The worker process (vLLM: WorkerProc)
# =============================================================================
def worker_main(rank, world_size, tp_size, pp_size, init_method, backend, ready_pipe):
    who = f"Worker(rank={rank})"
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    else:
        device = torch.device("cpu")

    log(who, f"started, pid={os.getpid()}. I know my rank, but not my PP rank")

    # Stagger the workers so you can see the early ones wait for the last one.
    time.sleep(0.5 * rank)

    log(who, "Step 3: joining the world group...")
    init_distributed_environment(rank, world_size, init_method, backend)
    log(who, f"Step 3: joined, world_size={dist.get_world_size()}")

    initialize_model_parallel(tp_size, pp_size, backend)
    tp, pp = get_tp_group(), get_pp_group()

    # vLLM also renames the worker once its groups exist.
    who = f"Worker_PP{pp.rank_in_group}_TP{tp.rank_in_group}"
    setproctitle.setproctitle(who)
    
    log(who, f"Step 4: rank {rank} is in PP group {pp.ranks}, TP group {tp.ranks}")

    # Report back to the engine. vLLM does this later, after loading the model.
    ready_pipe.send(
        {
            "rank": rank,
            "pp_ranks": pp.ranks,
            "pp_rank": pp.rank_in_group,
            "first": pp.is_first_rank,
            "last": pp.is_last_rank,
            "tp_ranks": tp.ranks,
            "tp_rank": tp.rank_in_group,
            "check": check_pp_group(device),
        }
    )

    while True:
        time.sleep(60)

    ready_pipe.close()
    dist.destroy_process_group()


# =============================================================================
# Step 2: the engine side (vLLM: MultiprocExecutor._init_executor)
# =============================================================================
def run_engine(tp_size: int, pp_size: int, backend: str) -> None:
    world_size = tp_size * pp_size
    log("Engine", f"pid: {os.getpid()}")
    log("Engine", f"Step 1: world_size = PP {pp_size} x TP {tp_size} = {world_size}")

    # The rendezvous file through which the workers find each other.
    store_path = os.path.join(tempfile.gettempdir(), f"vllm_dist_{uuid.uuid4().hex}")
    init_method = f"file://{store_path}"
    log("Engine", f"Step 2: rendezvous at {init_method}")

    ctx = mp.get_context("spawn")
    procs, pipes = [], []
    for rank in range(world_size):
        reader, writer = ctx.Pipe(duplex=False)
        proc = ctx.Process(
            target=worker_main,
            args=(rank, world_size, tp_size, pp_size, init_method, backend, writer),
        )
        proc.start()
        writer.close()  # so that reader.recv() fails if the worker dies
        procs.append(proc)
        pipes.append(reader)
    log("Engine", f"Step 2: started {world_size} workers, waiting for ready...")

    # Start ALL workers first, THEN wait. Waiting inside the loop above would
    # deadlock: rank 0 cannot be ready until the other ranks join in Step 3.
    try:
        reports = [pipe.recv() for pipe in pipes]
    except EOFError:
        for proc in procs:
            proc.terminate()
        raise SystemExit("A worker died during startup. See its traceback above.")

    log("Engine", "all workers are ready")

    print_summary(reports, tp_size, pp_size)

    time.sleep(3600)
    proc: mp.Process = None
    for proc in procs:
        proc.terminate()
    if os.path.exists(store_path):
        os.remove(store_path)


def print_summary(reports: list[dict], tp_size: int, pp_size: int) -> None:
    all_ranks, tp_groups, pp_groups = compute_group_ranks(tp_size, pp_size)

    print("\n=== Rank grid: all_ranks.reshape(pp, tp) ===")
    print(" " * 12 + "".join(f"TP{t:<5}" for t in range(tp_size)))
    for p, row in enumerate(all_ranks.tolist()):
        print(f"  PP{p:<8}" + "".join(f"{r:<7}" for r in row))
    print(f"\nTP groups (rows):    {tp_groups}")
    print(f"PP groups (columns): {pp_groups}")

    print("\n=== What get_pp_group() returns in each worker ===")
    print(f"{'rank':<6}{'ranks':<16}{'rank_in_group':<15}{'is_first':<10}{'is_last'}")
    for r in reports:
        print(
            f"{r['rank']:<6}{str(r['pp_ranks']):<16}{r['pp_rank']:<15}"
            f"{str(r['first']):<10}{r['last']}"
        )

    print("\n=== Proof: a tensor passed down each PP group (-1 = not visited) ===")
    for r in reports:
        print(f"rank {r['rank']}: {r['check']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tp", type=int, default=2, help="tensor parallel size")
    parser.add_argument("--pp", type=int, default=2, help="pipeline parallel size")
    parser.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    args = parser.parse_args()

    if args.tp < 1 or args.pp < 1:
        parser.error("--tp and --pp must be at least 1")
    if args.backend == "nccl" and torch.cuda.device_count() < args.tp * args.pp:
        parser.error(
            f"nccl needs {args.tp * args.pp} GPUs, found {torch.cuda.device_count()}"
        )
    run_engine(args.tp, args.pp, args.backend)
