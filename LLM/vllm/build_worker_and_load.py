#!/usr/bin/env python3
"""
build_worker_and_load.py

Create vLLM GPU Worker objects by hand and call load_model(), the same way
vLLM's executor does inside `vllm serve`, but with no API server, no engine
core, no scheduler and no KV cache. It prints what happens at each step and
then checks that every tensor slice on each GPU matches the checkpoint on disk.

  Step 1  (this process)   build VllmConfig, exactly like the API server does
  Step 2  (each worker)    Worker(...)            -> nothing on the GPU yet
  Step 3  (each worker)    worker.init_device()   -> GPU bound, NCCL group joined
  Step 4  (each worker)    worker.load_model()    -> model code imported, weights in
  Step 5  (each worker)    report + compare slices with the safetensors files

Examples
  # Two GPUs, tensor parallel: one process per worker, like MultiprocExecutor
  CUDA_VISIBLE_DEVICES=14,15 python build_worker_and_load.py --tp 2

  # One GPU: the worker lives in this process, like UniProcExecutor
  CUDA_VISIBLE_DEVICES=14 python build_worker_and_load.py --tp 1

  # Use vLLM's own llama.py instead of the default Transformers backend
  CUDA_VISIBLE_DEVICES=14,15 python build_worker_and_load.py --tp 2 --impl native

  # Build the model with random weights and skip the 16 GB read
  CUDA_VISIBLE_DEVICES=14,15 python build_worker_and_load.py --tp 2 --dummy

  # Your own copy of the model code and weights, outside vLLM and the HF cache
  CUDA_VISIBLE_DEVICES=14,15 python build_worker_and_load.py --tp 2 \
      --model ~/models/llama_3_1_8b/weights \
      --model-code ~/models/llama_3_1_8b/llama.py

Needs: vllm installed, a GPU per worker with enough free memory for
--gpu-memory-utilization (stop any running `vllm serve` on the same GPUs
first), and access to the gated Llama repo (`hf auth login` or HF_TOKEN)
unless --model points to a local folder.

vLLM's internal APIs move between releases. This script was checked against
the vLLM 0.35.0 source and degrades gracefully where older layouts differ.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.util
import inspect
import json
import os
import re
import socket
import sys
import time
import traceback
from pathlib import Path

# Imported by Hugging Face's Transformers when it builds a Llama model.
HF_LLAMA_MODULE = "transformers.models.llama.modeling_llama"
# vLLM's own Llama implementation, used with --impl native.
NATIVE_LLAMA_TARGET = "vllm.model_executor.models.llama:LlamaForCausalLM"


# ----------------------------------------------------------------------------
# Printing helpers
# ----------------------------------------------------------------------------
def make_log(rank: int | None):
    prefix = "[parent]" if rank is None else f"[rank {rank}]"

    def log(*parts) -> None:
        print(prefix, *parts, flush=True)

    return log


def banner(title: str, rank: int | None = None) -> None:
    who = "parent" if rank is None else f"rank {rank}"
    print(f"\n[{who}] ======== {title} ========", flush=True)


def gib(nbytes: float) -> str:
    return f"{nbytes / 2**30:.2f} GiB"


def fmt_index(index: tuple[slice, ...]) -> str:
    parts = []
    for s in index:
        parts.append(":" if s.start is None and s.stop is None else f"{s.start}:{s.stop}")
    return "[" + ", ".join(parts) + "]"


def qualname(obj) -> str:
    cls = obj if isinstance(obj, type) else type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


# ----------------------------------------------------------------------------
# Step 1 (parent): build the config, the same way the API server does
# ----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--model",
        default="meta-llama/Llama-3.1-8B-Instruct",
        help="Hugging Face repo id, or a local folder with config.json and *.safetensors",
    )
    p.add_argument(
        "--model-code",
        help="a model .py file outside vLLM (e.g. ~/models/llama_3_1_8b/llama.py); "
        "it is imported as <folder>.<file> in every process",
    )
    p.add_argument(
        "--model-class",
        help="class to use from --model-code (default: the architecture in config.json)",
    )
    p.add_argument("--tp", type=int, default=2, help="tensor-parallel size = number of workers/GPUs")
    p.add_argument("--max-model-len", type=int, default=8192)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    p.add_argument(
        "--impl",
        choices=["auto", "native"],
        default="auto",
        help="auto: whatever vLLM picks (Transformers backend for Llama in 0.35); "
        "native: force vLLM's own llama.py",
    )
    p.add_argument("--layer", type=int, default=0, help="decoder layer to compare with the checkpoint")
    p.add_argument("--show-tensors", type=int, default=12, help="checkpoint tensors rank 0 prints as they stream")
    p.add_argument("--dummy", action="store_true", help="random weights (load_format='dummy'), no checkpoint read")
    p.add_argument("--debug", action="store_true", help="set VLLM_LOGGING_LEVEL=DEBUG")
    return p.parse_args()


def resolve_model(model: str) -> str:
    """A local folder becomes an absolute path; anything else is a repo id."""
    expanded = os.path.expanduser(model)
    return os.path.abspath(expanded) if os.path.isdir(expanded) else model


def local_architecture(model: str) -> str | None:
    with contextlib.suppress(Exception):
        return json.loads((Path(model) / "config.json").read_text())["architectures"][0]
    return None


RELATIVE_IMPORT = re.compile(r"\s*from\s+\.")


def setup_model_code(opts: argparse.Namespace, model: str, log) -> dict[str, str]:
    """Make a model file outside vLLM importable everywhere vLLM imports it,
    and return the model_class_overrides entry that points vLLM at it."""
    path = Path(opts.model_code).expanduser().resolve()
    if not path.is_file() or path.suffix != ".py":
        sys.exit(f"--model-code must point to a .py file, got {path}")
    package_dir, root = path.parent, path.parent.parent
    if not (package_dir.name.isidentifier() and path.stem.isidentifier()):
        sys.exit(f"'{package_dir.name}' and '{path.stem}' must be valid Python names, "
                 "because the file is imported as <folder>.<file>")
    module = f"{package_dir.name}.{path.stem}"  # e.g. llama_3_1_8b.llama

    source = path.read_text()
    # Files copied from vllm/model_executor/models/ use package-relative imports
    # ("from .utils import ..."), which only work inside that package.
    relative = [line.strip() for line in source.splitlines() if RELATIVE_IMPORT.match(line)]
    if relative:
        sys.exit(
            f"{path} still has package-relative imports:\n  " + "\n  ".join(relative)
            + "\nMake them absolute first, for example:\n"
            + "  sed -i -E 's/^(\\s*)from \\.(\\w+) import/"
            + f"\\1from vllm.model_executor.models.\\2 import/' {path}"
        )

    arch = local_architecture(model) or "LlamaForCausalLM"
    cls_name = opts.model_class or arch
    if not re.search(rf"^class {re.escape(cls_name)}\b", source, re.M):
        sys.exit(f"{path} defines no class named {cls_name} (use --model-class)")

    # The module must be importable in three places: this process (for the
    # registry lookup), the registry's helper subprocess (a fresh interpreter,
    # so it needs PYTHONPATH) and the spawned workers (which import it in
    # load_model()).
    sys.path.insert(0, str(root))
    os.environ["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(root), os.environ.get("PYTHONPATH")) if p
    )
    if importlib.util.find_spec(module) is None:  # finds it without importing it
        sys.exit(f"Python cannot find module {module} under {root}")

    target = f"{module}:{cls_name}"
    log(f"model code                  : {path}")
    log(f"importable as               : {module} (added {root} to sys.path and PYTHONPATH)")
    log(f"model_class_overrides       : {{'{arch}': '{target}'}}")
    return {arch: target}


def build_vllm_config(opts: argparse.Namespace, model: str,
                      overrides: dict[str, str] | None, log):
    from vllm.engine.arg_utils import EngineArgs

    kwargs = dict(
        model=model,
        tensor_parallel_size=opts.tp,
        max_model_len=opts.max_model_len,
        gpu_memory_utilization=opts.gpu_memory_utilization,
        # No torch.compile or CUDA graphs: neither is needed to load weights,
        # and skipping them keeps the model object unwrapped and easy to inspect.
        enforce_eager=True,
        load_format="dummy" if opts.dummy else "auto",
    )
    if overrides:
        kwargs["model_class_overrides"] = overrides

    try:
        engine_args = EngineArgs(**kwargs)
    except TypeError as exc:
        sys.exit(f"This vLLM version does not accept one of {sorted(kwargs)}: {exc}\n"
                 "(--impl native and --model-code need model_class_overrides, which "
                 "recent releases added; older releases use llama.py by default)")

    t0 = time.perf_counter()
    vllm_config = engine_args.create_engine_config()
    log(f"create_engine_config() took {time.perf_counter() - t0:.1f}s")

    mc, pc = vllm_config.model_config, vllm_config.parallel_config
    log(f"model (weights + config)    : {mc.model}")
    log(f"architectures (config.json) : {getattr(mc, 'architectures', '?')}")
    log(f"resolved architecture       : {getattr(mc, 'architecture', '?')}")
    log(f"model_impl                  : {getattr(mc, 'model_impl', '?')}")
    uses_tf = getattr(mc, "using_transformers_backend", None)
    with contextlib.suppress(Exception):
        log(f"Transformers backend?       : {uses_tf() if callable(uses_tf) else '?'}")
    log(f"dtype                       : {mc.dtype}")
    log(f"max_model_len               : {mc.max_model_len}")
    log(f"tensor_parallel_size        : {pc.tensor_parallel_size} (world_size={pc.world_size})")
    log(f"executor backend            : {pc.distributed_executor_backend}")
    log(f"worker_cls                  : {pc.worker_cls}")
    log(f"gpu_memory_utilization      : {vllm_config.cache_config.gpu_memory_utilization}")
    log(f"load_format                 : {vllm_config.load_config.load_format}")
    return vllm_config


def registry_entry(vllm_config, log) -> str | None:
    """Show the lazy registry entry. Returns the module the worker will import."""
    from vllm.model_executor.models.registry import ModelRegistry

    mc = vllm_config.model_config
    archs = [getattr(mc, "architecture", None), *(getattr(mc, "architectures", None) or [])]
    models = getattr(ModelRegistry, "models", {})
    for arch in archs:
        if arch and arch in models:
            entry = models[arch]
            log(f"registry['{arch}'] = {entry!r}")
            module = getattr(entry, "module_name", None)
            if module:
                log(f"is {module} imported in this process? {module in sys.modules}")
            return module
    log("(could not find the registry entry in this vLLM version)")
    return None


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ----------------------------------------------------------------------------
# Steps 2-5 (each worker)
# ----------------------------------------------------------------------------
def resolve_worker_class(vllm_config):
    """Do what WorkerWrapperBase.init_worker does: turn worker_cls into a class."""
    name = vllm_config.parallel_config.worker_cls
    if not isinstance(name, str) or name == "auto":
        name = "vllm.v1.worker.gpu_worker.Worker"
    module_name, cls_name = name.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), cls_name)


def prepare_process_like_vllm(log) -> None:
    """WorkerWrapperBase.init_worker also does these before building the worker."""
    with contextlib.suppress(Exception):
        from vllm.plugins import load_general_plugins

        load_general_plugins()  # lets out-of-tree models register themselves
    with contextlib.suppress(Exception):
        from vllm.platforms import current_platform

        hook = getattr(current_platform, "register_triton_kernel_overrides", None)
        if callable(hook):
            hook()


def describe_device(dev, log) -> None:
    import torch

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    ids = visible.split(",") if visible else None
    physical = ids[dev.index] if ids and dev.index is not None and dev.index < len(ids) else dev.index
    free, total = torch.cuda.mem_get_info(dev)
    log(f"device          : {dev} -> physical GPU {physical} ({torch.cuda.get_device_name(dev)})")
    log(f"GPU memory      : {gib(total - free)} in use of {gib(total)}")


def describe_groups(log) -> None:
    import torch.distributed as dist
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    log(f"torch.distributed: backend={dist.get_backend()} world_size={dist.get_world_size()} "
        f"rank={dist.get_rank()}")
    log(f"TP group        : size={get_tensor_model_parallel_world_size()} "
        f"my tp_rank={get_tensor_model_parallel_rank()}")


@contextlib.contextmanager
def trace_loading(rank: int, show: int, log, layer: int):
    """Temporarily wrap two DefaultModelLoader methods to watch weight loading.

    load_weights(model, ...)  is called once the empty model exists
    get_all_weights(...)      yields (checkpoint_name, tensor) pairs from disk
    """
    stats = {"tensors": 0, "bytes": 0, "loader_calls": [], "built": None}
    try:
        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
    except Exception as exc:
        log(f"(tracing disabled in this vLLM version: {exc})")
        yield stats
        return

    orig_stream = getattr(DefaultModelLoader, "get_all_weights", None)
    orig_load = getattr(DefaultModelLoader, "load_weights", None)

    def traced_stream(self, *args, **kwargs):
        for name, tensor in orig_stream(self, *args, **kwargs):
            stats["tensors"] += 1
            stats["bytes"] += tensor.numel() * tensor.element_size()
            if rank == 0 and stats["tensors"] <= show:
                log(f"  disk tensor #{stats['tensors']:>3}: {name:<48} "
                    f"{str(tuple(tensor.shape)):<14} {tensor.dtype}")
            yield name, tensor

    def traced_load(self, model, *args, **kwargs):
        # The empty model exists now: built on this GPU, nothing loaded yet.
        params = dict(model.named_parameters())
        inner = getattr(model, "model", None)
        stats["built"] = {
            "outer": qualname(model),
            "inner": qualname(inner) if inner is not None else None,
            "hf_llama_imported": HF_LLAMA_MODULE in sys.modules,
            "devices": sorted({str(p.device) for p in params.values()}),
        }
        log(f"empty model built: {qualname(model)}; parameters on {stats['built']['devices']}")
        log("streaming checkpoint tensors into it ...")

        # Watch q/k/v being slotted into one merged matrix in one layer.
        target = f"model.layers.{layer}.self_attn.qkv_proj.weight"
        param = params.get(target)
        if param is not None:
            try:
                inner_loader = param.weight_loader

                def watching_loader(p, loaded_weight, *a, **kw):
                    shard = a[0] if a else kw.get(
                        "loaded_shard_id", getattr(loaded_weight, "shard_id", None)
                    )
                    stats["loader_calls"].append((shard, tuple(loaded_weight.shape)))
                    return inner_loader(p, loaded_weight, *a, **kw)

                param.weight_loader = watching_loader
            except (AttributeError, TypeError):
                pass
        return orig_load(self, model, *args, **kwargs)

    if orig_stream is not None:
        DefaultModelLoader.get_all_weights = traced_stream
    if orig_load is not None:
        DefaultModelLoader.load_weights = traced_load
    try:
        yield stats
    finally:
        if orig_stream is not None:
            DefaultModelLoader.get_all_weights = orig_stream
        if orig_load is not None:
            DefaultModelLoader.load_weights = orig_load


def raw_model(worker):
    import torch

    runner = worker.model_runner
    model = runner.get_model() if hasattr(runner, "get_model") else runner.model
    while not isinstance(model, torch.nn.Module) and hasattr(model, "unwrap"):
        model = model.unwrap()
    return model


class CheckpointReader:
    """Reads exact slices straight from the safetensors files vLLM loaded."""

    def __init__(self, model_config):
        repo = model_config.model
        revision = getattr(model_config, "revision", None)
        if os.path.isdir(repo):
            self._path = lambda fname: os.path.join(repo, fname)
        else:
            from huggingface_hub import hf_hub_download

            def _path(fname: str) -> str:
                try:  # already in the HF cache after loading: no network needed
                    return hf_hub_download(repo, fname, revision=revision, local_files_only=True)
                except Exception:
                    return hf_hub_download(repo, fname, revision=revision)

            self._path = _path
        try:
            with open(self._path("model.safetensors.index.json")) as f:
                self.weight_map = json.load(f)["weight_map"]
        except Exception:
            self.weight_map = None  # single-file checkpoint

    def has(self, name: str) -> bool:
        return self.weight_map is None or name in self.weight_map

    def read(self, name: str, index: tuple[slice, ...]):
        from safetensors import safe_open

        fname = self.weight_map[name] if self.weight_map else "model.safetensors"
        with safe_open(self._path(fname), framework="pt", device="cpu") as f:
            return f.get_slice(name)[index]  # reads only the requested bytes


def verify_shards(model, vllm_config, rank: int, tp: int, layer: int, log) -> None:
    import torch

    mc = vllm_config.model_config
    cfg = getattr(mc, "hf_text_config", None) or mc.hf_config
    hidden, n_heads, n_kv = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
    head_dim = getattr(cfg, "head_dim", None) or hidden // n_heads
    inter, vocab = cfg.intermediate_size, cfg.vocab_size

    q_rows = (n_heads // tp) * head_dim  # this GPU's query rows
    if n_kv >= tp:  # KV heads are split across GPUs
        kv_heads, kv_shard = n_kv // tp, rank
    else:  # fewer KV heads than GPUs: vLLM replicates each KV head
        kv_heads, kv_shard = 1, rank // (tp // n_kv)
    kv_rows = kv_heads * head_dim
    i_rows = inter // tp

    params = dict(model.named_parameters())
    reader = CheckpointReader(mc)
    L = f"model.layers.{layer}"
    qkv = params[f"{L}.self_attn.qkv_proj.weight"]
    gate_up = params[f"{L}.mlp.gate_up_proj.weight"]

    def rows(start, n):
        return (slice(start, start + n), slice(None))

    def cols(start, n):
        return (slice(None), slice(start, start + n))

    checks = [
        # (what, tensor on this GPU, name on disk, slice of the disk tensor)
        ("q_proj    -> qkv_proj[q]", qkv[:q_rows],
         f"{L}.self_attn.q_proj.weight", rows(rank * q_rows, q_rows)),
        ("k_proj    -> qkv_proj[k]", qkv[q_rows:q_rows + kv_rows],
         f"{L}.self_attn.k_proj.weight", rows(kv_shard * kv_rows, kv_rows)),
        ("v_proj    -> qkv_proj[v]", qkv[q_rows + kv_rows:q_rows + 2 * kv_rows],
         f"{L}.self_attn.v_proj.weight", rows(kv_shard * kv_rows, kv_rows)),
        ("o_proj    (input columns)", params[f"{L}.self_attn.o_proj.weight"],
         f"{L}.self_attn.o_proj.weight", cols(rank * q_rows, q_rows)),
        ("gate_proj -> gate_up_proj[0]", gate_up[:i_rows],
         f"{L}.mlp.gate_proj.weight", rows(rank * i_rows, i_rows)),
        ("up_proj   -> gate_up_proj[1]", gate_up[i_rows:2 * i_rows],
         f"{L}.mlp.up_proj.weight", rows(rank * i_rows, i_rows)),
        ("down_proj (input columns)", params[f"{L}.mlp.down_proj.weight"],
         f"{L}.mlp.down_proj.weight", cols(rank * i_rows, i_rows)),
        ("input_layernorm (full copy)", params[f"{L}.input_layernorm.weight"],
         f"{L}.input_layernorm.weight", (slice(None),)),
    ]
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        if name in params and reader.has(name):
            local = params[name]
            per_gpu = local.shape[0]  # padded vocab / tp
            start = rank * per_gpu
            n = max(0, min(per_gpu, vocab - start))  # padding rows hold no real token
            checks.append((f"{name.split('.')[-2]} (vocab rows)", local[:n], name, rows(start, n)))

    log(f"comparing this GPU's tensors with the checkpoint (layer {layer}, tp_rank {rank}):")
    all_ok = True
    for label, local, disk_name, index in checks:
        disk = reader.read(disk_name, index).to(local.dtype)
        mine = local.detach().to("cpu")
        same_shape = tuple(mine.shape) == tuple(disk.shape)
        ok = same_shape and torch.equal(mine, disk)
        all_ok &= ok
        extra = ""
        if not ok:
            extra = (f"  max|diff|={(mine.float() - disk.float()).abs().max().item():.3g}"
                     if same_shape else "  SHAPE MISMATCH")
        log(f"  {'OK ' if ok else 'BAD'} {label:<28} GPU {str(tuple(mine.shape)):<13} "
            f"== {disk_name}{fmt_index(index)}{extra}")
    log("all slices match the checkpoint exactly" if all_ok else "SOME SLICES DIFFER")


def show_attention_layers(vllm_config, log) -> None:
    ctx = getattr(vllm_config.compilation_config, "static_forward_context", None)
    if not ctx:
        return
    first = next(iter(ctx))
    layer = ctx[first]
    log(f"attention layers registered for the KV cache: {len(ctx)} (first: '{first}')")
    log(f"  {type(layer).__name__}: num_heads={getattr(layer, 'num_heads', '?')} "
        f"num_kv_heads={getattr(layer, 'num_kv_heads', '?')} "
        f"head_size={getattr(layer, 'head_size', '?')}")


def report(rank, tp, worker, vllm_config, stats, timing, imports, opts, log) -> None:
    import torch

    model = raw_model(worker)
    banner("Step 5: what load_model() produced", rank)
    log(f"model class     : {qualname(model)}")
    with contextlib.suppress(TypeError, OSError):
        log(f"defined in      : {inspect.getsourcefile(type(model))}")
    inner = getattr(model, "model", None)
    if inner is not None:
        log(f"model.model     : {qualname(inner)}")
        with contextlib.suppress(TypeError, OSError):
            log(f"  defined in    : {inspect.getsourcefile(type(inner))}")
    for module, (before, after) in imports.items():
        log(f"imported {module}? before load_model: {before}, after: {after}")
    log(f"load_model took {timing['load_s']:.1f}s; PyTorch allocator grew by "
        f"{gib(timing['alloc_delta'])}, free GPU memory fell by {gib(timing['free_delta'])}")

    n_params = sum(p.numel() for p in model.parameters())
    n_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    log(f"parameters on this GPU: {n_params / 1e9:.2f}B ({gib(n_bytes)})")
    if stats["tensors"]:
        log(f"checkpoint tensors this worker streamed: {stats['tensors']} "
            f"({gib(stats['bytes'])}): the whole checkpoint, not just its half")
    elif not opts.dummy:
        log("(the weight stream was not traced in this vLLM version)")
    if stats["loader_calls"]:
        log(f"layer {opts.layer} qkv_proj.weight_loader calls (shard id, full tensor shape on disk):")
        for shard, shape in stats["loader_calls"]:
            log(f"  shard {shard!r:<5} {shape}")

    log(f"decoder layer {opts.layer} as built on this GPU:")
    with contextlib.suppress(Exception):
        for line in repr(model.model.layers[opts.layer]).splitlines():
            log("  " + line)

    log(f"parameter shapes on this GPU (layer {opts.layer}, embeddings, final norm, head):")
    keep = (f"model.layers.{opts.layer}.", "model.embed_tokens", "model.norm", "lm_head")
    for name, p in model.named_parameters():
        if name.startswith(keep):
            log(f"  {name:<50} {str(tuple(p.shape)):<15} {p.dtype}  {p.device}")

    show_attention_layers(vllm_config, log)

    if opts.dummy:
        log("(--dummy: weights are random, so the checkpoint comparison is skipped)")
    else:
        verify_shards(model, vllm_config, rank, tp, opts.layer, log)
    torch.cuda.synchronize()


def in_rank_order(rank: int, world_size: int, fn, log) -> None:
    """Let ranks print one after another instead of interleaving."""

    def guarded():
        try:
            fn()
        except Exception:
            log("report failed:\n" + traceback.format_exc())

    if world_size == 1:
        guarded()
        return
    try:
        from vllm.distributed import get_world_group

        barrier = get_world_group().barrier  # CPU (gloo) barrier
    except Exception:
        import torch.distributed as dist

        barrier = dist.barrier
    for r in range(world_size):
        if r == rank:
            guarded()
        barrier()


def run_worker(rank: int, world_size: int, vllm_config, init_method: str,
               model_module: str | None, opts: argparse.Namespace) -> None:
    import torch
    from vllm.config import set_current_vllm_config

    log = make_log(rank)
    log(f"pid={os.getpid()} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(unset)')}")
    prepare_process_like_vllm(log)
    watched = [m for m in (model_module, HF_LLAMA_MODULE) if m]

    # vLLM layers read the "current" config while they are built, so the
    # executor's wrapper always sets it around these calls. We do the same.
    with set_current_vllm_config(vllm_config):
        # ---- Step 2: construct --------------------------------------------
        banner("Step 2: Worker(...)", rank)
        worker_cls = resolve_worker_class(vllm_config)
        worker = worker_cls(
            vllm_config=vllm_config,
            local_rank=rank,  # which visible GPU (cuda:<local_rank>) on this machine
            rank=rank,  # global rank; the same number on a single machine
            distributed_init_method=init_method,
            is_driver_worker=(rank == 0),
        )
        log(f"worker class    : {qualname(worker)}")
        log(f"worker.device   : {getattr(worker, 'device', None)}  (no GPU work yet)")
        log(f"model_runner    : {getattr(worker, 'model_runner', None)}")

        # ---- Step 3: init_device ------------------------------------------
        banner("Step 3: worker.init_device()", rank)
        t0 = time.perf_counter()
        worker.init_device()
        log(f"took {time.perf_counter() - t0:.1f}s")
        dev = worker.device
        describe_device(dev, log)
        describe_groups(log)
        log(f"model_runner    : {qualname(worker.model_runner)} (no weights yet)")

        # ---- Step 4: load_model -------------------------------------------
        banner("Step 4: worker.load_model()", rank)
        imports_before = {m: m in sys.modules for m in watched}
        alloc_before = torch.cuda.memory_allocated(dev)
        free_before, _ = torch.cuda.mem_get_info(dev)
        t0 = time.perf_counter()
        with trace_loading(rank, opts.show_tensors, log, opts.layer) as stats:
            worker.load_model()
        timing = {
            "load_s": time.perf_counter() - t0,
            "alloc_delta": torch.cuda.memory_allocated(dev) - alloc_before,
            "free_delta": free_before - torch.cuda.mem_get_info(dev)[0],
        }
        imports = {m: (imports_before[m], m in sys.modules) for m in watched}

        # ---- Step 5: report, one rank at a time ----------------------------
        in_rank_order(
            rank, world_size,
            lambda: report(rank, world_size, worker, vllm_config, stats, timing, imports, opts, log),
            log,
        )

    with contextlib.suppress(Exception):
        from vllm.distributed import cleanup_dist_env_and_memory

        cleanup_dist_env_and_memory()


# ----------------------------------------------------------------------------
# Main: the parent plays the role of the engine core's executor
# ----------------------------------------------------------------------------
def main() -> int:
    opts = parse_args()
    if opts.debug:
        os.environ["VLLM_LOGGING_LEVEL"] = "DEBUG"
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")  # a demo: don't report usage

    log = make_log(None)
    banner("Step 1: build VllmConfig (what the API server does)")
    model = resolve_model(opts.model)
    overrides = None
    if opts.model_code:
        if opts.impl != "auto":
            log("--model-code given: ignoring --impl")
        overrides = setup_model_code(opts, model, log)
    elif opts.impl == "native":
        overrides = {"LlamaForCausalLM": NATIVE_LLAMA_TARGET}
    vllm_config = build_vllm_config(opts, model, overrides, log)
    model_module = registry_entry(vllm_config, log)

    # torch.distributed meeting point for the workers (vLLM picks its own).
    init_method = f"tcp://127.0.0.1:{free_port()}"
    log(f"distributed_init_method     : {init_method}")

    if opts.tp == 1:
        log("tp=1: running the worker inside this process, like UniProcExecutor")
        run_worker(0, 1, vllm_config, init_method, model_module, opts)
        return 0

    import multiprocessing as mp

    ctx = mp.get_context("spawn")  # fresh interpreters, as vLLM uses for `vllm serve`
    procs = [
        ctx.Process(
            target=run_worker,
            args=(r, opts.tp, vllm_config, init_method, model_module, opts),
            name=f"DemoWorker-{r}",
        )
        for r in range(opts.tp)
    ]
    # Start every worker before waiting on any: they block on each other while
    # joining the NCCL group, just like vLLM's MultiprocExecutor.
    for p in procs:
        p.start()
    log("started " + ", ".join(f"{p.name} (pid {p.pid})" for p in procs))

    # If one worker dies, the others would wait forever for it: stop them.
    while any(p.is_alive() for p in procs):
        if any(p.exitcode not in (None, 0) for p in procs):
            log("a worker failed; stopping the others")
            for p in procs:
                if p.is_alive():
                    p.terminate()
            break
        time.sleep(0.5)
    for p in procs:
        p.join()

    failed = [f"{p.name} (exit {p.exitcode})" for p in procs if p.exitcode != 0]
    if failed:
        log("FAILED: " + ", ".join(failed))
        return 1
    log("all workers finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())