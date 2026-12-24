#!/usr/bin/env python3
"""
tp_attention_layer0.py

Tensor parallelism (TP) by hand: run Llama 3.1 8B's token embedding and the
self-attention block of layer 0 split across GPUs, the way vLLM splits them,
using plain PyTorch and torch.distributed. Rank 0 then recomputes everything
on one GPU with the full weights and compares.

Run with one process per GPU, started by torchrun:

  CUDA_VISIBLE_DEVICES=14,15 torchrun --nproc-per-node 2 tp_attention_layer0.py \\
      --weights ~/models/llama_3_1_8b/weights --prompt "The capital of France is"

What every rank r does (with 2 GPUs, r = 0 or 1):

  step  operation                    split                          communication
  ----  ---------------------------  -----------------------------  ---------------
   3    tokenize                     rank 0 only                    broadcast ids
   4    embedding lookup             vocab rows (vocab-parallel)    all-reduce #1
   5    input RMSNorm                replicated (same on all)       none
   6    x @ [W_q|W_k|W_v]^T          output rows (column-parallel)  none
   7    RoPE on q and k              by head                        none
   8    causal GQA attention         by head                        none
   9    attn @ W_o^T                 input columns (row-parallel)   all-reduce #2
  10    residual add                 replicated                     none
  11    check against 1-GPU run      rank 0                         (gather, check only)

Options: --dtype float32 shows that the TP/1-GPU differences are only rounding;
--token-ids 128000,791,... skips the tokenizer; --cpu runs on CPU with gloo.

Needs: torch, safetensors, and `tokenizers` for --prompt (pip install tokenizers).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open

LAYER = 0
# "<|begin_of_text|>The capital of France is" in Llama 3's tokenizer; used only
# if the `tokenizers` package is missing and no --token-ids are given.
FALLBACK_IDS = [128000, 791, 6864, 315, 9822, 374]


# ----------------------------------------------------------------------------
# Printing: every rank computes, rank 0 prints (in rank order)
# ----------------------------------------------------------------------------
class Printer:
    def __init__(self, rank: int, world_size: int):
        self.rank, self.world_size = rank, world_size

    def section(self, title: str) -> None:
        if self.rank == 0:
            print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)

    def common(self, *lines: str) -> None:
        """Something that is the same on every rank: print it once."""
        if self.rank == 0:
            for line in lines:
                print(line, flush=True)

    def per_rank(self, *lines: str) -> None:
        """Something that differs by rank: gather it and print in rank order.
        (This gather is only for printing; it is not part of TP.)"""
        gathered: list = [None] * self.world_size
        dist.all_gather_object(gathered, list(lines))
        if self.rank == 0:
            for r, rank_lines in enumerate(gathered):
                for line in rank_lines:
                    print(f"  [rank {r}] {line}", flush=True)


COMM_LOG: list[tuple[str, str, tuple, int]] = []


def all_reduce_sum(t: torch.Tensor, what: str) -> torch.Tensor:
    """The TP communication step: every rank ends up with the elementwise sum."""
    COMM_LOG.append(("all_reduce(SUM)", what, tuple(t.shape), t.numel() * t.element_size()))
    # NOTE: sum element-wise
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


def broadcast(t: torch.Tensor, what: str) -> torch.Tensor:
    COMM_LOG.append(("broadcast(src=0)", what, tuple(t.shape), t.numel() * t.element_size()))
    dist.broadcast(t, src=0)
    return t


def mib(t: torch.Tensor) -> str:
    return f"{t.numel() * t.element_size() / 2**20:7.1f} MiB"


def head4(t: torch.Tensor) -> str:
    return "[" + ", ".join(f"{v:+.4f}" for v in t.flatten()[:4].float().tolist()) + ", ...]"


# ----------------------------------------------------------------------------
# Checkpoint and config
# ----------------------------------------------------------------------------
class Checkpoint:
    """Reads only the requested rows/columns of a tensor from the safetensors files."""

    def __init__(self, weights_path: Path):
        index = weights_path / "model.safetensors.index.json"
        self.weights_path = weights_path
        self.weight_map = json.loads(index.read_text())["weight_map"] if index.exists() else None

    def _file(self, name: str) -> Path:
        return self.weights_path / (self.weight_map[name] if self.weight_map else "model.safetensors")

    def shape(self, name: str) -> tuple[int, ...]:
        with safe_open(self._file(name), framework="pt") as f:
            return tuple(f.get_slice(name).get_shape())

    def read(self, name: str, *, rows=None, cols=None, device="cpu", dtype=None) -> torch.Tensor:
        with safe_open(self._file(name), framework="pt") as f:
            sl = f.get_slice(name)
            # slice(None) returns slice(None, None, None)
            # [slice(None)] * 2 returns [slice(None, None, None), slice(None, None, None)]
            index = [slice(None)] * len(sl.get_shape())
            if rows is not None:
                index[0] = slice(*rows)
            if cols is not None:
                index[1] = slice(*cols)
            t = sl[tuple(index)]
        return t.to(device=device, dtype=dtype or t.dtype)


def load_config(weights_path: Path) -> dict:
    cfg = json.loads((weights_path / "config.json").read_text())
    hidden_size, n_heads = cfg["hidden_size"], cfg["num_attention_heads"]
    if cfg.get("attention_bias", False):
        raise SystemExit("this script assumes no attention bias (true for Llama 3.1)")
    return dict(
        hidden_size=hidden_size,
        n_heads=n_heads,
        n_kv_heads=cfg.get("num_key_value_heads", n_heads),
        head_dim=cfg.get("head_dim") or hidden_size // n_heads,
        vocab_size=cfg["vocab_size"],
        eps=cfg.get("rms_norm_eps", 1e-5),
        theta=cfg.get("rope_theta", 10000.0),
        rope_scaling=cfg.get("rope_scaling"),
    )


def load_tokenizer(weights_path: Path):
    try:
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(weights_path / "tokenizer.json"))
    except Exception:
        return None


# ----------------------------------------------------------------------------
# The math (identical code is used for the TP run and the 1-GPU reference)
# ----------------------------------------------------------------------------
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return weight * xf.to(x.dtype)


def rope_inv_freq(head_dim: int, theta: float, scaling: dict | None) -> torch.Tensor:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    kind = (scaling or {}).get("rope_type", (scaling or {}).get("type"))
    if kind == "llama3":  # Llama 3.1's long-context frequency scaling
        factor = scaling["factor"]
        low, high = scaling["low_freq_factor"], scaling["high_freq_factor"]
        old_len = scaling["original_max_position_embeddings"]
        wavelen = 2 * math.pi / inv_freq
        scaled = torch.where(wavelen > old_len / low, inv_freq / factor, inv_freq)
        smooth = (old_len / wavelen - low) / (high - low)
        smoothed = (1 - smooth) * scaled / factor + smooth * scaled
        medium = (wavelen >= old_len / high) & (wavelen <= old_len / low)
        inv_freq = torch.where(medium, smoothed, scaled)
    return inv_freq


def rope_cos_sin(positions: torch.Tensor, inv_freq: torch.Tensor, dtype: torch.dtype):
    freqs = torch.outer(positions.float(), inv_freq.to(positions.device))  # (T, head_size/2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (T, head_size)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (T, heads, head_size). Rotates each head on its own: no data from other heads."""
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos[:, None, :] + rotated * sin[:, None, :]


def causal_gqa_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    """
    q: (T, query_heads, head_size); k, v: (T, kv_heads, head_size). Query head h uses KV head h // (query_heads/kv_heads).
    Returns the output (T, query_heads, head_size) and the attention weights (query_heads, T, T).
    """
    T, query_heads, head_size = q.shape
    # k.shape[1]: kv_heads
    group = query_heads // k.shape[1]
    k = k.repeat_interleave(group, dim=1)                      # (T, query_heads, head_size)
    v = v.repeat_interleave(group, dim=1)                      # (T, query_heads, head_size)

    # Put heads first, so matmul treats them as a batch dimension
    q = q.transpose(0, 1)                                      # (query_heads, T, head_size)
    k = k.transpose(0, 1)                                      # (query_heads, T, head_size)
    v = v.transpose(0, 1)                                      # (query_heads, T, head_size)

    kT = k.transpose(-2, -1)                                   # (query_heads, head_size, T)

    # (query_heads, T, head_size) @ (query_heads, head_size, T) -> (query_heads, T, T)
    scores = torch.matmul(q.float(), kT.float()) / math.sqrt(head_size)

    # triu(1) excludes the main diagonal: do not mask elements on and below the main diagonal
    mask = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
    probs = scores.masked_fill(mask, -torch.inf).softmax(dim=-1)

    # (query_heads, T, T) @ (query_heads, T, head_size) -> (query_heads, T, head_size)
    out = torch.matmul(probs.to(v.dtype), v)
    out = out.transpose(0, 1)                                  # back to (T, query_heads, head_size)
    return out, probs


def gather_last_dim(t: torch.Tensor, world_size: int) -> torch.Tensor:
    """Concatenate every rank's tensor along the last dim (for checking only)."""
    parts = [torch.empty_like(t) for _ in range(world_size)]
    dist.all_gather(parts, t.contiguous())
    return torch.cat(parts, dim=-1)


def compare(tp: torch.Tensor, ref: torch.Tensor) -> str:
    if tp.shape != ref.shape:
        return f"SHAPE MISMATCH {tuple(tp.shape)} vs {tuple(ref.shape)}"
    if torch.equal(tp, ref):
        return "identical"
    a, b = tp.float(), ref.float()
    max_diff = (a - b).abs().max().item()
    cos = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    return f"max|diff| {max_diff:.2e} (max|value| {b.abs().max().item():.2e}), cosine {cos:.8f}"


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default="~/models/llama_3_1_8b/weights",
                   help="folder with config.json, tokenizer.json and *.safetensors")
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--token-ids", help="comma-separated ids; skips the tokenizer")
    p.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    p.add_argument("--cpu", action="store_true", help="run on CPU with the gloo backend")
    p.add_argument("--no-reference", action="store_true", help="skip the 1-GPU comparison")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    weights_path = Path(args.weights).expanduser()
    dtype = getattr(torch, args.dtype)

    # torchrun sets these; the defaults let `python tp_attention_layer0.py` run as TP=1.
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29511")
    rank = int(os.environ.setdefault("RANK", "0"))
    world_size = int(os.environ.setdefault("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    use_cuda = torch.cuda.is_available() and not args.cpu
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dist.init_process_group("nccl", device_id=device)
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo")
    P = Printer(rank, world_size)

    # ---- 0. Setup ------------------------------------------------------------
    P.section("0. Setup: one process per GPU")
    P.common(f"world_size={world_size}  backend={dist.get_backend()}  dtype={args.dtype}")
    where = str(device)
    if use_cuda:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        physical = visible[local_rank] if local_rank < len(visible) and visible[0] else local_rank
        where += f" = physical GPU {physical} ({torch.cuda.get_device_name(device)})"
    P.per_rank(f"pid {os.getpid()}, rank {rank}, {where}")

    # ---- 1. How the work is split ------------------------------------------
    cfg = load_config(weights_path)
    hidden_size, n_heads, n_kv_heads, head_size, vocab_size = cfg["hidden_size"], cfg["n_heads"], cfg["n_kv_heads"], cfg["head_dim"], cfg["vocab_size"]
    for what, n in (("query heads", n_heads), ("KV heads", n_kv_heads), ("vocab rows", vocab_size)):
        if n % world_size:
            raise SystemExit(f"{what} ({n}) must divide evenly by world_size ({world_size})")
    query_heads, kv_heads, group = n_heads // world_size, n_kv_heads // world_size, n_heads // n_kv_heads
    q_size, kv_size, vocab_rows = query_heads * head_size, kv_heads * head_size, vocab_size // world_size
    v0 = rank * vocab_rows

    P.section("1. How the work is split")
    P.common(
        f"model: hidden_size={hidden_size}, {n_heads} query heads, {n_kv_heads} KV heads, head_dim={head_size}, vocab_size={vocab_size}",
        f"GQA: query head h reads KV head h // {group}", 
        "Splitting query heads and KV heads by the same ratio keeps every query head",
        "on the GPU that holds its KV head.",
    )

    # 32: space
    #  0: empty
    padding_char = chr(32) if rank == 0 else chr(0)
    P.per_rank(
        f"query heads {padding_char}{rank * query_heads}-{(rank + 1) * query_heads - 1}, KV heads {rank * kv_heads}-{(rank + 1) * kv_heads - 1}, "
        f"vocab rows {v0}-{v0 + vocab_rows - 1}"
    )

    # ---- 2. Load this rank's shards ----------------------------------------
    ckpt = Checkpoint(weights_path)
    L = f"model.layers.{LAYER}"
    P.section("2. Load this rank's weight shards (only these bytes are read from disk)")
    
    # NOTE: model.embed_tokens.weight has shape = (vocab_size=128256, hidden_size=4096)
    # vocab_rows = vocab_size // world_size
    # v0 = rank * vocab_rows
    # embed.shape = [vocab_rows, hidden_size]
    embed = ckpt.read("model.embed_tokens.weight", rows=(v0, v0 + vocab_rows), device=device, dtype=dtype)

    # wn.shape = [hidden_size]
    wn = ckpt.read(f"{L}.input_layernorm.weight", device=device, dtype=dtype)

    # NOTE: all weight tensors are stored as [output_size, input_size]
    # Later we compute y = x @ W.T
    # x.shape = [input_size]
    # W.shape = [output_size, input_size]
    # => We must split W by rows

    # W.shape = [output_size = 4096, input_size is hidden_size (4096)]
    wq = ckpt.read(f"{L}.self_attn.q_proj.weight", rows=(rank * q_size, (rank + 1) * q_size), device=device, dtype=dtype)

    # W.shape = [output_size = 1024, input_size is hidden_size (4096)]
    wk = ckpt.read(f"{L}.self_attn.k_proj.weight", rows=(rank * kv_size, (rank + 1) * kv_size), device=device, dtype=dtype)
    wv = ckpt.read(f"{L}.self_attn.v_proj.weight", rows=(rank * kv_size, (rank + 1) * kv_size), device=device, dtype=dtype)

    # vLLM's fused qkv_proj shard
    # w_qkv.shape = [query_heads + 2 * kv_heads, hidden_size]
    w_qkv = torch.cat([wq, wk, wv], dim=0)
    del wq, wk, wv

    P.common(f"w_qkv.shape = {w_qkv.shape}\n")

    # Later we compute y = x @ W.T
    # x.shape = [partial_input_size]
    # Because W.shape = [4096, input_size], we must split it by columns, not by rows
    wo = ckpt.read(f"{L}.self_attn.o_proj.weight", cols=(rank * q_size, (rank + 1) * q_size), device=device, dtype=dtype)

    def shard_row(name: str, full: str, how: str, t: torch.Tensor) -> str:
        return f"{name:<16} {full:<32} {how:<32} -> {str(tuple(t.shape)):<13} {mib(t)}"

    q_full = ckpt.shape(f"{L}.self_attn.q_proj.weight")
    kv_full = ckpt.shape(f"{L}.self_attn.k_proj.weight")
    P.common(f"  {'':<9}{'tensor':<16} {'full shape on disk':<32} {'part this rank reads':<32}    this rank's shard")
    P.per_rank(
        shard_row("embed_tokens", str(ckpt.shape("model.embed_tokens.weight")), f"rows {v0}:{v0 + vocab_rows}", embed),
        shard_row("input_layernorm", str(tuple(wn.shape)), "all (replicated)", wn),
        shard_row("q|k|v -> qkv", f"{q_full} + 2x{kv_full}",
                  f"q rows {rank * q_size}:{(rank + 1) * q_size}, k/v {rank * kv_size}:{(rank + 1) * kv_size}", w_qkv),
        shard_row("o_proj", str(ckpt.shape(f"{L}.self_attn.o_proj.weight")), f"cols {rank * q_size}:{(rank + 1) * q_size}", wo),
    )
    P.common(f"\nqkv shard = {q_size} q rows + {kv_size} k rows + {kv_size} v rows stacked: vLLM's fused qkv_proj.")

    # ---- 3. Tokens ------------------------------------------------------------
    P.section("3. Tokens: tokenized on rank 0, broadcast to every rank")
    tokenizer = load_tokenizer(weights_path)
    if rank == 0:
        if args.token_ids:
            ids = [int(i) for i in args.token_ids.split(",")]
        elif tokenizer is not None:
            ids = tokenizer.encode(args.prompt).ids  # Llama 3 adds <|begin_of_text|> itself
        else:
            ids = FALLBACK_IDS
            print("  (tokenizers not installed: using fallback ids for the default prompt)")
        if max(ids) >= vocab_size:
            raise SystemExit(f"token id {max(ids)} is outside the vocabulary ({vocab_size})")

    # NOTE: create a tensor with only 1 element
    n = torch.tensor([len(ids) if rank == 0 else 0], device=device)
    broadcast(n, "number of tokens")

    # All ranks should have the same number of tokens
    T = int(n.item())

    token_ids = torch.tensor(ids, device=device) if rank == 0 else torch.empty(T, dtype=torch.long, device=device)
    broadcast(token_ids, "token ids")

    def tok_str(i: int) -> str:
        return repr(tokenizer.decode([i], skip_special_tokens=False)) if tokenizer is not None else str(i)

    P.common(f"{T} tokens: " + " ".join(f"{i}:{tok_str(i)}" for i in token_ids.tolist()))
    P.per_rank(f"received ids {token_ids.tolist()}")

    # ---- 4. Vocab-parallel embedding  [all-reduce #1] ----------------------
    P.section("4. Vocab-parallel embedding  [all-reduce #1]")
    """
    The key reason for doing vocab-parallel embedding is GPU memory. 
    The embedding table is one of the largest single weights in the model, 
    and splitting it means each GPU stores only part of it. 
    
    Speed isn't the reason: the lookup only copies 6 rows, so there is almost no computation to share.

    For an 8B model the saving is modest. It grows with larger models: Llama 3.1 405B has the same vocabulary but a hidden size of 16,384, so each table is about 4.2 GB.
    """

    # NOTE: owned_ids will be a boolean tensor
    owned_ids: torch.Tensor = (token_ids >= v0) & (token_ids < v0 + vocab_rows)

    # clamp(a, b) forces each value into range [0, vocab_rows - 1]: 
    # anything below 0 becomes 0, and anything above 64127 becomes 64127.
    local_ids = (token_ids - v0).clamp(0, vocab_rows - 1)

    # NOTE: 
    # owned_ids[:, None] adds a new dimension of size 1, turning owned_ids from shape (T,) into (T, 1). The values don't change.
    #   - `:` keeps everything in the first dimension.
    #   -  `None` inserts a new dimension of size 1 at that position.
    mask = ~owned_ids[:, None]

    # zero rows for tokens not owned
    # embed[local_ids] is a tensor, where each row is a embed[id] for id in local_ids
    # masked_fill broadcasts the second dimension so that the shape of `embed[local_ids]` matches with the shape of `mask`
    # x.shape = [T, hidden_size]
    x = embed[local_ids].masked_fill(mask, 0)

    P.per_rank(f"owns {int(owned_ids.sum())} of {T} tokens (mask {owned_ids.int().tolist()}); "
               f"row sums before all-reduce: {[round(v, 3) for v in x.float().sum(-1).tolist()]}")

    # After this call, every rank holds the same full x of shape (6, 4096), with the real embedding for all 6 tokens.
    # In this step, x also exactly matches what a single GPU would compute. 
    # Each token's row is real on one rank and zero on the others, so the sum is only value + 0, which has no rounding error. 
    # That is why step 11 should report identical for "embedding x".
    all_reduce_sum(x, "embedding (vocab-parallel)")

    P.per_rank(f"after all-reduce: x {tuple(x.shape)}, row sums {[round(v, 3) for v in x.float().sum(-1).tolist()]}")
    P.common("Each token's row came from exactly one rank; the others added zeros.")

    # ---- 5. Input RMSNorm (replicated) ---------------------------------------
    P.section("5. Input RMSNorm: replicated, every rank computes the same thing")

    # [hidden_size] * [T, hidden_size]
    h = rms_norm(x, wn, cfg["eps"])
    P.per_rank(f"h {tuple(h.shape)}, checksum {h.float().sum().item():.6f}")

    # ---- 6. Column-parallel QKV projection ---------------------------------
    P.section("6. Column-parallel q/k/v projection: no communication")
    """
    Since w_qkv will be transposed to turn its rows into columns and
    each rank operates on its own columns, so this step is called "Column-parallel q/k/v projection".
    Column-parallel doesn't require all-reduce.
    """

    # h.shape       = [6, 4096]    <=> [T,                   input_size]
    # w_qkv.shape   = [3072, 4096] <=> [partial_output_size, input_size]
    # w_qkv.T.shape = [4096, 3072] <=> [input_size, partial_output_size]
    # [T, input_size] @ [input_size, partial_output_size] = [T, partial_output_size]
    qkv = h @ w_qkv.T
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q = q.reshape(T, query_heads, head_size)
    k = k.reshape(T, kv_heads,    head_size)
    v = v.reshape(T, kv_heads,    head_size)
    P.per_rank(f"h {tuple(h.shape)} @ W_qkv_shard^T {tuple(w_qkv.T.shape)} -> {tuple(qkv.shape)} "
               f"-> q {tuple(q.shape)}, k {tuple(k.shape)}, v {tuple(v.shape)}")
    P.common("Each output column needs all of h (which every rank has) and one weight row",
             "(which only this rank has), so no data has to move.")

    # ---- 7. RoPE ---------------------------------------------------------------
    P.section("7. RoPE on this rank's heads: no communication")
    inv_freq = rope_inv_freq(head_size, cfg["theta"], cfg["rope_scaling"])
    cos, sin = rope_cos_sin(torch.arange(T, device=device), inv_freq, dtype)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)
    kv_bytes = 2 * kv_heads * head_size * x.element_size()
    P.common(f"rope_theta={cfg['theta']}, rope_scaling={cfg['rope_scaling']}")
    P.per_rank(f"rotated q {tuple(q.shape)} and k {tuple(k.shape)}; this rank's KV cache would hold "
               f"{kv_bytes} bytes per token per layer (K and V for {kv_heads} heads x {head_size}), "
               f"out of {2 * n_kv_heads * head_size * x.element_size()} for all {n_kv_heads} KV heads")

    # ---- 8. Causal GQA attention -------------------------------------------
    P.section("8. Causal self-attention on this rank's heads: no communication")
    # attn.shape = (T, query_heads, head_size)
    attn, probs = causal_gqa_attention(q, k, v)
    attn = attn.reshape(T, q_size)

    last = probs[0, -1]  # first local head, last token
    top = last.topk(min(3, T))
    peek = ", ".join(f"pos {p} {tok_str(int(token_ids[p]))} {w:.2f}" for w, p in zip(top.values.tolist(), top.indices.tolist()))
    P.per_rank(
        f"{query_heads} query heads share {kv_heads} KV heads (groups of {group}) -> attention output {tuple(attn.shape)}",
        f"global head {rank * query_heads}: last token attends most to {peek}",
    )

    # ---- 9. Row-parallel o_proj  [all-reduce #2] ---------------------------
    P.section("9. Row-parallel o_proj  [all-reduce #2]")
    """
    wo.T turns its columns into rows, this step is called "Row-parallel o_proj"
    Row-parallel requires all-reduce because y = x @ W.T is just a partial sum.
    """

    # NOTE:
    # wo.shape = [4096, q_size]
    # [T, q_size] @ [q_size, 4096] = [T, 4096]
    out = attn @ wo.T

    P.per_rank(f"attn {tuple(attn.shape)} @ W_o_shard^T {tuple(wo.T.shape)} -> partial {tuple(out.shape)}; "
               f"token 0 partial {head4(out[0])}")
    P.common("Each rank used only its half of the input columns, so each result is a",
             "partial sum. Adding the partials gives the real output:")

    # Element-wise sum `out` tensors
    # After this, `out` tensor is identical across ranks
    all_reduce_sum(out, "o_proj output (row-parallel)")

    P.per_rank(f"after all-reduce: token 0 {head4(out[0])}")

    # ---- 10. Residual ------------------------------------------------------------
    P.section("10. Residual: x + attention output (replicated)")
    y = x + out
    P.per_rank(f"y {tuple(y.shape)}, checksum {y.float().sum().item():.6f}")
    P.common("This is layer 0's attention block output; next would come the MLP,",
             "split the same way (gate/up column-parallel, down row-parallel, all-reduce #3).")

    # ---- 11. Check against a 1-GPU run ----------------------------------------
    if not args.no_reference:
        P.section("11. Check: rank 0 recomputes everything on one GPU with full weights")
        # Collect the per-rank pieces on every rank (for checking only; not TP).
        q_all = gather_last_dim(q.reshape(T, -1), world_size)
        k_all = gather_last_dim(k.reshape(T, -1), world_size)
        v_all = gather_last_dim(v.reshape(T, -1), world_size)
        attn_all = gather_last_dim(attn, world_size)
        if rank == 0:
            emb_name = "model.embed_tokens.weight"
            x_ref = torch.cat([ckpt.read(emb_name, rows=(i, i + 1), device=device, dtype=dtype)
                               for i in token_ids.tolist()])
            Wq = ckpt.read(f"{L}.self_attn.q_proj.weight", device=device, dtype=dtype)
            Wk = ckpt.read(f"{L}.self_attn.k_proj.weight", device=device, dtype=dtype)
            Wv = ckpt.read(f"{L}.self_attn.v_proj.weight", device=device, dtype=dtype)
            Wo = ckpt.read(f"{L}.self_attn.o_proj.weight", device=device, dtype=dtype)
            h_ref = rms_norm(x_ref, wn, cfg["eps"])
            q_ref = apply_rope((h_ref @ Wq.T).reshape(T, n_heads, head_size), cos, sin)
            k_ref = apply_rope((h_ref @ Wk.T).reshape(T, n_kv_heads, head_size), cos, sin)
            v_ref = (h_ref @ Wv.T).reshape(T, n_kv_heads, head_size)
            attn_ref, _ = causal_gqa_attention(q_ref, k_ref, v_ref)
            attn_ref = attn_ref.reshape(T, -1)
            out_ref = attn_ref @ Wo.T
            y_ref = x_ref + out_ref
            rows = [
                ("embedding x", x, x_ref),
                ("q after RoPE (all heads)", q_all, q_ref.reshape(T, -1)),
                ("k after RoPE (all heads)", k_all, k_ref.reshape(T, -1)),
                ("v (all heads)", v_all, v_ref.reshape(T, -1)),
                ("attention output", attn_all, attn_ref),
                ("o_proj output", out, out_ref),
                ("residual output y", y, y_ref),
            ]
            for name, a, b in rows:
                print(f"  {name:<26} {compare(a, b)}", flush=True)
            if dtype == torch.bfloat16:
                print("  Small differences are rounding, not logic: in bfloat16 each rank rounds\n"
                      "  its partial sum before the all-reduce adds them, while one big matmul\n"
                      "  rounds once at the end. Run with --dtype float32 to watch them shrink.",
                      flush=True)

    # ---- 12. Communication summary --------------------------------------------
    P.section("12. Communication this rank took part in (TP only)")
    if rank == 0:
        for op, what, shape, nbytes in COMM_LOG:
            print(f"  {op:<17} {what:<30} {str(shape):<12} {nbytes:>9,} bytes", flush=True)
        print(f"  Per layer, vLLM does two all-reduces like #2 (after o_proj and after the\n"
              f"  MLP's down_proj): {T} tokens x {hidden_size} x {x.element_size()} bytes = {T * hidden_size * x.element_size():,} bytes each.",
              flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
