#!/usr/bin/env python3
"""
vllm_layer0_attention.py

Run ONE attention operation -- layer 0 of Llama 3.1 8B -- the way vLLM 0.35 runs
it, on a real paged KV cache, and check every step against plain PyTorch.

What you can watch, step by step:
  * the scheduler side (vllm/v1/core): block pool, per-request block tables,
    a token budget that causes chunked prefill, decode, finished requests
    returning their blocks, and a late request reusing them
  * the per-step metadata vLLM builds for attention (FlashAttentionMetadata):
    query_start_loc, seq_lens, block_table, slot_mapping, max_query_len, max_seq_len
  * LlamaAttention.forward for layer 0 (vllm/model_executor/models/llama.py):
        qkv = qkv_proj(h); q, k, v = qkv.split(...); q, k = rope(positions, q, k)
        out = attn(q, k, v); out = o_proj(out)
  * inside attn, the two kernels FlashAttentionImpl calls
    (vllm/v1/attention/backends/flash_attn.py):
        1. reshape_and_cache_flash  -- write this step's K/V into their slots
        2. flash_attn_varlen_func   -- attention that reads K/V via the block table
  * vLLM 0.35's KV cache layout, per layer:
        kv_cache : [num_blocks, num_kv_heads, block_size, 2 * head_size]
        key_cache, value_cache = kv_cache.transpose(1, 2).split(head_size, dim=-1)
        (each a strided view shaped [num_blocks, block_size, num_kv_heads, head_size])

Each step's attention output is computed three ways and compared:
  (a) vLLM's kernels                                   (needs vllm + a GPU)
  (b) the same algorithm in plain PyTorch, reading the paged cache through the
      block table, exactly as the kernel must
  (c) ordinary causal attention over a contiguous K/V history (ground truth)
It also checks that a plain-PyTorch cache write puts every byte where vLLM's
reshape_and_cache_flash put it.

Usage
  # real weights: a local HF-format folder, or a hub id you have access to
  python vllm_layer0_attention.py --model custom_models/llama_3_1_8b

Only layer 0's weights are read (embed_tokens, input_layernorm, q/k/v/o_proj).
Written against the vLLM 0.35.0 source. On an L20 (SM 8.9) vLLM uses
FlashAttention 2; FA3 needs Hopper (SM 9.0) and FA4 Blackwell (SM 10.x).
"""

import argparse
import json
import math
import os
from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def banner(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


# =============================================================================
# 1. Model config and layer-0 weights
# =============================================================================
@dataclass
class LlamaConfig:
    hidden_size: int = 4096
    num_heads: int = 32          # query heads (vLLM: num_heads)
    num_kv_heads: int = 8        # GQA: 4 query heads per KV head
    head_size: int = 128
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0
    rope_scaling: dict | None = field(default_factory=lambda: {
        "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
        "high_freq_factor": 4.0, "original_max_position_embeddings": 8192})
    vocab_size: int = 128256

    @classmethod
    def from_json(cls, path: str) -> "LlamaConfig":
        c = json.load(open(path))
        heads = c["num_attention_heads"]
        return cls(hidden_size=c["hidden_size"], num_heads=heads,
                   num_kv_heads=c.get("num_key_value_heads", heads),
                   head_size=c.get("head_dim") or c["hidden_size"] // heads,
                   rms_norm_eps=c["rms_norm_eps"], rope_theta=c.get("rope_theta", 10000.0),
                   rope_scaling=c.get("rope_scaling"), vocab_size=c["vocab_size"])

    @property
    def q_size(self) -> int:   # 32 * 128 = 4096 columns of qkv
        return self.num_heads * self.head_size

    @property
    def kv_size(self) -> int:  # 8 * 128 = 1024 columns each for k and v
        return self.num_kv_heads * self.head_size


LAYER0_TENSORS = {
    "embed": "model.embed_tokens.weight",                   # [vocab, 4096]
    "norm": "model.layers.0.input_layernorm.weight",        # [4096]
    "q": "model.layers.0.self_attn.q_proj.weight",          # [4096, 4096]
    "k": "model.layers.0.self_attn.k_proj.weight",          # [1024, 4096]
    "v": "model.layers.0.self_attn.v_proj.weight",          # [1024, 4096]
    "o": "model.layers.0.self_attn.o_proj.weight",          # [4096, 4096]
}


def model_file(model: str, filename: str) -> str:
    assert os.path.exists(model), f"{model} does not exist!"
    return os.path.join(model, filename)


def load_layer0(model: str, device, dtype) -> dict:
    """Read only the layer-0 tensors from the safetensors shards."""
    from safetensors import safe_open
    try:
        weight_map = json.load(open(model_file(model, "model.safetensors.index.json")))["weight_map"]
    except Exception:
        weight_map = {name: "model.safetensors" for name in LAYER0_TENSORS.values()}
    by_file: dict[str, list] = {}
    for key, name in LAYER0_TENSORS.items():
        by_file.setdefault(weight_map[name], []).append((key, name))
    w = {}
    for fname, items in by_file.items():
        with safe_open(model_file(model, fname), framework="pt") as f:
            for key, name in items:
                w[key] = f.get_tensor(name).to(device=device, dtype=dtype)
    return w


class Tokenizer:
    """Llama 3 tokenizer from tokenizer.json (adds <|begin_of_text|>), or a toy
    word-level stand-in for --random-weights."""

    def __init__(self, model: str | None, vocab_size: int):
        self.vocab_size = vocab_size
        self.tok = None
        if model is not None:
            from tokenizers import Tokenizer as HFTokenizer
            self.tok = HFTokenizer.from_file(model_file(model, "tokenizer.json"))

    def encode(self, text: str) -> list[int]:
        if self.tok is not None:
            return self.tok.encode(text).ids
        return [1] + [sum(map(ord, w)) * 31 % self.vocab_size for w in text.split()]


# =============================================================================
# 2. The non-attention pieces of LlamaAttention, in plain PyTorch
# =============================================================================
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """vLLM RMSNorm: normalize in fp32, cast back, multiply by the weight."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return xf.to(x.dtype) * weight


class Llama3RoPE:
    """Rotary embedding with Llama 3.1's frequency scaling, NeoX style (the
    rotate-half form vLLM uses for Llama: is_neox_style=True).
    Mirrors vllm/model_executor/layers/rotary_embedding/llama3_rope.py."""

    def __init__(self, cfg: LlamaConfig, device):
        D = cfg.head_size
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, D, 2, dtype=torch.float) / D))
        rs = cfg.rope_scaling
        if rs and rs.get("rope_type", rs.get("type")) == "llama3":
            factor, lo, hi = rs["factor"], rs["low_freq_factor"], rs["high_freq_factor"]
            old = rs["original_max_position_embeddings"]
            wave = 2 * math.pi / inv
            smooth = (old / wave - lo) / (hi - lo)
            inv = torch.where(wave < old / hi, inv,                       # high freq: keep
                  torch.where(wave > old / lo, inv / factor,              # low freq: / 8
                              (1 - smooth) * inv / factor + smooth * inv))  # blend
        self.inv_freq = inv.to(device)  # [D/2]

    def __call__(self, positions, q, k):
        """q: [T, num_heads, D], k: [T, num_kv_heads, D]; rotate by position."""
        freqs = positions.float()[:, None] * self.inv_freq[None, :]  # [T, D/2]
        cos, sin = freqs.cos()[:, None, :], freqs.sin()[:, None, :]

        def rotate(x):
            x1, x2 = x.float().chunk(2, dim=-1)
            return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)

        return rotate(q), rotate(k)


# =============================================================================
# 3. Scheduler side: block pool, requests, per-step metadata (all CPU)
# =============================================================================
class BlockPool:
    """Free list of physical block ids. The cache memory itself never changes."""

    def __init__(self, num_blocks: int):
        self.free = deque(range(num_blocks))

    def allocate(self, n: int) -> list[int]:
        return [self.free.popleft() for _ in range(n)]

    def release(self, ids: list[int]) -> None:
        self.free.extend(ids)


@dataclass
class Request:
    req_id: str
    all_token_ids: list[int]     # prompt + continuation (fed back during "decode")
    num_prompt_tokens: int
    arrive_after: str | None = None  # becomes schedulable once this request finishes
    num_tokens: int = 0          # tokens known so far (prompt, then +1 per step)
    num_computed_tokens: int = 0  # tokens whose K/V are in the cache
    block_ids: list[int] = field(default_factory=list)  # this request's block table
    hist_k: list = field(default_factory=list)  # reference: contiguous K history
    hist_v: list = field(default_factory=list)

    def __post_init__(self):
        self.num_tokens = self.num_prompt_tokens


@dataclass
class StepMetadata:
    """What vLLM's FlashAttentionMetadataBuilder produces for one step."""
    req_ids: list[str]
    input_ids: torch.Tensor        # [T]          int64
    positions: torch.Tensor        # [T]          int64
    query_start_loc: torch.Tensor  # [R + 1]      int32  (FlashAttention: cu_seqlens_q)
    seq_lens: torch.Tensor         # [R]          int32  (FlashAttention: seqused_k)
    block_table: torch.Tensor      # [R, max_num_blocks_per_req] int32 (rows of a static buffer)
    slot_mapping: torch.Tensor     # [T]          int64
    max_query_len: int
    max_seq_len: int
    num_actual_tokens: int


class Scheduler:
    """A small version of vLLM v1's scheduler: one token budget per step,
    running requests first, then waiting ones; no prefill/decode phases, each
    request simply gets the next chunk of tokens it hasn't computed yet."""

    def __init__(self, num_blocks, block_size, max_num_batched_tokens, max_model_len,
                 max_num_reqs, device):
        self.pool = BlockPool(num_blocks)
        self.block_size = block_size
        self.budget = max_num_batched_tokens
        self.max_blocks_per_req = cdiv(max_model_len, block_size)
        # static GPU buffer, like the model runner's persistent block table
        self.block_table_buf = torch.zeros(max_num_reqs, self.max_blocks_per_req,
                                           dtype=torch.int32, device=device)
        self.device = device
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.finished: set[str] = set()

    def add(self, req: Request) -> None:
        self.waiting.append(req)

    def _allocate_slots(self, req: Request, num_new: int) -> bool:
        need = cdiv(req.num_computed_tokens + num_new, self.block_size) - len(req.block_ids)
        if need > len(self.pool.free):
            return False  # vLLM would preempt someone; here the request just waits
        new = self.pool.allocate(need)
        req.block_ids += new
        if new:
            print(f"    {req.req_id}: +blocks {new} -> block table {req.block_ids}")
        return True

    def schedule(self, step: int) -> list[tuple[Request, int]]:
        budget, out = self.budget, []
        for req in list(self.running):
            n = min(req.num_tokens - req.num_computed_tokens, budget)
            if n > 0 and self._allocate_slots(req, n):
                out.append((req, n))
                budget -= n
        for req in list(self.waiting):
            if budget == 0 or (req.arrive_after and req.arrive_after not in self.finished):
                continue
            n = min(req.num_tokens - req.num_computed_tokens, budget)
            if self._allocate_slots(req, n):
                self.waiting.remove(req)
                self.running.append(req)
                out.append((req, n))
                budget -= n
        return out

    def build_metadata(self, sched: list[tuple[Request, int]]) -> StepMetadata:
        ids, pos, slots, qsl, lens = [], [], [], [0], []
        for r, (req, n) in enumerate(sched):
            for i in range(n):
                p = req.num_computed_tokens + i
                ids.append(req.all_token_ids[p])
                pos.append(p)
                slots.append(req.block_ids[p // self.block_size] * self.block_size
                             + p % self.block_size)
            qsl.append(qsl[-1] + n)
            lens.append(req.num_computed_tokens + n)
            self.block_table_buf[r].zero_()
            self.block_table_buf[r, :len(req.block_ids)] = torch.tensor(req.block_ids, dtype=torch.int32)
        d = self.device
        return StepMetadata(
            req_ids=[req.req_id for req, _ in sched],
            input_ids=torch.tensor(ids, dtype=torch.long, device=d),
            positions=torch.tensor(pos, dtype=torch.long, device=d),
            query_start_loc=torch.tensor(qsl, dtype=torch.int32, device=d),
            seq_lens=torch.tensor(lens, dtype=torch.int32, device=d),
            block_table=self.block_table_buf[:len(sched)],
            slot_mapping=torch.tensor(slots, dtype=torch.int64, device=d),
            max_query_len=max(n for _, n in sched), max_seq_len=max(lens),
            num_actual_tokens=len(ids))

    def finish_step(self, sched: list[tuple[Request, int]]) -> None:
        for req, n in sched:
            req.num_computed_tokens += n
            if req.num_computed_tokens == req.num_tokens:  # "sampled" one token
                if req.num_tokens < len(req.all_token_ids):
                    req.num_tokens += 1
                else:
                    self.running.remove(req)
                    self.finished.add(req.req_id)
                    self.pool.release(req.block_ids)
                    print(f"    {req.req_id} finished: blocks {req.block_ids} go to the back of the "
                          f"free list -> {list(self.pool.free)}")
                    req.block_ids = []


# =============================================================================
# 4. The attention layer: vLLM kernels and their plain-PyTorch twins
# =============================================================================
def split_kv_cache(kv_cache: torch.Tensor, head_size: int):
    """vLLM 0.35: (B, H, N, 2*D) -> ((B, N, H, D), (B, N, H, D)), views, no copy."""
    return kv_cache.transpose(1, 2).split(head_size, dim=-1)


def torch_reshape_and_cache(key, value, key_cache, value_cache, slot_mapping):
    """Plain-PyTorch reshape_and_cache_flash: token t goes to block slot//N,
    offset slot%N. Writing through the strided view writes into kv_cache."""
    block_size = key_cache.shape[1]
    blk, off = slot_mapping // block_size, slot_mapping % block_size
    key_cache[blk, off] = key
    value_cache[blk, off] = value


def torch_paged_attention(query, key_cache, value_cache, md: StepMetadata, scale):
    """Plain-PyTorch flash_attn_varlen_func(..., block_table=...): for each
    sequence, gather its blocks through the block table, then causal GQA
    attention where its queries are the LAST query_len of its seq_len keys."""
    out = torch.empty_like(query)
    num_heads, num_kv_heads = query.shape[1], key_cache.shape[2]
    block_size = key_cache.shape[1]
    qsl, lens = md.query_start_loc.tolist(), md.seq_lens.tolist()
    for i in range(len(lens)):
        q = query[qsl[i]:qsl[i + 1]].float()                   # [q_len, Hq, D]
        q_len, seq_len = q.shape[0], lens[i]
        blocks = md.block_table[i, :cdiv(seq_len, block_size)].long()
        k = key_cache[blocks].flatten(0, 1)[:seq_len].float()   # [seq_len, Hkv, D]
        v = value_cache[blocks].flatten(0, 1)[:seq_len].float()
        k = k.repeat_interleave(num_heads // num_kv_heads, dim=1)  # GQA
        v = v.repeat_interleave(num_heads // num_kv_heads, dim=1)
        s = torch.einsum("qhd,khd->hqk", q, k) * scale          # [Hq, q_len, seq_len]
        context_len = seq_len - q_len
        q_pos = context_len + torch.arange(q_len, device=q.device)[:, None]
        k_pos = torch.arange(seq_len, device=q.device)[None, :]
        s = s.masked_fill(k_pos > q_pos, float("-inf"))         # causal mask
        out[qsl[i]:qsl[i + 1]] = torch.einsum("hqk,khd->qhd", s.softmax(-1), v).to(out.dtype)
    return out


def reference_attention(q, req: Request, scale, num_heads, num_kv_heads):
    """Ground truth: causal attention over this request's contiguous history."""
    k = torch.cat(req.hist_k).float().repeat_interleave(num_heads // num_kv_heads, dim=1)
    v = torch.cat(req.hist_v).float().repeat_interleave(num_heads // num_kv_heads, dim=1)
    q_len, seq_len = q.shape[0], k.shape[0]
    mask = (torch.arange(seq_len, device=q.device)[None, :]
            <= (seq_len - q_len + torch.arange(q_len, device=q.device))[:, None])
    o = F.scaled_dot_product_attention(q.float().transpose(0, 1), k.transpose(0, 1),
                                       v.transpose(0, 1), attn_mask=mask, scale=scale)
    return o.transpose(0, 1)                                    # [q_len, Hq, D]


class VllmKernels:
    """The two calls FlashAttentionImpl makes (vLLM 0.35)."""

    def __init__(self, device, fa_version: int | None):
        from vllm._custom_ops import reshape_and_cache_flash
        from vllm.vllm_flash_attn import (fa_version_unsupported_reason,
                                          flash_attn_varlen_func, 
                                          is_fa_version_supported)
        self.reshape_and_cache_flash = reshape_and_cache_flash
        self.flash_attn_varlen_func = flash_attn_varlen_func
        if fa_version is None:  # same default rule as vllm/v1/attention/backends/fa_utils.py
            major = torch.cuda.get_device_capability(device)[0] if device.type == "cuda" else 8
            fa_version = 3 if major == 9 else 4 if major == 10 else 2
        if not is_fa_version_supported(fa_version):
            raise SystemExit(f"FA{fa_version} unavailable: {fa_version_unsupported_reason(fa_version)}")
        self.fa_version = fa_version
        # Attention layer's _k_scale / _v_scale (only used by fp8 KV caches)
        self.k_scale = torch.tensor(1.0, dtype=torch.float32, device=device)
        self.v_scale = torch.tensor(1.0, dtype=torch.float32, device=device)

    def write(self, key, value, key_cache, value_cache, slot_mapping):
        # FlashAttentionImpl.do_kv_cache_update
        self.reshape_and_cache_flash(key, value, key_cache, value_cache, slot_mapping,
                                     "auto", self.k_scale, self.v_scale)

    def attend(self, query, key_cache, value_cache, md: StepMetadata, scale):
        # FlashAttentionImpl.forward, standard (non-DCP, non-FA4-dense) path
        out = torch.empty_like(query)
        self.flash_attn_varlen_func(
            q=query, k=key_cache, v=value_cache, out=out,
            cu_seqlens_q=md.query_start_loc, max_seqlen_q=md.max_query_len,
            seqused_k=md.seq_lens, max_seqlen_k=md.max_seq_len,
            softmax_scale=scale, causal=True, block_table=md.block_table,
            fa_version=self.fa_version)
        return out


# =============================================================================
# 5. Driver
# =============================================================================
PROMPTS = [  # (id, prompt, continuation fed back one token per step, arrives after)
    ("A", "The capital of France is Paris. The capital of Japan is",
     " Tokyo. The capital of Italy is Rome.", None),
    ("B", "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
     " fibonacci(n - 1) + fibonacci(n - 2)\n", None),
    ("C", "Paged attention stores the key and value cache of every request in small "
          "fixed-size blocks, much like an operating system stores a program's memory "
          "in pages. A block table maps each request's logical blocks to physical "
          "blocks anywhere in GPU memory, so",
     " memory is allocated on demand and returned as soon as a request finishes.", None),
    ("D", "Continuous batching lets a new request join the running batch at any step. "
          "It takes whatever blocks are at the front of the free list, including blocks "
          "that finished requests gave back, so memory is never reserved for long", " and nothing is wasted.", "A"),
]


def error(x, ref):
    return ((x.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-6)).item()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="custom_models/llama_3_1_8b", help="HF-format folder or hub id (e.g. meta-llama/Llama-3.1-8B)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default=None, choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--fa-version", type=int, default=None, help="force FlashAttention 2/3/4")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--num-blocks", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-num-batched-tokens", type=int, default=48)
    args = ap.parse_args()
    if not args.model:
        ap.error("give --model")

    torch.manual_seed(0)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype) if args.dtype else (
        torch.bfloat16 if device.type == "cuda" else torch.float32)
    tol = 2e-2 if dtype != torch.float32 else 1e-4

    banner("0. Check supported FA version")
    compute_cap = torch.cuda.get_device_capability(device) if device.type == "cuda" else tuple(8, 0)
    major, minor = compute_cap
    fa_version = 3 if major == 9 else 4 if major == 10 else 2
    print(f"FlashAttention FA{fa_version} is compatible with sm_{major}{minor}")


    # ------------------------------------------------------------- model
    banner("1. Layer 0 of Llama 3.1 8B")
    cfg = LlamaConfig.from_json(model_file(args.model, "config.json"))
    w = load_layer0(args.model, device, dtype)
    tok = Tokenizer(args.model, cfg.vocab_size)

    # vLLM fuses q/k/v into one QKVParallelLinear: one GEMM instead of three
    w_qkv = torch.cat([w["q"], w["k"], w["v"]], dim=0)   # [4096 + 1024 + 1024, 4096]
    rope = Llama3RoPE(cfg, device)
    scale = cfg.head_size ** -0.5
    group = cfg.num_heads // cfg.num_kv_heads
    print(f"hidden {cfg.hidden_size}, {cfg.num_heads} query heads, {cfg.num_kv_heads} KV heads "
          f"({group} query heads per KV head), head_size {cfg.head_size}, dtype {dtype}")
    print(f"qkv_proj weight {tuple(w_qkv.shape)} = q {cfg.q_size} | k {cfg.kv_size} | v {cfg.kv_size} rows")
    print(f"RoPE: theta {cfg.rope_theta:g}, scaling {cfg.rope_scaling}")

    kernels = VllmKernels(device, args.fa_version)
    print(f"vLLM kernels: reshape_and_cache_flash + flash_attn_varlen_func (FA{kernels.fa_version})")

    # ------------------------------------------------------------- KV cache
    banner("2. The KV cache for layer 0 (allocated once, never resized)")
    N, D, Hkv = args.block_size, cfg.head_size, cfg.num_kv_heads
    kv_shape = (args.num_blocks, Hkv, N, 2 * D)
    kv_cache = torch.zeros(kv_shape, dtype=dtype, device=device)       # written by path (a) or (b)
    key_cache, value_cache = split_kv_cache(kv_cache, D)
    # a second cache written by plain PyTorch, to compare byte for byte
    kv_cache_torch = torch.zeros(kv_shape, dtype=dtype, device=device)
    key_cache_t, value_cache_t = split_kv_cache(kv_cache_torch, D)
    bytes_per_block = Hkv * N * 2 * D * kv_cache.element_size()
    print(f"kv_cache     shape {tuple(kv_cache.shape)} = [num_blocks, num_kv_heads, block_size, 2*head_size]")
    print(f"             {args.num_blocks} blocks x {bytes_per_block // 1024} KiB "
          f"= {kv_cache.numel() * kv_cache.element_size() / 2**20:.1f} MiB")
    print(f"key_cache    shape {tuple(key_cache.shape)} strides {key_cache.stride()}  (a view)")
    print(f"value_cache  shape {tuple(value_cache.shape)} strides {value_cache.stride()}  "
          f"(same view, {D} elements later)")
    print("Inside one block: for each KV head, 16 tokens x [K(128) | V(128)].")
    print(f"Real vLLM sizes num_blocks to fill spare GPU memory; Llama 3.1 8B needs "
          f"{32 * bytes_per_block // 1024} KiB per block across its 32 layers.")

    # ------------------------------------------------------------- requests
    sched = Scheduler(args.num_blocks, N, args.max_num_batched_tokens, args.max_model_len, max_num_reqs=8, device=device)
    for rid, prompt, cont, after in PROMPTS:
        all_ids = tok.encode(prompt + cont)
        n_prompt = len(tok.encode(prompt))
        sched.add(Request(rid, all_ids, n_prompt, arrive_after=after))
        print(f"request {rid}: {n_prompt} prompt tokens + {len(all_ids) - n_prompt} to decode, "
              f"arrives {'after ' + after + ' finishes' if after else 'at step 1'}")
    print(f"block pool: {args.num_blocks} blocks of {N} tokens; token budget per step "
          f"{args.max_num_batched_tokens} (longer prompts are prefilled in chunks)")

    worst = 0.0
    step = 0
    while sched.waiting or sched.running:
        step += 1
        banner(f"Step {step}")
        batch = sched.schedule(step)
        if not batch:
            print("    out of blocks: vLLM would now preempt a request and recompute it later. "
                  "Stopping; rerun with a larger --num-blocks.")
            return 1
        md = sched.build_metadata(batch)
        detail = step == 1
        print("    scheduled: " + ", ".join(f"{req.req_id}:{n}" + (" (prefill)" if req.num_computed_tokens < req.num_prompt_tokens else " (decode)")
                                         for req, n in batch))
        print(f"    query_start_loc {md.query_start_loc.tolist()}   seq_lens {md.seq_lens.tolist()}   "
              f"max_query_len {md.max_query_len}   max_seq_len {md.max_seq_len}")
        if detail:
            print(f"    block_table  {md.block_table[:, :6].tolist()}  (first 6 of "
                  f"{md.block_table.shape[1]} columns; a static buffer, unused entries are 0)")
        else:
            print(f"    block tables {[req.block_ids for req, _ in batch]}")
        if detail:
            print(f"    positions    {md.positions.tolist()}")
            print(f"    slot_mapping {md.slot_mapping.tolist()}")

        # ---- LlamaDecoderLayer, up to the attention output (layer 0 only)
        h = w["embed"][md.input_ids]                                    # [T, 4096]
        h = rms_norm(h, w["norm"], cfg.rms_norm_eps)                    # input_layernorm
        qkv = F.linear(h, w_qkv)                                        # qkv_proj  [T, 6144]
        q, k, v = qkv.split([cfg.q_size, cfg.kv_size, cfg.kv_size], dim=-1)
        q = q.view(-1, cfg.num_heads, D)                                # [T, 32, 128]
        k = k.view(-1, Hkv, D)                                          # [T, 8, 128]
        v = v.view(-1, Hkv, D)
        q, k = rope(md.positions, q, k)
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        if detail:
            print(f"    hidden {tuple(h.shape)} -> qkv {tuple(qkv.shape)} -> q {tuple(q.shape)}, "
                  f"k {tuple(k.shape)}, v {tuple(v.shape)}")

        # ---- the attention layer: write the cache, then attend
        kernels.write(k, v, key_cache, value_cache, md.slot_mapping)
        torch_reshape_and_cache(k, v, key_cache_t, value_cache_t, md.slot_mapping)
        same = torch.equal(kv_cache, kv_cache_torch)
        print(f"    cache write: vLLM and PyTorch caches identical: {same}")
        assert same, "reshape_and_cache_flash wrote somewhere unexpected"
        out_a = kernels.attend(q, key_cache, value_cache, md, scale)

        if detail:  # where token 0 of the first request landed, in raw memory
            s = md.slot_mapping[0].item()
            blk, off, head = s // N, s % N, 3
            elem = (key_cache[blk, off, head].data_ptr() - kv_cache.data_ptr()) // kv_cache.element_size()
            formula = blk * Hkv * N * 2 * D + head * N * 2 * D + off * 2 * D
            print(f"    token 0 -> slot {s} = block {blk}, offset {off}; its K for KV head {head} starts "
                  f"at element {elem} = {blk}*{Hkv * N * 2 * D} + {head}*{N * 2 * D} + {off}*{2 * D} "
                  f"(formula {formula}); its V starts {D} elements later")
            assert elem == formula
            assert torch.equal(key_cache[blk, off], k[0]) and torch.equal(value_cache[blk, off], v[0])

        # ---- ground truth, per request, from a contiguous history
        qsl = md.query_start_loc.tolist()
        errs_a, errs_b = [], []
        for r, (req, n) in enumerate(batch):
            sl = slice(qsl[r], qsl[r + 1])
            req.hist_k.append(k[sl])
            req.hist_v.append(v[sl])
            ref = reference_attention(q[sl], req, scale, cfg.num_heads, Hkv)
            errs_a.append(error(out_a[sl], ref))
        e_a = max(errs_a)
        worst = max(worst, e_a or 0.0)
        msg = f"    attention vs reference (max rel. error): vLLM FA{kernels.fa_version} {e_a:.1e}"
        print(msg)

        # ---- o_proj: back to the hidden size; the rest of the layer would follow
        attn_out = out_a.reshape(-1, cfg.q_size)
        o = F.linear(attn_out, w["o"])                                   # o_proj [T, 4096]
        if detail:
            print(f"    attention output {tuple(attn_out.shape)} -> o_proj {tuple(o.shape)}")

        sched.finish_step(batch)

    banner("Summary")
    print(f"worst relative error vs reference: {worst:.1e} (tolerance {tol:g}) -> "
          f"{'PASS' if worst < tol else 'FAIL'}")
    return 0 if worst < tol else 1


if __name__ == "__main__":
    raise SystemExit(main())
