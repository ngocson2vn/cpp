#!/usr/bin/env python

"""
Prerequisites

pip install safetensors tokenizers
"""

import os
import json
import torch
from pathlib import Path
from safetensors.torch import load_file
from tokenizers import Tokenizer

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


HOME = os.getenv("HOME")
MODEL_DIR = "models/llama_3_1_8b"
LAYER = 0

index_file = f"{MODEL_DIR}/model.safetensors.index.json"
with open(index_file) as fd:
    llama_index = json.load(fd)


g_config = load_config(Path(MODEL_DIR))
g_weight_map = llama_index["weight_map"]
g_state_map = {}
g_tokenizer = Tokenizer.from_file(f"{MODEL_DIR}/tokenizer.json")



def get_emb_tensor():
    global g_state_map
    emb_weight_key = "model.embed_tokens.weight"
    state_file = f"{MODEL_DIR}/{g_weight_map[emb_weight_key]}"
    print(f"Loading file {state_file}")
    state = load_file(state_file, device="cuda:0")
    emb = state["model.embed_tokens.weight"]
    g_state_map[state_file] = state
    return emb


def get_prompt_emb(prompt: str):
    global g_state_map, state, emb
    emb_weight_key = "model.embed_tokens.weight"
    state_file = f"{MODEL_DIR}/{g_weight_map[emb_weight_key]}"
    emb = None
    state = None
    if state_file in g_state_map:
        state = g_state_map[state_file]
        emb = state["model.embed_tokens.weight"]
    else:
        print(f"Loading file {state_file}")
        state = load_file(state_file, device="cuda:0")
        emb = state["model.embed_tokens.weight"]
        g_state_map[state_file] = state

    encoding = g_tokenizer.encode(prompt)
    # for (token, id) in zip(encoding.tokens, encoding.ids):
    #   emb = emb[id]
    #   print(f"{token} -> {id}:\n{emb}\nshape: {emb.shape}")
    #   print()

    # Skip BOS
    return {tid: emb[tid] for tid in encoding.ids[1:]}


def check_token_ids(prompt: str):
    global g_state_map, state, emb
    emb_weight_key = "model.embed_tokens.weight"
    state_file = f"{MODEL_DIR}/{g_weight_map[emb_weight_key]}"
    global_embed = None
    state = None
    if state_file in g_state_map:
        state = g_state_map[state_file]
        global_embed = state["model.embed_tokens.weight"]
    else:
        print(f"Loading file {state_file}")
        state = load_file(state_file, device="cuda:0")
        global_embed = state["model.embed_tokens.weight"]
        g_state_map[state_file] = state

    token_ids_list = g_tokenizer.encode(prompt).ids
    device = torch.device("cuda", 0)
    vocab_size: int = g_config["vocab_size"]
    world_size: int = 2
    vocab_rows: int = vocab_size // world_size

    for rank in range(world_size):
        v0: int = rank * vocab_rows
        embed = global_embed[v0:(v0 + vocab_rows)]
        token_ids = torch.tensor(token_ids_list, device=device)
        print(f"[rank={rank}] token_ids: {token_ids.tolist()}")
        owned_ids = (token_ids >= v0) & (token_ids < v0 + vocab_rows)
        print(f"[rank={rank}] owned_ids: {owned_ids.tolist()}")

        # clamp forces each value into range [0, vocab_rows - 1]: 
        # anything below 0 becomes 0, and anything above 64127 becomes 64127.
        local_ids = (token_ids - v0).clamp(0, vocab_rows - 1)
        print(f"[rank={rank}] local_ids: {local_ids.tolist()}")

        # owned_ids[:, None] adds the second dimension with size=1
        # ~ is boolean NOT operation
        mask = ~owned_ids[:, None]
        print(f"[rank={rank}] mask tensor shape: {mask.shape}")
        print(f"[rank={rank}] mask tensor data: {mask.tolist()}")

        # zero rows for tokens with owned_ids elsewhere
        # embed[local_ids] is a tensor where each row is an embed[id] for id in local_ids
        # PyTorch broadcasts the mask: it behaves as if the mask's single column were repeated 4096 times, so the shapes match.
        x = embed[local_ids].masked_fill(mask, 0)
        print(f"[rank={rank}] x tensor shape: {x.shape}\n")


def get_weight_tensor_q():
    global g_state_map, state
    query_weight_key = f"model.layers.{LAYER}.self_attn.q_proj.weight"
    state_file = f"{MODEL_DIR}/{g_weight_map[query_weight_key]}"
    state = None
    if state_file in g_state_map:
        state = g_state_map[state_file]
    else:
        print(f"Loading file {state_file}")
        state = load_file(state_file, device="cuda:0")
        g_state_map[state_file] = state

    return state[query_weight_key]


def get_weight_tensor_k():
    global g_state_map, state
    key_weight_key = f"model.layers.{LAYER}.self_attn.k_proj.weight"
    state_file = f"{MODEL_DIR}/{g_weight_map[key_weight_key]}"
    state = None
    if state_file in g_state_map:
        state = g_state_map[state_file]
    else:
        print(f"Loading file {state_file}")
        state = load_file(state_file, device="cuda:0")
        g_state_map[state_file] = state

    return state[key_weight_key]


def get_weight_tensor_v():
    global g_state_map, state
    val_weight_key = f"model.layers.{LAYER}.self_attn.v_proj.weight"
    state_file = f"{MODEL_DIR}/{g_weight_map[val_weight_key]}"
    state = None
    if state_file in g_state_map:
        state = g_state_map[state_file]
    else:
        print(f"Loading file {state_file}")
        state = load_file(state_file, device="cuda:0")
        g_state_map[state_file] = state

    return state[val_weight_key]


def get_weight_tensor_norm(layer: int):
    norm_weight_key = f"model.layers.{layer}.input_layernorm.weight"
    state_file = f"{MODEL_DIR}/{g_weight_map[norm_weight_key]}"
    if state_file not in g_state_map:
        state = load_file(state_file, device="cuda:0")
        g_state_map[state_file] = state
    state = g_state_map[state_file]
    return state[norm_weight_key]

    # prompt = "the cat sat"
    # embd = get_embd(prompt)
    # print(embd)
    # print()

    # norm_state_0 = get_norm_state(0)
    # print(norm_state_0.shape)


def get_weight_tensor_o(layer: int):
    out_weight_key = f"model.layers.{layer}.self_attn.o_proj.weight"
    state_file = f"{MODEL_DIR}/{g_weight_map[out_weight_key]}"
    if state_file not in g_state_map:
        state = load_file(state_file, device="cuda:0")
        g_state_map[state_file] = state
    state = g_state_map[state_file]
    return state[out_weight_key]



if __name__ == "__main__":
    # emb = get_emb_tensor()
    # # emb tensor: shape=torch.Size([128256, 4096])
    # print(f"emb tensor: shape={emb.shape}")

    wq = get_weight_tensor_q()
    print(f"q weight tensor: shape={wq.shape}")

    # wk = get_weight_tensor_k()
    # print(f"k weight tensor: shape={wk.shape}")

    # wv = get_weight_tensor_v()
    # print(f"v weight tensor: shape={wv.shape}")

    # check_token_ids("The capital of France is")

    wn = get_weight_tensor_norm(layer=0)
    print(f"input_layernorm weight tensor: shape={wn.shape}")

    wo = get_weight_tensor_o(layer=0)
    print(f"o weight tensor: shape={wo.shape}")
