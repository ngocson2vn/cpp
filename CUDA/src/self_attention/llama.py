"""
Prerequisites

pip install safetensors tokenizers
"""

import os
import json
from safetensors.torch import load_file
from tokenizers import Tokenizer

HOME = os.getenv("HOME")
MODEL_DIR = f"{HOME}/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659"
tokenizer = Tokenizer.from_file(f"{MODEL_DIR}/tokenizer.json")

index_file = f"{MODEL_DIR}/model.safetensors.index.json"
with open(index_file) as fd:
  llama_index = json.load(fd)

weight_map = llama_index["weight_map"]

state_map = {}

def get_embd(prompt: str):
  emb_weight_key = "model.embed_tokens.weight"
  state_file = f"{MODEL_DIR}/{weight_map[emb_weight_key]}"
  print(f"Loading file {state_file}")
  state = load_file(state_file, device="cuda:0")
  embs = state["model.embed_tokens.weight"]
  state_map[state_file] = state

  encoding = tokenizer.encode(prompt)
  # for (token, id) in zip(encoding.tokens, encoding.ids):
  #   emb = embs[id]
  #   print(f"{token} -> {id}:\n{emb}\nshape: {emb.shape}")
  #   print()

  # Skip BOS
  return {tid: embs[tid] for tid in encoding.ids[1:]}


def get_norm_state(layer: int):
  norm_weight_key = f"model.layers.{layer}.input_layernorm.weight"
  state_file = f"{MODEL_DIR}/{weight_map[norm_weight_key]}"
  if state_file not in state_map:
    state = load_file(state_file, device="cuda:0")
    state_map[state_file] = state
  state = state_map[state_file]
  return state[norm_weight_key]


if __name__ == "__main__":
  # prompt = "the cat sat"
  # embd = get_embd(prompt)
  # print(embd)
  # print()

  norm_state_0 = get_norm_state(0)
  print(norm_state_0.shape)
