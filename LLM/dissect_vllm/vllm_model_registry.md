Code path: ~/.pyenv/versions/3.11.2/lib/python3.11/site-packages/vllm/model_executor/models/registry.py

# Register a custom model
Steps:
```python
# 1. Create `_CUSTOM_MODELS` dict:
# FORMAT: model_arch, (mod_relname, cls_name)
_CUSTOM_MODELS = {
    "SonyLlamaForCausalLM": ("custom_models.llama_3_1_8b.llama", "SonyLlamaForCausalLM"),
}

# 2. Add `_CUSTOM_MODELS` to `_VLLM_MODELS`:
_VLLM_MODELS = {
    **_CUSTOM_MODELS,
}

# 3. Modify `_resolve_module_name`:
def _resolve_module_name(mod_relname: str) -> str:
    # Allow registry entries to point at fully-qualified module paths (e.g.
    # ``vllm.models.deepseek_v4``) for models that live outside the legacy
    # ``vllm.model_executor.models`` flat layout.
    if mod_relname.startswith("vllm.") or mod_relname.startswith("custom_models"):
        return mod_relname
    return f"vllm.model_executor.models.{mod_relname}"
```
<br/>

Later `_VLLM_MODELS` will be registered to `ModelRegistry`:
```python
ModelRegistry = _ModelRegistry(
    {
        model_arch: _LazyRegisteredModel(
            module_name=_resolve_module_name(mod_relname),
            class_name=cls_name,
        )
        for model_arch, (mod_relname, cls_name) in _VLLM_MODELS.items()
    }
)
```
<br/>

Export `PYTHONPATH` that includes absolute path to `custom_models` before executing `vllm serve`:
```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export LLAMA_MODEL_NAME=llama-3.1-8b
export LLAMA_SECRET_KEY=${LLAMA_MODEL_NAME}
export LLAMA_GPU_MEM_PERCENT=0.5
export HF_HUB_OFFLINE=1
export PYTHONPATH=$(pwd)
vllm serve custom_models/llama_3_1_8b \
  --max-model-len 8192 \
  --tensor-parallel-size 2 \
  --pipeline-parallel-size 2 \
  --gpu-memory-utilization ${LLAMA_GPU_MEM_PERCENT} \
  --served-model-name ${LLAMA_MODEL_NAME} \
  --api-key ${LLAMA_SECRET_KEY}
```
