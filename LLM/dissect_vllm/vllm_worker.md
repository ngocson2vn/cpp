Read more about vllm overall architecture: [vllm.md](./vllm.md#vllm-overall-architecture)

# vllm worker
## (3) How the worker processes are created

**In short:** inside the engine core, constructing `MultiprocExecutor` starts two more processes, one per GPU. Each binds to its GPU, joins a two-member NCCL group, builds a model runner, loads the model, and then reports ready.

```
In the engine core process:
MultiprocExecutor(vllm_config) → _init_executor()     vllm/v1/executor/multiproc_executor.py
├─ set worker environment variables (thread counts etc.)
├─ distributed_init_method   meeting point for torch.distributed
├─ rpc_broadcast_mq = MessageQueue(2 readers)   shared memory, engine → both workers
├─ for rank in (0, 1):
│     WorkerProc.make_worker_process(vllm_config, local_rank, rank,
│                                    distributed_init_method, broadcast-queue handle, …)
│     → Process(target=WorkerProc.worker_main).start()
├─ WorkerProc.wait_for_ready(...)   read READY from each worker's pipe
└─ start the worker-health monitor thread

In each worker process:
WorkerProc.worker_main(...)
├─ WorkerProc.__init__(...)
│  ├─ WorkerWrapperBase.init_worker(...)   worker_cls "auto" → vllm.v1.worker.gpu_worker.Worker
│  ├─ connect to the broadcast queue; create its own response queue
│  ├─ worker.init_device()                 vllm/v1/worker/gpu_worker.py
│  │  ├─ torch.cuda.set_device(f"cuda:{local_rank}")
│  │  ├─ init_worker_distributed_environment(...)   NCCL process group, TP group of 2
│  │  ├─ memory snapshot, then check free memory ≥ 0.5 × total
│  │  ├─ set_random_seed(seed)
│  │  └─ self.model_runner = GPUModelRunner(vllm_config, device)
│  └─ worker.load_model()                  → part (4)
├─ send READY (plus the response-queue handle) over the pipe
└─ worker_busy_loop()   read (method, args) → call it → write the result
```

**Starting them.** For each GPU, the executor calls `WorkerProc.make_worker_process` with the config, the GPU's local rank, the global rank, the meeting-point address and a handle to the broadcast queue. It starts both workers before waiting on either, because each worker's device initialization does a device sync, and waiting earlier would deadlock. Then it collects the worker handles, waits for every READY, and starts a background thread that watches worker health.

**Which class runs.** The parallel config's `worker_cls` defaults to "auto", and on NVIDIA GPUs the platform fills in `vllm.v1.worker.gpu_worker.Worker`. That's why the same executor code works on other hardware.

**How `CUDA_VISIBLE_DEVICES=14,15` plays out.** The spawned workers inherit your environment, so CUDA in each worker sees only two GPUs, renumbered: `cuda:0` is physical GPU 14 and `cuda:1` is physical GPU 15. Worker 0 (local rank 0) takes `cuda:0` and worker 1 takes `cuda:1`. On one machine, rank and local rank are the same number. They differ only across multiple machines, where the rank is global and the local rank picks the GPU on that machine.

**`init_device`, step by step.** It binds the process to its GPU with `torch.cuda.set_device`, checks the GPU supports the model's dtype, clears cached memory, and takes a memory snapshot. A code comment explains that the distributed environment is set up before that snapshot, so NCCL's buffers are already allocated when free memory is measured. Then the memory check happens: your `0.5` means each worker needs at least half of its GPU free at this moment, or startup stops with an error. Finally, it seeds the random generator and constructs the `GPUModelRunner`, which has no weights yet.

Why must the NCCL group exist before the model is built? Because in part (4), each layer asks the group "how many of us are there, and which one am I?" to decide how much memory to allocate.

---

## (4) How the workers import the model code and load the weights

**In short:** each worker looks up `LlamaForCausalLM` in the registry, imports `vllm/model_executor/models/llama.py` at that moment, builds the model directly on its GPU with only its half of each matrix, and then streams the checkpoint through, copying in just its slices.

```
Worker.load_model()                                    gpu_worker.py
└─ GPUModelRunner.load_model()                         vllm/v1/worker/gpu_model_runner.py
   │  log: "Starting to load model meta-llama/Llama-3.1-8B-Instruct..."
   ├─ get_model_loader(load_config)                    load_format "auto" → DefaultModelLoader
   └─ loader.load_model(vllm_config, model_config)     vllm/model_executor/model_loader/
      ├─ with set_default_torch_dtype(bfloat16), with torch.device("cuda"):
      │    initialize_model(...)
      │    ├─ get_model_architecture(model_config) → "LlamaForCausalLM"
      │    │  └─ ModelRegistry → _LazyRegisteredModel("vllm.model_executor.models.llama",
      │    │                                          "LlamaForCausalLM")
      │    │     └─ importlib.import_module(...)        ← the import happens here
      │    └─ LlamaForCausalLM(vllm_config=vllm_config, prefix="")
      ├─ self.load_weights(model, model_config)         default_loader.py
      │  ├─ _prepare_weights()            find or download *.safetensors
      │  ├─ safetensors_weights_iterator() yields (name, tensor), one at a time
      │  ├─ model.load_weights(iterator)  LlamaForCausalLM → AutoWeightsLoader → LlamaModel
      │  └─ check that every parameter was filled
      ├─ process_weights_after_loading(...)
      └─ return model.eval()
```

### 4a. Importing the code: a lazy registry

The default load format, "auto", maps to `DefaultModelLoader`. To find the class, the loader reads `architectures` from the config and asks the model registry. The registry maps architecture names to (module, class) pairs. For example, `AquilaForCausalLM` maps to the `llama` module's `LlamaForCausalLM`, so many model families reuse `llama.py`. Each entry is wrapped so that it records a module path under `vllm.model_executor.models` and a class name instead of the class itself. The docstring describes it as a model that has not been imported in the main process.

Because of this, `import vllm` doesn't import 200+ model files. Only the worker that needs `llama.py` imports it, and only at this step. Since you write your own models in pure PyTorch, it's worth knowing the registry is open to outside code: `register_model` accepts either a model class or a `"<module>:<class>"` string for lazy import, the string form avoiding CUDA initialization at import time. That's how you would plug your own model into `vllm serve`.

### 4b. Building the model directly on the GPU, already split

The loader creates the model inside two context managers: one sets the default dtype to the model's dtype, and the other sets the default device to the GPU. After loading, it runs post-processing and returns `model.eval()`. Every `nn.Parameter` created in `__init__` therefore appears directly on this worker's GPU, in BF16 and uninitialized. Nothing is built on the CPU and copied over later.

`LlamaForCausalLM.__init__` builds `LlamaModel` (embedding, 32 `LlamaDecoderLayer`s, final norm), then `lm_head` and a logits processor. Each parallel layer asks the TP group for its size (2), so each worker allocates exactly half:

| Parameter (per layer unless noted) | Full shape | Per-GPU shape with TP=2 | How it's split |
|---|---|---|---|
| `embed_tokens` (once) | 128256 × 4096 | 64128 × 4096 | by vocabulary rows |
| `qkv_proj` | 6144 × 4096 | 3072 × 4096 | 16 Q heads + 4 K + 4 V, × 128 |
| `o_proj` | 4096 × 4096 | 4096 × 2048 | by input columns |
| `gate_up_proj` | 28672 × 4096 | 14336 × 4096 | by output rows |
| `down_proj` | 4096 × 14336 | 4096 × 7168 | by input columns |
| `lm_head` (once) | 128256 × 4096 | 64128 × 4096 | by vocabulary rows |
| RMSNorm weights | 4096 | 4096 | copied in full on both |

That adds up to about 4.0B parameters per GPU, about 7.5 GiB in BF16, which matches the "Model loading took…" line each worker logs.

Two more things happen during construction:
- Every module receives a `prefix` such as `model.layers.0.self_attn.qkv_proj`. These names deliberately mirror the checkpoint's tensor names, which is what makes weight loading work.
- Each attention layer registers itself under its prefix in a per-model lookup table. Later, when the KV cache tensors are allocated, they're attached to each layer through that table.

### 4c. Finding the files

`_prepare_weights` sees that `meta-llama/Llama-3.1-8B-Instruct` isn't a local folder, so it uses the Hugging Face cache. It downloads the `*.safetensors` shards if they're missing, holding a file lock so the two workers don't download the same files at the same time. It also reads `model.safetensors.index.json` and keeps only the shards listed there. Both workers end up with the same four file paths.

### 4d. Streaming and slicing the tensors

The iterator opens each shard with `safetensors.safe_open` (memory-mapped) and yields `(name, tensor)` pairs one at a time. Rank 0 shows the "Loading safetensors checkpoint shards: 4/4" progress bar. Both workers read the full tensors, and the operating system's page cache means the second reader is mostly served from RAM, but each worker copies only its own slice to its GPU.

The names are routed in two layers. `LlamaForCausalLM.load_weights` hands the stream to an `AutoWeightsLoader`, which sends `model.*` names to `LlamaModel.load_weights` and `lm_head.*` to the head. Inside `LlamaModel.load_weights`, the `stacked_params_mapping` table and the `load_weights` loop in `llama.py` rename `q_proj`/`k_proj`/`v_proj` into the merged `qkv_proj`, and `gate_proj`/`up_proj` into `gate_up_proj`. Then each parameter's own `weight_loader` function cuts out this rank's slice with `narrow()` and copies it in.

For example, worker 1 (rank 1) handles layer 0 like this:

| Tensor on disk | Slice worker 1 takes | Where it goes on GPU 15 |
|---|---|---|
| `q_proj.weight` 4096 × 4096 | rows 2048–4096 (Q heads 16–31) | `qkv_proj` rows 0–2048 |
| `k_proj.weight` 1024 × 4096 | rows 512–1024 (KV heads 4–7) | `qkv_proj` rows 2048–2560 |
| `v_proj.weight` 1024 × 4096 | rows 512–1024 | `qkv_proj` rows 2560–3072 |
| `o_proj.weight` 4096 × 4096 | columns 2048–4096 | all of `o_proj` (4096 × 2048) |
| `gate_proj.weight` 14336 × 4096 | rows 7168–14336 | `gate_up_proj` rows 0–7168 |
| `up_proj.weight` 14336 × 4096 | rows 7168–14336 | `gate_up_proj` rows 7168–14336 |
| `down_proj.weight` 4096 × 14336 | columns 7168–14336 | all of `down_proj` |
| `input_layernorm.weight` 4096 | everything | copied in full |

Worker 0 does the same with the other half. When the stream ends, the loader compares the parameters that were filled against every parameter in the model. If any were never loaded, it raises an error naming them instead of serving garbage.

### 4e. Finishing up

Quantization doesn't happen inside `load_weights` but after it, in `process_weights_after_loading`, where quantized formats repack their weights for the GPU kernels. For your BF16 Llama there's essentially nothing to do. The model is switched to `eval()` and returned to the model runner. The worker sends READY up to the executor, the engine core continues with the KV cache and compile steps from part (2), and finally READY reaches the API server, which starts uvicorn.

---