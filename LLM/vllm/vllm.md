# Run Llama-3.1-8B-Instruct
```bash
pip install vllm huggingface_hub
hf auth login          # paste your token when prompted
hf auth whoami         # confirms which account is active

hf download meta-llama/Llama-3.1-8B-Instruct --exclude "original/*"
# The --exclude skips the original/ folder, which holds a second copy of the weights in Meta’s own format that you don’t need.

# The model's weights will be downloaded to `~/.cache/huggingface/hub/`
ls -l ~/.cache/huggingface/hub/

# Weight map
find ${HOME}/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659/model.safetensors.index.json

# Run
export CUDA_VISIBLE_DEVICES=14,15
export SONY_MODEL_NAME=llama-3.1-8b
export SONY_SECRET_KEY=${VLLM_MODEL_NAME}
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --served-model-name ${SONY_MODEL_NAME} \
  --tensor-parallel-size 2 \
  --api-key ${SONY_SECRET_KEY}

# cli
vllm chat --api-key ${SONY_SECRET_KEY} --system-prompt "You are a concise assistant."
```

<br/>

# vllm process tree
When `start_vllm_llama_3_1_8b.sh` is executed, it shows the following info:
```
INFO:     Started server process [1997223]
```

```bash
$ pstree -al 1997223
vllm /data02/home/son.nguyen/.pyenv/versions/3.11.2/bin/vllm serve meta-llama/Llama-3.1-8B-Instruct --max-model-len 8192 --gpu-memory-utilization 0.5 --served-model-name llama-3.1-8b --tensor-parallel-size 2 --api-key llama-3.1-8b
  ├─VLLM::EngineCor
  │   ├─VLLM::Worker_TP
  │   │   └─376*[{VLLM::Worker_TP}]
  │   ├─VLLM::Worker_TP
  │   │   └─375*[{VLLM::Worker_TP}]
  │   └─333*[{VLLM::EngineCor}]
  ├─python3.11 -c from multiprocessing.resource_tracker import main;main(94)
  └─454*[{vllm}]
```

This is your TP=2 server, and it matches the process layout we discussed: the API server at the top, the engine core below it, and one worker per GPU below that. Before explaining the thread counts, I'll check two details in vllm's code.
```
vllm serve … --tensor-parallel-size 2 …   ← API server process (the one you started)
  ├─VLLM::EngineCor                        ← engine core process
  │   ├─VLLM::Worker_TP                    ← GPU worker, TP rank 0
  │   │   └─376*[{VLLM::Worker_TP}]        ← 376 threads inside that worker
  │   ├─VLLM::Worker_TP                    ← GPU worker, TP rank 1
  │   │   └─375*[{VLLM::Worker_TP}]        ← 375 threads
  │   └─333*[{VLLM::EngineCor}]            ← the engine core's own threads
  ├─python3.11 -c …resource_tracker…       ← Python multiprocessing helper
  └─454*[{vllm}]                           ← the API server's own threads
```

How to read `pstree`: indentation shows parent and child processes, names in `{curly braces}` are threads rather than processes, and `N*[…]` means N identical entries collapsed into one line. So the tree contains five processes and about 1,500 threads.

## The five processes

**1. `vllm serve …` (the root).** This is the API server. It handles HTTP, applies the chat template, tokenizes, and streams text back. It started everything below it.

**2. `VLLM::EngineCor`.** This is the engine core, with the scheduler, the KV cache manager and the executor. vllm renames its processes, which is why you see `VLLM::` names instead of `python3.11`. The last letter is missing because Linux keeps only the first 15 characters of a process name, so `VLLM::EngineCore` gets cut to `VLLM::EngineCor`.

**3–4. Two `VLLM::Worker_TP` processes.** These are the GPU workers, one per GPU. The same 15-character limit cuts off the rank number, which is why they look identical; their full names are most likely `VLLM::Worker_TP0` and `VLLM::Worker_TP1`. They're children of the engine core because the executor inside the engine core spawned them, as we traced earlier.

This also confirms the single-GPU correction from before. When the world size is 1, vllm uses the "uni" backend, so with TP=1 these two lines wouldn't exist and the worker would run inside the engine core. With `--tensor-parallel-size 2`, vllm uses the multiprocess backend and starts one process per GPU.

Each worker holds half of every layer's weights, about 8 GB, plus its half of the KV cache: 4 of the 8 KV heads, so 64 KB per token instead of 128 KB. With `--gpu-memory-utilization 0.5`, each worker may use about half of its L20's 48 GB. Roughly 13–14 GB of that should be left for KV cache, which works out to something like 200k tokens. The "GPU KV cache size" line in your startup log should land in that range.

**5. `python3.11 -c from multiprocessing.resource_tracker import main;main(94)`.** This isn't vllm code; it's Python's own housekeeping. When a program starts processes with the spawn method, Python launches this helper to keep a list of shared resources, such as shared-memory segments and semaphores. If a process dies without releasing them, the tracker deletes them so they don't leak. That matters here because the engine core sends each step to the workers through a shared-memory queue. The `94` is the file descriptor of the pipe the tracker listens on.

## Why so many threads?

Hundreds of threads per process is normal for a PyTorch and CUDA server, and almost all of them sit idle. Likely sources:
- **CPU thread pools** in PyTorch and its math libraries, often sized to the number of CPU cores.
- **The tokenizer library's own thread pool**, in the API server.
- **CUDA driver and NCCL helper threads**, in the workers.
- **ZeroMQ I/O threads and Python threads** for the message queues and health monitoring.

Several of these scale with CPU core count, so this machine probably has a lot of cores. An idle thread costs little: it reserves stack address space but uses almost no real memory or CPU.

I can't tell you the exact breakdown from `pstree`, because every thread inherited its process's renamed title. To see what they're doing:

```bash
# full names, parent PIDs, and thread counts (NLWP) for each vllm process
ps -eo pid,ppid,nlwp,args | grep -E 'VLLM|vllm serve'

# what each Python thread in a worker is doing right now
py-spy dump --pid <worker_pid>

# confirm which processes hold GPU memory: expect the two worker PIDs
nvidia-smi
```

The threads only become a problem if several servers compete for the same CPU cores. In that case you can cap the thread pools with `OMP_NUM_THREADS`.

<br/>

# vllm overall architecture
Suppose you start the server on two GPUs with `--tensor-parallel-size 2` and send one streaming chat request, "What is a KV cache?". The numbers on the diagram match the steps below.
<img src="./images/vllm_request_lifecycle.png" width="60%" />

## First: how the two GPUs split the model

With `--tensor-parallel-size 2`, each GPU holds half of every layer, not half of the layers:
- **Attention:** each GPU gets 16 of the 32 query heads and 4 of the 8 KV heads.
- **MLP:** each GPU gets half the columns, 7,168 of 14,336.
- **Weights:** about 7.5 GiB per GPU instead of 15.
- **KV cache:** each GPU stores keys and values only for its own 4 KV heads.

So both GPUs work on every token at the same time, and each one does half the arithmetic.

## Step 1: The request arrives

Your client sends an HTTP POST to `/v1/chat/completions`. The API server is the process that receives HTTP requests, does input processing such as tokenization, and streams results back. It checks the API key and model name, applies Llama's chat template, and turns the text into a few dozen token IDs. It bundles those with your sampling settings (temperature, `max_tokens`) and a request ID.

## Step 2: Hand-off to the engine core

The API server sends the request over ZMQ to the engine core process, where it joins the scheduler's waiting queue. They're kept in separate processes so that Python work like parsing JSON and tokenizing never slows down the loop that keeps the GPUs busy.

## Step 3: The scheduler plans the next step

Each turn of the engine core's never-ending loop picks requests and hands their work to the GPU workers. vllm V1 doesn't divide work into strict prefill and decode phases. Instead, the scheduler works within a per-step token budget, `max_num_batched_tokens`, and admits requests that are already generating first, charging each just one token. Whatever budget is left goes to new prompts. A scheduler debug log posted on vllm's forum shows this mix: in one step, requests that had already processed their 1,024-token prompts each got a single token.

For your new request, the KV cache manager does two things:
- It checks whether the start of your prompt was seen recently (for example, the same system prompt) and reuses those blocks.
- It assigns fresh 16-token blocks for the rest.

The plan for this step, called the scheduler output, lists which requests run, how many tokens each gets, and their block IDs.

## Step 4: The executor broadcasts the plan

The executor puts the scheduler's output into a shared-memory queue that every worker reads, and calls `execute_model` on all of them. Both workers get identical instructions, including the same block IDs. Each GPU has its own KV cache tensors but uses the same block numbering: block 7 on GPU 0 holds KV heads 0–3, and block 7 on GPU 1 holds heads 4–7.

## Step 5: Both GPUs run the forward pass together

Each model runner turns the plan into input tensors: token IDs, positions, and which KV slots to write. Then all 32 layers run:
- Each GPU computes attention for its own heads and writes the new keys and values into its half of the KV cache.
- After attention's output projection, each GPU holds only a partial sum. The two GPUs add their partials together with an all-reduce over NCCL, after which both have the full result.
- The MLP's down projection ends the same way, with a second all-reduce.

That's 2 all-reduces per layer, or 64 per forward pass. At the end, the LM head is split by vocabulary, so the logits are gathered and the next token is sampled. For small decode steps, vllm replays the whole forward pass from a captured CUDA graph instead of launching each kernel individually.

## Step 6: Worker 0 reports the token

Both GPUs end up with the same token, so only one needs to send it back. The executor keeps track of one designated output rank and takes the step's result from it. The reply is small: just token IDs, not the full logits.

## Step 7: Bookkeeping, then back to the API server

The engine core adds the token to your request and checks whether generation should stop: the end-of-turn token `<|eot_id|>`, or reaching `max_tokens`. It sends the new token ID to the API server over ZMQ and immediately starts planning the next step. The GPUs never wait for HTTP work.

## Step 8: Detokenize and stream

An output processor in the API server converts the engine core's outputs into request outputs, and turning token IDs back into text is one of its steps. Its detokenizer converts only the new tokens to text each time, then looks for any stop strings you set. The new piece of text goes to your client as one server-sent event, and that's what you see appear on screen.

## The loop, and the finish

Steps 3–7 now repeat, one new token per step. Your request now costs one token from the budget, and it shares each forward pass with any other users' requests; that's continuous batching. Each step reads the KV cache written by all earlier steps, so nothing is recomputed.

The request ends when one of three things happens: the model emits `<|eot_id|>`, it hits `max_tokens`, or a stop string matches. The API server sends a final chunk with `finish_reason` and token usage. The request's KV blocks are released, but their contents stay cached so a later request with the same prefix can reuse them until the space is needed.

Your two latency numbers map onto the loop:
- Time to first token is steps 1–8 the first time through, including the prefill.
- Each later token costs one more pass through steps 3–7.

## Try it on your machine

On your 4-GPU L20 machine, pick two cards:

```bash
CUDA_VISIBLE_DEVICES=0,1 vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --tensor-parallel-size 2 --max-model-len 8192
```

While a request is generating, `nvidia-smi` should show both GPUs busy, each holding about half the weights plus its own KV cache.

The 8B model fits easily on a single 48 GB L20, so two GPUs here are mainly for learning. A good experiment is to compare TP=1 and TP=2 on the same prompt. L20s have no NVLink, so the 64 all-reduces per forward pass go over PCIe, and TP=2 may not reduce per-token latency much. What it clearly gives you is roughly twice the KV cache room, since each GPU stores only half the weights.

<br/>

# vllm code flow
## The big picture

Your command produces this process family:

```
your shell
└─ vllm serve …                    (1) API server process: the process you started
   └─ EngineCore_DP0               (2) engine core process: spawned by (1)
      ├─ Worker_TP0  → GPU 14      (3) worker processes: spawned by (2)
      └─ Worker_TP1  → GPU 15      (4) each one imports llama.py and loads its half of the weights
```

The order matters: (1) starts (2) and then waits. (2) starts (3), and each worker does (4). Only when everything below has finished does (1) open port 8000. For each part, I'll give a plain summary first, then the call chain with file paths, then the details worth knowing.

Function names move around between vLLM versions, so treat the paths as a map and confirm against your installed copy. `python -c "import vllm, os; print(vllm.__version__, os.path.dirname(vllm.__file__))"` shows where it is.

---

## (1) How the API server process is created

**In short:** it isn't spawned. It's the Python process your shell started when you ran `vllm`. It parses your flags, builds one big config object, starts the engine, waits for it, and only then begins serving HTTP.

```
vllm  (console script)                      vllm/entrypoints/cli/main.py: main()
└─ ServeSubcommand.cmd(args)                vllm/entrypoints/cli/serve.py
   └─ uvloop.run(run_server(args))          one API server, so it runs in this process
      └─ run_server()                       vllm/entrypoints/openai/api_server.py
         ├─ setup_server(args)              bind 0.0.0.0:8000 early, to reserve the port
         └─ run_server_worker(...)
            ├─ build_async_engine_client(args)
            │  ├─ AsyncEngineArgs.from_cli_args(args)
            │  ├─ engine_args.create_engine_config()   → VllmConfig
            │  └─ AsyncLLM.from_vllm_config(...)       → starts part (2), then waits
            ├─ build_app(args)              FastAPI app, routes, API-key check
            ├─ init_app_state(...)          chat/completions handlers
            └─ serve_http(app, sock)        uvicorn starts accepting requests
```

**Parsing.** `vllm` is a small program with subcommands (`serve`, `chat`, `bench`, …). A model name given positionally, as yours is, overrides any `--model` flag. With a single API server, vLLM runs the server inside the current process with `uvloop.run(run_server(args))`. (`--api-server-count` can start more, but you don't need that.)

**Building `VllmConfig`.** `create_engine_config()` turns your flags plus the model's `config.json` into sub-configs that every later process receives a copy of:
- **model config:** architecture `LlamaForCausalLM`, BF16, `max_model_len=8192`
- **cache config:** `gpu_memory_utilization=0.5`
- **parallel config:** TP=2, so world size 2, so the "mp" backend
- **scheduler config,** and so on

While building it, vLLM checks the architecture against its model registry. To learn what a model class supports, the registry imports it in a separate subprocess so that this process never initializes CUDA, and the results are cached on disk in a `modelinfos` folder under vLLM's cache directory. The API server deliberately stays GPU-free, because it doesn't need the GPU and it's about to start child processes.

**Choosing the executor.** The executor class is also chosen here, from the finished config, via `Executor.get_class(vllm_config)`. For TP=2 that's `MultiprocExecutor`. Only the class is chosen here; no object is created yet. It's passed down to the engine core, which creates it.

**`AsyncLLM`, the engine's front half.** It loads the tokenizer from the model config and builds the input processor, which turns a prompt into an engine request. Then it creates the output processor and, last, the engine-core client, with a code comment noting that this starts the engine in a background process. That client is where part (2) begins. The constructor waits until the engine reports ready, so while your logs show weights loading, the API server is waiting at this line.

**Opening the doors.** After the engine is ready, `build_app` creates the FastAPI app with `/v1/models`, `/v1/chat/completions`, `/health`, `/metrics` and other routes. Because you passed `--api-key`, it also adds a check that rejects `/v1` requests without the matching `Authorization: Bearer …` header. `init_app_state` creates the request handlers (for example, the chat handler that applies Llama's chat template). Finally, `serve_http` runs uvicorn on the socket bound at the start, and you see "Application startup complete".

---

## (2) How the engine core process is created

**In short:** the engine-core client in (1) starts a new process, the two exchange addresses through a handshake, and the new process sets up the executor (which creates the workers), the KV cache and the scheduler. Then it reports ready and enters its busy loop.

```
In the API server process:
EngineCoreClient.make_async_mp_client(...)  vllm/v1/engine/core_client.py
└─ AsyncMPClient → MPClient.__init__
   └─ launch_core_engines(...)              vllm/v1/engine/utils.py
      ├─ create ZMQ addresses (input + output sockets, local IPC)
      ├─ create a handshake socket
      ├─ CoreEngineProcManager → start process, target = EngineCoreProc.run_engine_core
      └─ wait_for_engine_startup(...)       handshake: HELLO … READY

In the new engine core process:
EngineCoreProc.run_engine_core(...)         vllm/v1/engine/core.py
├─ process title, signal handlers, log prefix "(EngineCore_DP0 pid=…)"
├─ EngineCoreProc(...)
│  ├─ handshake: say HELLO, receive the ZMQ addresses
│  ├─ EngineCore.__init__:
│  │  ├─ self.model_executor = executor_class(vllm_config)  → parts (3) and (4)
│  │  ├─ self._initialize_kv_caches(vllm_config)            profile, allocate KV, compile
│  │  └─ self.scheduler = Scheduler(...)
│  ├─ start two I/O threads (ZMQ ⇄ Python queues)
│  └─ send READY (including the number of KV cache blocks)
└─ run_busy_loop()
```

**Starting the process.** The process manager is given `EngineCoreProc.run_engine_core` as the function each new engine process runs. You have no data parallelism, so there is exactly one. As for fork versus spawn, vLLM defaults to fork, uses spawn when it knows it controls the main process because `vllm` was run as a command, and forces spawn with a warning if CUDA was already initialized. You launched with `vllm serve`, so the engine core starts as a fresh Python interpreter that imports vLLM from scratch and receives its arguments (including the config) by pickling.

**The handshake.** The two processes need to agree on where to send messages. The new engine connects to the handshake socket and says HELLO. The front end replies with the addresses of the input socket (requests going in) and output socket (tokens coming back). The engine then does all of its slow setup, and when it's finished it sends READY along with how many KV cache blocks it allocated. While waiting, the front end polls on a 10-second period, which is why you see a "waiting for core engine" message repeated in the logs during a slow startup.

**`EngineCore.__init__`, the heavy lifting.** It does three things in order:
1. It creates the executor, which is parts (3) and (4) below. This takes most of the startup time.
2. It sets up the KV cache with remote calls to the workers. They profile memory and report what's free, the engine core picks one KV layout for both GPUs, and then one call tells the workers to set up their KV caches from that config and the next has them compile, warm up and capture CUDA graphs.
3. It creates the scheduler, sized to the number of blocks that now exist.

**Two I/O threads.** One thread reads from the ZMQ input socket, decodes the messages and puts them on an input queue. The other takes results from an output queue, encodes them and sends them out. This way the busy loop only deals with in-memory queues, and network serialization overlaps with GPU work.

**The busy loop.** Each pass of the loop first drains the input queue and then steps the engine. A step means: schedule, have the executor run the workers, then update request states with the sampled tokens. This is the loop from the request-lifecycle diagram.

---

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

## Watch it happen on your machine

- **Process tree:** while it's starting, run `pstree -p $(pgrep -f "vllm serve" | head -1)`. You should see the engine core under the `vllm serve` process and two workers under the engine core.
- **Which process logged what:** each log line has a prefix such as `(EngineCore_DP0 pid=…)` or `(Worker_TP1 pid=…)`. Match each line to the steps above.
- **Live call stacks:** `pip install py-spy`, then `py-spy dump --pid <worker pid>` during startup shows exactly which function from part (4) a worker is in.
- **More detail:** add `VLLM_LOGGING_LEVEL=DEBUG` to your script to see the debug messages, including the registry and loader steps.

A natural next step would be to trace one chat request through the same files: from FastAPI's route handler, through the scheduler's `schedule()`, into `GPUModelRunner.execute_model()` and back.