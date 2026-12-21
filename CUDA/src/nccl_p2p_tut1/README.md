# GPUDirect P2P
**GPUDirect P2P (Peer-to-Peer)** lets GPUs on the same machine transfer data directly over high-speed interconnects like **NVLink** or **PCIe**, bypassing CPU host memory (RAM) completely.

In NCCL, you do not manually write low-level P2P memory-mapping code. When you initialize an NCCL communicator, NCCL automatically inspects your hardware topology and selects the fastest available transport—choosing **GPUDirect P2P** whenever supported, and falling back to **Shared Host Memory (SHM)** only when P2P is unavailable.


**GPUDirect P2P (Peer-to-Peer)** is an NVIDIA technology that lets GPUs inside the same machine read and write directly to each other's video memory (VRAM) without routing data through the CPU or system RAM.

<img src="./gpu_p2p.png" />

In PyTorch DDP, NCCL relies on GPUDirect P2P to keep intra-node gradient synchronization fast and free of CPU bottlenecks.

---

### Without P2P vs. With GPUDirect P2P

Without P2P, moving a gradient bucket from GPU 0 to GPU 1 requires a slow, multi-hop detour through the host system:

1. GPU 0 copies gradients over PCIe into CPU System RAM.
2. The CPU coordinates the buffer handoff.
3. GPU 1 copies the gradients back over PCIe from System RAM into its own VRAM.

This doubles the traffic on the PCIe bus, burns CPU cycles, and adds latency.

With **GPUDirect P2P**, GPU 0 transfers data straight into GPU 1's VRAM over one of two physical interconnects:

| Interconnect | How It Moves Data | Typical Speed |
| --- | --- | --- |
| **NVLink / NVSwitch** | Dedicated high-speed bridge connecting GPUs directly, completely bypassing the PCIe bus. | 300 – 900+ GB/s |
| **PCIe P2P** | Routes data directly between GPUs through a shared PCIe switch or PCIe root complex, bypassing System RAM. | 16 – 64 GB/s (Gen3–Gen5 x16) |

---

### How It Works Under the Hood

GPUDirect P2P relies on two hardware and driver capabilities:

* **Unified Virtual Addressing (UVA):** The CUDA driver maps the memory of all GPUs in the node into a single shared virtual address space. GPU 0 can reference a memory pointer on GPU 1 directly, as if it were local.
* **Direct Memory Access (DMA) Engines:** Each GPU has dedicated copy engines that move bytes across NVLink or PCIe independently. This allows NCCL to transfer gradients in the background while the GPU's compute cores continue running the backward pass.

---

### Checking P2P Support on Your 4-GPU Machine

PCIe P2P performance depends heavily on your motherboard layout—GPUs connected to the same PCIe switch communicate much faster than GPUs split across two different CPU sockets.

You can inspect your machine's exact GPU interconnect layout by running:

```bash
nvidia-smi topo -m

```

Look at the matrix output between your GPUs:

* **`NV#` (e.g., `NV4`, `NV12`):** Connected via NVLink (fastest P2P).
* **`PIX` / `PXB`:** Connected through a single or multiple PCIe switches (good PCIe P2P).
* **`SYS`:** Traffic must cross between two CPU sockets, which often disables PCIe P2P or degrades bandwidth significantly.

---

<br/>

# Compile and Run
## 1. Prerequisites

* A machine with **at least 2 NVIDIA GPUs**.
* **CUDA Toolkit** (`nvcc`) and **NCCL** (`libnccl` / `nccl.h`) installed.

```bash
cd nccl_2.29.3-1+cuda13.1_x86_64
sudo rsync -avP include/* /usr/local/cuda-13.1/include/
sudo rsync -avP lib/* /usr/local/cuda-13.1/lib64/
```

---

## 2. The C++ Tutorial (`main.cu`)

This single-process program manages **2 GPUs** without needing MPI. It sends an array of floats directly from **GPU 0 to GPU 1** using NCCL's point-to-point API (`ncclSend` and `ncclRecv`). <br/>
Source: [main.cu](./main.cu)

### Key Concepts in the Code

* **`ncclCommInitAll`**: Creates communicators for multiple GPUs managed by a single thread. Under the hood, this is where NCCL detects your NVLink/PCIe topology and sets up GPUDirect P2P channels.
* **`ncclGroupStart()` / `ncclGroupEnd()`**: Mandatory when calling NCCL operations for multiple GPUs from a single CPU thread. It batches the `ncclSend` and `ncclRecv` calls so they execute concurrently rather than blocking each other.
* **`cudaStreamSynchronize()`**: NCCL operations are asynchronous on the GPU stream; synchronizing ensures the transfer completes before the CPU reads the result.

---

## 3. Compile and Verify GPUDirect P2P

Compile the program with `nvcc` and link the NCCL library:

```bash
nvcc main.cu -o main -lnccl

```

### Confirming GPUDirect P2P is Active

Run the binary with `NCCL_DEBUG=INFO` to inspect the transport NCCL selected:

```bash
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,P2P ./main

```

Look for a line in the output similar to:

* `Channel 00 : 0[0] -> 1[1] via P2P/IPC` (or `P2P/CUMEM` / `P2P/Direct`) — **GPUDirect P2P is active**.

### Experiment: Force a Fallback to Host Memory

To see the difference, disable P2P using an environment variable:

```bash
NCCL_P2P_DISABLE=1 NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,P2P ./main

```

You will see the transport change from `via P2P/...` to `via SHM/direct/direct`, meaning data is now staging through CPU host memory instead of moving directly between GPUs.