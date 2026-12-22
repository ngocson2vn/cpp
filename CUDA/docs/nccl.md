# Install
```bash
cd nccl_2.29.3-1+cuda13.1_x86_64
sudo rsync -avP include/* /usr/local/cuda-13.1/include/
sudo rsync -avP lib/* /usr/local/cuda-13.1/lib64/
```

# What is the key difference between `P2P/Direct` and `P2P/CUMEM`?
```bash
NCCL INFO Channel 00/0 : 0[14] -> 1[15] via P2P/CUMEM
```
The key difference is whether the two GPUs are driven by the same process. `P2P/direct pointer` is used within one process, while `P2P/CUMEM` shares memory between separate processes.

Both labels come from NCCL's P2P transport. In both cases the data goes GPU-to-GPU over NVLink or PCIe, without staging in host memory. What differs is how one GPU gets a usable address for the other GPU's buffer.

| | `P2P/direct pointer` | `P2P/CUMEM` |
|---|---|---|
| **Typical setup** | One process, several GPUs (e.g. one thread per GPU) | One process per GPU (`torchrun`, vLLM multiprocess) |
| **Getting the peer address** | Pointers are already meaningful, because CUDA gives a process one virtual address space across its GPUs | The owner exports a handle; the peer imports it and maps it into its own address space |
| **CUDA mechanism** | Peer access, e.g. `cudaDeviceEnablePeerAccess` | Virtual memory API: `cuMemCreate`, `cuMemExportToShareableHandle`, `cuMemImportFromShareableHandle`, `cuMemMap` |
| **Access to user buffers** | Can copy straight to or from the peer's user buffer | Normally goes through NCCL's shared staging buffer on the GPU, unless the user buffer is registered |

**How NCCL chooses**

In `p2p.cc`, the logic is roughly this:

```c
if (same_pid && !NCCL_P2P_DIRECT_DISABLE && !useMemcpy)
    type = P2P_DIRECT;   // "via P2P/direct pointer"
else if (ncclCuMemEnable())
    type = P2P_CUMEM;    // "via P2P/CUMEM"
else
    type = P2P_IPC;      // "via P2P/IPC" (legacy cudaIpc*)
```

- "Same process" requires the host and PID hashes to both match.
- Setting `NCCL_P2P_DIRECT_DISABLE` to a nonzero value pushes even same-process peers onto CUMEM or IPC.
- CUMEM is really the modern replacement for `P2P/IPC`, as both solve the cross-process problem. `NCCL_CUMEM_ENABLE=0` makes NCCL fall back to IPC.

**Performance**

Link bandwidth is the same for both. The advantage of direct is that it can avoid an extra copy through the staging buffer:

- **Direct:** user buffer A → user buffer B
- **CUMEM, unregistered:** user buffer A → NCCL buffer → user buffer B

Registering buffers (e.g. with `ncclCommRegister`) can remove that extra copy for CUMEM on supported paths.

**What you'll see in practice**

With PyTorch distributed or vLLM running one process per GPU, `via P2P/CUMEM` is the expected healthy result. It does not mean P2P is degraded. The lines to look out for are `via SHM/...` or `via NET/...` between GPUs on the same machine, which mean NCCL isn't using P2P.
