# SSD-Backed Weight Paging & Browser OPFS Streaming Research (Post-v1 Capacity Multiplier)

> **Status note (2026-12-07):** Item `24` (`infer-pwa` OPFS hot-swap) closed in `0.0.3`, and `granitemoe` (`infer #21`) / 3D MoE adapters (`train #13`) closed resident in `0.0.5`. Plain LRU hot-expert eviction is superseded by Hawkes-`GDSF` + `0.22`-residual MoE lookahead prefetch (`math-physics-frontiers.md`). Track B retains `infer #27` and `train #17` (`4B–9B+` LISA disk/OPFS spill).

- **Status:** Post-v1 research note (`@orkestrel/infer`, `@orkestrel/train`); Step 4 and Step 5 scopes remain unchanged.
- **Anchor:** `.orkestrel/infer/tenets.md` (`100M–1.5B` resident specialization, Chromium target, `2 GiB` WebGPU `maxBufferSize`, `4 GiB` WASM32 ceiling).

## 1. Key Findings (`InferSSD` / WiCi One Context)

External SSD-streaming systems such as WiCi One (`InferSSD`) stream transformer weights directly from NVMe storage to fit models exceeding local DRAM or VRAM. Evaluating that pattern against `@orkestrel/learn`'s measured `135M–4B` dense execution path yields a clear architectural boundary:

1. **SSD paging is a capacity multiplier, not a compute or bandwidth accelerator.** For any model that fits in local DRAM or VRAM (`135M–4B` dense quantized GGUFs at `130 MiB–2.5 GiB`), memory-resident quantized kernels (`Backbone` / `BatchScheduler` / `GraphicsForward`) outperform SSD weight streaming by **`20x–100x`** in sustained decode throughput because each generated token reads every active parameter per token step.
2. **Storage I/O still sets an absolute ceiling on cold-expert and oversized-dense decode.** Streaming every dense layer over NVMe saturates storage bandwidth long before GPU/SIMD compute units saturate; paging pays off strictly when sparse routing (`MoE`) or layer-size limits make full weight residency impossible.

## 2. Measured Tiered Bandwidth Physics

| Storage / Memory Tier | Typical Sustained Bandwidth | Browser / Host Access Path | Suitability for `@orkestrel/infer` & `@orkestrel/train` |
| --- | --- | --- | --- |
| **Desktop GPU VRAM** (`GTX 1660 SUPER`–class & desktop GPUs) | `336–1,800 GB/s` | Native WebGPU `GPUBuffer` (`maxBufferSize <= 2 GiB` on Windows Chromium) | Primary interactive decode, `BatchScheduler.step`, WebGPU LoRA/section training |
| **System RAM** (`DDR4`/`DDR5` dual-channel) | `40–90 GB/s` | Node `SharedArrayBuffer` / Browser `WebAssembly.Memory` (`<= 4 GiB` WASM32) | Primary multi-worker CPU inference and server/browser `KernelBackward` |
| **Native NVMe SSD** (PCIe Gen4/Gen5 local disk) | `5–14 GB/s` | Node `FileSource` (`node:fs/promises` positioned range reads) | Cold MoE expert paging, `mergeGGUF` streaming, large-base LISA inactive block spill |
| **Browser OPFS `SyncAccessHandle`** (Chromium dedicated Worker) | `~0.5–2.5 GB/s` | Dedicated Web Worker `FileSystemSyncAccessHandle.read` -> reusable `ArrayBuffer` -> `device.queue.writeBuffer` | Offline multi-model OPFS catalog, MoE cold-expert paging past `2 GiB` GPU / `4 GiB` WASM32 |

## 3. Browser Chromium & OPFS Constraints

Unlike native C++ engines on bare metal, Chromium Web Workers cannot invoke `mmap` or GPUDirect Storage DMA into `GPUBuffer` memory:

- **Dedicated-Worker synchronous read seam:** `FileSystemFileHandle.createSyncAccessHandle()` runs strictly inside a dedicated Web Worker (matching the `GraphicsWorker` / `WorkerForward` topology), avoiding IndexedDB main-thread structured-clone spikes.
- **Zero-allocation staging loop:** Read fixed expert or layer slices into one pre-allocated reusable `ArrayBuffer` (`read(view, { at: offset })`) and upload straight into a double-buffered WebGPU staging/layer buffer through `device.queue.writeBuffer(...)` while compute executes on the peer layer buffer.
- **No duplicate `135M–4B` dense weight store:** `@orkestrel/indexeddb` `CachedSource` already persists SHA-256-verified 64 MiB chunks for dense models; OPFS streaming enters post-v1 strictly where indexed chunks must page in and out dynamically or swap across offline models.

## 4. Four Post-v1 Applications

1. **MoE LRU hot-expert caching + cold-expert paging (`ROADMAP.md` item `21`, `@orkestrel/train` item `13`):**
   - Mixture-of-Experts architectures activate only `k` small experts per token (`granite3.1-moe`, Qwen-MoE, and larger sparse variants whose total GGUF exceeds Chromium's `2 GiB` WebGPU buffer limit or `4 GiB` WASM32 linear heap).
   - Keep shared embeddings, attention projections, routers, and the LRU-hottest expert blocks resident in VRAM/WASM memory, paging cold experts on demand from `ByteSourceInterface` (Node `FileSource` or Worker OPFS `SyncAccessHandle`).
2. **Optional two-layer ping-pong streaming for oversized dense models (`> VRAM` / `WASM32`):**
   - For rare post-v1 dense models exceeding resident device memory (`> 2 GiB` GPU buffer or host RAM), allocate two rotating transformer-block slots: compute layer `l` on slot `l & 1` while prefetching layer `l + 1` into slot `(l + 1) & 1` over Node `FileSource` or OPFS `SyncAccessHandle`.
3. **Disk / OPFS-backed inactive block overlays for large-base `4B–9B+` LISA training (`@orkestrel/train`):**
   - Step 4 keeps LISA active `F32` state under `< 0.5 GiB` on `SmolLM2-135M` and `Qwen3.5-0.8B` with compact `Q8_0`/`BF16` inactive overlays in memory; on `4B–9B+` bases post-v1, spill inactive rotated section overlays to Node `FileCheckpointStore` or Worker OPFS and swap only the active block plus optimizer moments into VRAM/RAM.
4. **Offline multi-model OPFS hot-swapping (`ROADMAP.md` item `24`):**
   - Extend the post-v1 offline PWA model switcher alongside `CachedSource` so users can swap between multiple locally stored specialized models and LoRA/section overlays through fast OPFS `SyncAccessHandle` staging without re-fetching weights.
