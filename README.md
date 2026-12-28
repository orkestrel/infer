# @orkestrel/infer

> A host-agnostic TypeScript runtime that reads a small decoder model from GGUF files, answers typed
> decisions behind `JudgeInterface`, generates text behind `ProviderInterface`, and generates 8-bit
> RGB images from latent diffusion checkpoints: on one thread from `src/core` on any host, or across
> worker threads and WebGPU from its Node and browser faces.

The package loads Llama and Qwen3.5 (hybrid Gated DeltaNet + attention) base GGUF files (`F32`,
`BF16`, `F16`, `Q8_0`, `Q6_K`, `Q5_0`, `Q4_K`), vision projector towers (`createEncoder`), MTP
speculative drafters (`createDrafter`), LoRA adapters (`createAdapter`), full-rank weight patches
(`createSection`), and latent text-to-image diffusion pipelines (`createCLIPTokenizer`,
`createDiffuser`, `createGraphicsDiffuser`) across Hugging Face Diffusers directories (single or
sharded `.safetensors`), combined single-file `.safetensors`, and `stable-diffusion.cpp` GGUF files
with `Euler`, `DDIM`, and `LCM` schedules and `AutoencoderKL` or `AutoencoderTiny` (`TAESD`)
decoders (skipping non-parameter PyTorch buffers matched by `DIFFUSER_BUFFERS`). It also exports
synchronous pure-TypeScript RFC 1950/1951 deflate and 5-filter PNG encoding (`deflate`, `deflateRaw`,
`deflateStored`, `encodePNGScanlines`, `encodePNG`) beside `@orkestrel/pdf`'s async `encodePDFPNG`,
reusing `@orkestrel/pdf`'s CRC-32 and chunk framing. Upstream checkpoints such as `SD-Turbo` carry
non-commercial upstream licenses and are user-supplied only, never bundled. Behind `@orkestrel/agent`'s
`JudgeInterface` (`InferJudge` / `createInferJudge`) and `ProviderInterface` (`InferProvider` /
`createInferProvider`), it evaluates linear heads and constrained candidate log-likelihoods,
generates and streams tool calls, `<think>` blocks, and JSON Schema-constrained structured outputs
(`SchemaMask` / `options.schema`), serves concurrent multi-slot sessions (`BatchScheduler` with paged
`F32`/`F16`/`Q8_0` KV and radix prefix caching), and computes teacher-forced `score`, `prefixes`, and
segmented `BackwardInterface` gradients for `@orkestrel/train`. `@orkestrel/infer` runs on any host
(`MemorySource`, `HTTPSource`, `SerialExecutor`, `KernelForward`, `KernelBackward`, `Diffuser`,
worker forwarding through `PortForward` and `ForwardWorker` (with packed `Q8_0`/`F16` `save`/`load`,
pooled adapter reuse, and binding-aware worker page retention), WebGPU compute and training through
`GraphicsForward`, `GraphicsBackward`, `GraphicsEncoder`, and `GraphicsDiffuser`, and browser-server
coordination through `Peer`, `servePeer`, `createPeerHandler`, and `Speculator`),
`@orkestrel/infer/server` adds `FileSource`, HTTP byte-range serving, and Node worker threads
(`NodeThreadHost`, `ThreadBackward`), and `@orkestrel/infer/browser` adds OPFS and IndexedDB piece
caching (`CachedSource`) and Web Workers (`WebThreadHost`).

## Install

```sh
npm install @orkestrel/infer
```

## Guide

See [the `@orkestrel/infer` guide](guides/infer.md) for the environments, text generation, image
generation, the judge, the model files, the measured costs and agreement, what generation leaves out,
and every export.

## Development

```sh
npm install
npm test
```
