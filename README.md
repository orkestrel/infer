# @orkestrel/infer

> A host-agnostic TypeScript runtime that reads a small decoder model from GGUF files, answers typed
> decisions behind `JudgeInterface`, and generates text behind `ProviderInterface`: on one thread
> from `src/core` on any host, or across worker threads from its Node and browser faces.

The package loads Llama and Qwen3.5 (hybrid Gated DeltaNet + attention) base GGUF files (`F32`,
`BF16`, `F16`, `Q8_0`, `Q6_K`, `Q5_0`, `Q4_K`), vision projector towers (`createEncoder`), MTP
speculative drafters (`createDrafter`), LoRA adapters (`createAdapter`), and full-rank weight
patches (`createSection`). Behind `@orkestrel/agent`'s `JudgeInterface` (`InferJudge` /
`createInferJudge`) and `ProviderInterface` (`InferProvider` / `createInferProvider`), it evaluates
linear heads and constrained candidate log-likelihoods, generates and streams tool calls, `<think>`
blocks, and JSON Schema-constrained structured outputs (`SchemaMask` / `options.schema`), serves
concurrent multi-slot sessions (`BatchScheduler` with paged `F32`/`F16`/`Q8_0` KV and radix prefix
caching), and computes teacher-forced `score`, `prefixes`, and segmented `BackwardInterface`
gradients for `@orkestrel/train`. `@orkestrel/infer` runs on any host (`MemorySource`,
`HTTPSource`, `SerialExecutor`, `KernelForward`, `KernelBackward`, worker forwarding through
`PortForward` and `ForwardWorker`, WebGPU compute and training through `GraphicsForward`,
`GraphicsBackward`, and `GraphicsEncoder`, and browser-server coordination through `Peer`,
`servePeer`, `createPeerHandler`, and `Speculator`), `@orkestrel/infer/server` adds `FileSource`,
HTTP byte-range serving, and Node worker threads (`NodeThreadHost`, `ThreadBackward`),
and `@orkestrel/infer/browser` adds OPFS and IndexedDB piece caching (`CachedSource`) and Web
Workers (`WebThreadHost`).

## Install

```sh
npm install @orkestrel/infer
```

## Guide

See [the `@orkestrel/infer` guide](guides/infer.md) for the environments, text generation, the
judge, the model files, the measured costs and agreement, what generation leaves out, and every
export.

## Development

```sh
npm install
npm test
```
