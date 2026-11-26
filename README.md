# @orkestrel/learn

> A host-agnostic TypeScript runtime that reads a small decoder model from GGUF files, answers typed
> decisions behind `JudgeInterface`, and generates text behind `ProviderInterface`: on one thread
> from `src/core` on any host, or across worker threads from its Node and browser faces.

The package loads a frozen base file, a Llama-family decoder or Qwen3.5's text model, and the
linear head files fitted on it, and
answers the choice, score, and noul questions `@orkestrel/agent` asks. From a base file that carries
a chat template, it generates and streams replies through `@orkestrel/agent`'s `createAgent`, with
greedy or seeded sampling and stop strings. It imports a Hugging Face checkpoint into a base file in
TypeScript, and it reads and writes the head-file format any trainer can write. `@orkestrel/learn`
runs on any host and reads model files over HTTP ranges; `@orkestrel/learn/server` adds file reads
and Node worker threads, and `@orkestrel/learn/browser` adds Web Workers.

## Install

```sh
npm install @orkestrel/learn
```

## Guide

See [the `@orkestrel/learn` guide](guides/learn.md) for the environments, text generation, the
judge, the model files, the measured costs and agreement, what generation leaves out, and every
export.

## Development

```sh
npm install
npm test
```
