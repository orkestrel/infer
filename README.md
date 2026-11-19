# @orkestrel/learn

> A host-agnostic TypeScript runtime that reads a small decoder model from GGUF files and answers
> typed decisions behind `JudgeInterface`: on one thread from `src/core` on any host, or across
> worker threads from its Node and browser faces.

The package loads a frozen Llama-style base file and the linear head files fitted on it, and
answers the choice, score, and noul questions `@orkestrel/agent` asks. It imports a Hugging Face
checkpoint into a base file in TypeScript, and it reads and writes the head-file format any trainer
can write. `@orkestrel/learn` runs on any host; `@orkestrel/learn/server` adds file reads and Node
worker threads, and `@orkestrel/learn/browser` adds HTTP range reads and Web Workers.

## Install

```sh
npm install @orkestrel/learn
```

## Guide

See [the `@orkestrel/learn` guide](guides/learn.md) for the environments, the model files, the
judge, the measured costs, and every export.

## Development

```sh
npm install
npm test
```
