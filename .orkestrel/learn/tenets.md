# Tenets

The user's standing directives for this campaign, ruled on 2026-11-19.

- **Environment law.** Put everything that can run without a host API in `src/core`, up to the seams. `src/server` and `src/browser` hold only the host adapters a seam needs: reading bytes, running threads, and storing files.
  - A consumer runs either package from `src/core` alone, on any host.
  - A consumer adds a face only for host speed or host I/O.
  - Ship both faces wherever a seam has a host adapter, so the consumer picks the host and is never locked to one.
- **TypeScript end to end.** Write no Python, and no build step outside Node and the browser. Build WebAssembly bytes in TypeScript at run time, with no toolchain and no package.
  - No Python anywhere: not in code, the build, the tests, the runtime, or the trainer, and no dependency on it.
  - A base's weights are data. Adopting published weights is fine, whatever trained them.
  - The model files interoperate with other trainers, Python ones included, through standard formats in both directions: safetensors in Hugging Face's layout, and GGUF. Prove that interop in TypeScript.
- **Small and fine-tunable.** Build for small decoder models that a consumer fine-tunes and carries between hosts, never for a frontier model.
- **The repository is open.** Rewrite or replace anything in this repository. Read its history for information only, and never let it bind a design.
- **Names.**
  - The runtime is `@orkestrel/learn`, and the training package is `@orkestrel/train`.
  - Entity names follow `.claude/rules/names.md`, settled at the types unit.
- **Dependencies.** Add any `@orkestrel` package a unit needs. Any other npm package still needs the user's word.
- **The side packages stay light.** `reason`, `interpret`, `qualifier`, and `rater` stay consumer-side, never central.
