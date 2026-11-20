# learn: text generation on the Llama family (`ROADMAP.md` item 2)

## Goal

`@orkestrel/learn` generates text from a Llama-family GGUF file in `src/core`, on any host:
- streaming, one token at a time, over a key-value cache;
- sampling (greedy, temperature, top-k, and top-p) that repeats exactly under a seed;
- the chat template the GGUF file carries, and stop rules.

It runs at full speed on Node workers and on Web Workers in an isolated page.

## Exit criterion

- **Agreement:** on the same GGUF file, learn's next token agrees with Ollama's on a sealed prompt set, read with the prompt forced, at a bar the design round fixes before any reading. Ollama runs as a dedicated CPU daemon, never port 11434.
- **Node and Chromium:** both write identical tokens under one seed.
- **Speed:** tokens per second are measured on Node and in Chromium, and that reading becomes the item's bar.
- **A real consumer** streams generated text in-process.
- **Scale:** SmolLM2-135M first, then one larger Llama-family base, both meeting the criteria above.

## Repositories

- **`@orkestrel/learn`:** this repository, with no remote.
- **`@orkestrel/train`:** its own repository beside this one, with no remote. It follows learn by tarball pin (its `ROADMAP.md` item 1).
- **`@orkestrel/agent`** (`https://github.com/orkestrel/agent`): the candidate in-process consumer, coordinated with the agent session.
- **`@orkestrel/scaffold`** (`https://github.com/orkestrel/scaffold`): learn's working copy pins `ecd6412a8`'s tarball until the next scaffold release serves.

## Governing skills

- `orkestrel-scout` governs the absorb round and each unit before its brief.
- `orkestrel-harden` governs each package unit.
- `orkestrel-dispatch` and `orkestrel-parallel` govern the lanes.
- `orkestrel-falsify` governs the audit.

## Claims, release bar, stops, and deferrals

The design round sets these, per `.agents/orchestration.md` § Campaign phase 2. They're not set yet.

## State

- **2026-11-20.**
  - `ROADMAP.md` item 1 closed (`391f7b3`), and its folder retired (`7aa20b0`).
  - The user approved this sequence as the definition of a finished pair, ruled no publishing until the user's word, and ruled that learn's decisions stay in learn. `tenets.md` holds the standing directives.
  - Item 2 opens here.
- **Next action:** the absorb round:
  - map learn's forward, cache, tokenizer, and GGUF seams with `orkestrel-scout`'s `map.ts`;
  - distill the prior art: llama.cpp and Ollama sampling and chat-template semantics, the GGUF keys generation reads, Ollama's interface for a prompt-forced reading, and Agent's provider seam for an in-process consumer.

## Sequence

1. **Absorb:** the map and the distillation above.
2. **Design:** one blind round, `planner` (subjective) and `analyst` (objective), on one brief. It reconciles the units, claims, release bar, stops, deferral list, and the agreement bar. A quality read on the consumer's own use is set here, per the 2026-11-20 debrief's lesson.
3. **Implement, integrate, audit, and verify,** per `.agents/orchestration.md` § Campaign.
