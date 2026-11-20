Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the definition of a finished `@orkestrel/learn`. It runs
decisions and text generation for the Llama family and for Qwen3.5, from compressed or full-precision
GGUF files, at full strength on a server and in a browser, each on its own and the two together.
`@orkestrel/train`'s `ROADMAP.md` carries the training half. Every item holds `.orkestrel/learn/tenets.md`.

- **1.** Close the decision model: read the memory study's endurance sentences under the rules in
  `.orkestrel/learn/research/probes.md` § The study: fixed before training. After the fleet wave closes,
  adopt scaffold 0.0.144, contract 0.0.27, codec 0.0.13, and agent `^0.0.48`. Close when every part of
  `.orkestrel/learn/plan.md` § Exit criterion holds and every gate is green.
- **2.** Generate text on the Llama family: streaming, one token at a time, over a key-value cache.
  Include sampling (greedy, temperature, top-k, and top-p) that repeats exactly under a seed, the chat
  template the GGUF file carries, and stop rules. Start on SmolLM2-135M, then prove one larger
  Llama-family base. Close when:
  - on the same GGUF file, learn's next token agrees with Ollama's (a dedicated CPU daemon, never port 11434) on a sealed prompt set, read with the prompt forced;
  - Node and Chromium write identical tokens under one seed;
  - tokens per second on Node and in Chromium are measured, and that reading becomes the item's bar;
  - a real consumer streams generated text in-process.
- **3.** Read compressed GGUF files: `Q8_0`, and the 4-bit formats Ollama ships for the fleet's
  `qwen3.5:*-q4` tags. Close when learn loads Ollama's own files and agrees with Ollama on them, as
  item 2 reads agreement.
- **4.** Run Qwen3.5's text model, 0.8B first, then 2B and 4B: Gated DeltaNet layers, gated full
  attention with partial rotary, and the `Split` pre-tokenizer
  (`.orkestrel/learn/research/probes.md` § Qwen3.5-0.8B, read for the next phase). It covers decisions
  and generation, and imports skip the vision tower and the multi-token-prediction head. Close when
  learn agrees with Ollama on the same files, a Qwen3.5 decision head is read against SmolLM2's on a
  sealed set, and a judge call at the admitted limit meets its latency bar. Read the memory study's
  formal-record corrections on a fresh sealed study-register set against `tev1`: SmolLM2's heads
  missed them (`.orkestrel/learn/research/probes.md` § The study register: the read).
- **5.** Bring each host to full strength, on its own and together:
  - **Browser:** WebGPU kernels in WGSL (TypeGPU waits for the user's word), the base file cached
    through `@orkestrel/indexeddb`, and load and generation progress through `@orkestrel/emitter`.
  - **Server:** concurrent requests over a pool of backbones through `@orkestrel/pool`, and model files
    served by byte range to browsers.
  - **Together:** a page loads a model from the server and runs it locally, or hands the work to the
    server when the device can't run it.

  Close when each host meets its speed bar (on the CPU, within about 3× of Ollama's CPU daemon on the
  same file, set exactly from the item's first reading; in the browser, the GPU path faster than the
  CPU path) and a page-and-server proof runs both ways.

- **6.** Load the adapters `@orkestrel/train` writes: GGUF LoRA adapters that llama.cpp also reads, over
  both families, in decisions and generation. It opens with `@orkestrel/train`'s fine-tuning item and
  closes with it, and it closes only when an adapter meets `tev1` on the memory study's formal-record
  corrections on a fresh sealed study-register set, the condition the rare-class stop carried here.
- **7.** Complete Qwen3.5: image input through the vision tower, the multi-token-prediction head for
  faster generation, and the thinking and tool-call chat formats. Close when learn agrees with Ollama
  on images and on generation.
