Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the definition of a finished `@orkestrel/learn`. It runs
decisions and text generation for the Llama family and for Qwen3.5, from compressed or full-precision
GGUF files, at full strength on a server and in a browser, each on its own and the two together.
`@orkestrel/train`'s `ROADMAP.md` carries the training half. Every item holds `.orkestrel/learn/tenets.md`.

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
  (`.orkestrel/learn/research/qwen.md`). It covers decisions
  and generation, and imports skip the vision tower and the multi-token-prediction head. Close when
  learn agrees with Ollama on the same files, a Qwen3.5 decision head is read against SmolLM2's on a
  sealed set, and a judge call at the admitted limit meets its latency bar. Read the memory study's
  formal-record corrections on a fresh sealed study-register set against `tev1`: SmolLM2's heads
  missed them (`713e0af`).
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

Items 8 onward open on their trigger, not in sequence.

- **8.** When a host reports a close failure, or at the next unit that edits `FileSource.read` in
  `src/server/sources/FileSource.ts`, make a failing `handle.close()` in its `finally` keep the read's
  own outcome. Today it surfaces a raw host error. The R2 closure check raised it as an advisory on
  2026-11-20.
- **9.** When a consumer's bar falls under the judge's p50 at the admitted limit (120.6 ms on 15 Node
  workers, 2026-11-20), move normalize, rotation, and the residual add into the kernel. U10 measured
  that work at about 15 ms per call on the calling thread. Keep `PARITY_DIGEST` bit-equal under `strict`.
- **10.** When a unit shows a kernel needs to write a typed array its caller passed in, put the
  output-parameter exemption to the user. U10 showed one need: widening the base straight into the
  weight memory, worth up to 110 ms per load. Hold the temporary copy until then. Owner: the user.
- **11.** When an arm reads it above chance, add a constrained option readout to the judge beside the
  fitted heads.
- **12.** On the user's word, adopt TypeGPU and the `webgpu` package for item 5's kernels in place of
  WGSL written directly. Owner: the user.
- **13.** At the next `@orkestrel/codec` pass, move a byte-join primitive into codec, then replace
  learn's `joinBytes` and `@orkestrel/browser`'s `concatBytes` with it.
- **14.** When a runtime package owns digests, share one SHA-256 pattern with scaffold's
  `DIGEST_PATTERN`, and replace learn's `SHA256_PATTERN` with it.
- **15.** At the next sealed read, run it as a Study through `@orkestrel/study`, sealing the evidence and
  grading it separately, in place of the hand-built seal and digest steps the decision model's reads
  used.
- **16.** When a second package renders chat templates (likely item 4's Qwen3.5 templates, or
  `@orkestrel/train`'s fine-tuning item), move learn's Jinja subset into `@orkestrel/template`, by the
  user's direction of 2026-11-20. Template becomes a template language in the shape of
  `@orkestrel/html` and `@orkestrel/markdown`: one parse into a typed tree, then renders as projections
  of that tree, with nodes that interoperate with theirs, so a section of a chat response can be placed
  into a tree and rendered later. Keep today's `{{name}}` fill working for `@orkestrel/interpret` and
  `@orkestrel/scaffold`. Start from `.orkestrel/learn/research/template.md`, the fleet survey the user asked for.
