Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the definition of a finished `@orkestrel/learn`. It runs
decisions and text generation for the Llama family and for Qwen3.5, from compressed or full-precision
GGUF files, at full strength on a server and in a browser, each on its own and the two together.
`@orkestrel/train`'s `ROADMAP.md` carries the training half. Every item holds `.orkestrel/learn/tenets.md`.

- **4.** Run Qwen3.5's text model, 0.8B first, then 2B and 4B: Gated DeltaNet layers, gated full
  attention with partial rotary, and the `Split` pre-tokenizer
  (`.orkestrel/learn/research/qwen.md`). It covers decisions and generation from Ollama's files,
  which hold no vision tower and no multi-token-prediction head; a Hugging Face checkpoint waits for
  the user's word after learn's completion. Close when learn agrees with Ollama on the same files,
  and `@orkestrel/train` trains and reads a head on this base on both hosts, over rows no hosted
  model wrote or labelled. The first chunk, Qwen3.5-0.8B's `q8_0` file, closed on 2026-11-26
  (`.orkestrel/learn/plan.md`); its judge call at the 128-token limit read p50s of 605.6 ms and
  499.5 ms at depth 12 on 15 Node workers in two solo runs, and its 450 ms bar moved to item 5 by
  the user's ruling of that day. The second chunk runs the 2B and 4B files. Two reads wait for rows
  no hosted model wrote or labelled, after learn and train are complete
  (`.orkestrel/learn/tenets.md`, "Provenance"; the user, 2026-11-25): a Qwen3.5 decision head
  against SmolLM2's on a sealed set, and the memory study's formal-record corrections on a fresh
  sealed study-register set against `tev1`, which SmolLM2's heads missed (`713e0af`). The address
  test past byte 2³¹ landed ahead of the first chunk, in both kernel integration suites. The second
  chunk takes item 3's deferrals that name it (`guides/learn.md` § Deferred and limits): `BF16` held
  resident, the 4-bit K formats against Ollama on every matrix kind, SmolLM2-360M-Instruct's
  compressed files, and a look at matching Ollama's AVX2 `Q8_0` activation rounding if its files
  show item 3's near-tie pattern.
- **5.** Bring each host to full strength, on its own and together:
  - **Browser:** WebGPU kernels in WGSL (TypeGPU waits for the user's word), the base file cached
    through `@orkestrel/indexeddb`, and load and generation progress through `@orkestrel/emitter`.
  - **Server:** concurrent requests over a pool of backbones through `@orkestrel/pool`, and model files
    served by byte range to browsers.
  - **Together:** a page loads a model from the server and runs it locally, or hands the work to the
    server when the device can't run it.
  - **Candidates, each decided by a measurement** (`.orkestrel/learn/research/delivery.md`): the
    Cache API beside `@orkestrel/indexeddb` for the browser's copy, as Transformers.js caches; a
    per-device choice among a model's compressed files; general-purpose compression of served bytes,
    which saved 3% on Ollama's SmolLM2-135M `q4_K_M` file, 5% on its `q8_0` file, 22% on learn's BF16
    import, and 29% on BF16 with each value's bytes split by position (zstd, 2026-11-22); and a
    compressed key-value cache.
  - **Item 3's speed deferrals:** the built compressed kernels timed against the F32 kernel at 1 and
    64 tokens (`Q5_0` and `Q6_K` untimed), a speed gate per compressed file, and a real compressed
    file generating in Chromium through the page harness.
  - **Item 4's latency bar:** a judge call on Qwen3.5-0.8B's `q8_0` file at the 128-token limit
    within 450 ms at depth 12 on 15 Node workers, where it read p50s of 605.6 ms on 2026-11-25 and
    499.5 ms on 2026-11-26 (the user's ruling, 2026-11-26). Read the spread over repeated solo runs,
    with the host's other load recorded and only the model under test loaded, before the bar is held
    (`.orkestrel/debrief.md` D92).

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
- **15.** Item 2's agreement read ran as a Study through `@orkestrel/study` (2026-11-21), but kept a
  hand-built set digest. At the next sealed read, take the set's digest from `@orkestrel/study` in
  place of the hand-built one, after a probe proves the two equal on item 2's sealed set. At the next
  `@orkestrel/study` pass, fix the three defects item 2 met: its keyed replay re-verifies the whole
  sealed result for each trial, which is too slow at 336 trials; its loader refuses `worker_threads`;
  and `@orkestrel/study/server` imports `@orkestrel/agent` statically. Item 4 met a fourth: Study runs
  one trial or all of them, not a resumable group within a time budget, so the Qwen3.5 recording paid
  one startup per trial (`.orkestrel/debrief.md` D97).
- **16.** When a second package renders chat templates (likely item 4's Qwen3.5 templates, or
  `@orkestrel/train`'s fine-tuning item), move learn's Jinja subset into `@orkestrel/template`, by the
  user's direction of 2026-11-20. Template becomes a template language in the shape of
  `@orkestrel/html` and `@orkestrel/markdown`: one parse into a typed tree, then renders as projections
  of that tree, with nodes that interoperate with theirs, so a section of a chat response can be placed
  into a tree and rendered later. Keep today's `{{name}}` fill working for `@orkestrel/interpret` and
  `@orkestrel/scaffold`. Start from `.orkestrel/learn/research/template.md`, the fleet survey the user asked for.
  Read the moved engine against a second Jinja engine that runs without Python, such as llama.cpp's:
  item 2's audit (2026-11-21) could check the subset only against references derived by hand from
  Jinja's documented semantics.
- **17.** At the next `@orkestrel/test` pass, add a host-load reader to its server face, reading the
  CPU busy share and free memory over a measurement, so every speed reading reports the host's other
  load from one shared reader, as `.claude/rules/quality.md` § Performance asks. Item 2's speed
  probes built five copies of one.
- **18.** When a second package streams text from token bytes, or draws from logits, move learn's
  text assembly (`buildCompletion`, `computeStopHoldback`, and `isStop`) or its sampler out of learn,
  after `@orkestrel/codec`. A new package for them is the user's call.
