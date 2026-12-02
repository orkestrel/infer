Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the definition of a finished `@orkestrel/learn`. It runs
decisions and text generation for the Llama family and for Qwen3.5, from compressed or full-precision
GGUF files, at full strength on a server and in a browser, each on its own and the two together.
`@orkestrel/train`'s `ROADMAP.md` carries the training half. Every item holds `.orkestrel/learn/tenets.md`.

On 2026-11-28 the user ordered the rest as five steps (`.orkestrel/learn/plan.md` § Sequence), and
kept every piece before publication: "they are still important parts of the packages, I wouldn't
want to publish without them". Items 4 and 7 closed in step 1 (`learn-step1-closed`, `36187ae`;
audit closed at `60c3611` on 2026-11-29). Item 5 closed in step 2 on 2026-11-30
(`learn-step2-closed`, `bb24b76`; independent `orkestrel-falsify` audit closed at `a153502`,
`VERDICT: PASS`). Step 3 (`.orkestrel/learn/designs/prepare-finetuning.md`, item 16 and item 6's
preparation loader alongside `@orkestrel/train` item 2's file formats) closed on 2026-12-01
(`.orkestrel/learn/step3-audit-verdict.md`, `VERDICT: PASS`; `@orkestrel/template@0.0.18`
`3bb22d7`, `@orkestrel/learn` `f85c7438`, `@orkestrel/train` `7f0bea4`). Step 4 (Waves 4A–4D,
`.orkestrel/learn/designs/step4-scope-audit.md` and `.orkestrel/learn/designs/finetune-and-perf.md`)
executes item 6 alongside pulled items 9, 11, 20a (`traceSections`), 22, 23, continuous batching
(`BatchScheduler.step`, paged KV, prefix cache, `F16`/`Q8_0` KV across CPU and WebGPU), WASM SIMD
(`2x4` `F32`/`BF16` and `4x4` quantized block tiling, Relaxed `i8 * u7` dot on `Q5_0`/`Q4_K`/`Q6_K`,
adaptive worker sizing), and Chromium WebGPU acceleration (`subgroups`,
`shader-f16`, 2D tiled GEMM, GPU `argmax`/`topK`, off-main-thread `WorkerForward`) paired with
`@orkestrel/train` items 2, 3, 4, 5, 8, 11a (`diffWeights`), 12, and 14. The release follows in
step 5.

- **6.** Load the adapters `@orkestrel/train` writes: GGUF LoRA adapters that llama.cpp also reads, over
  both families, in decisions and generation. Its loader and four-runtime unmerged/merged GGUF LoRA
  plus PEFT interop landed in step 3 (`f85c7438`).
  - Because `ollama.exe` `0.40.19` removed runtime LoRA `ADAPTER` support (2026-11-30 probe and
    user ruling), runtime unmerged GGUF LoRA interop is proved against `learn` and bundled
    `llama.cpp` (`llama-server --lora`) across both families, while `ollama.exe` `0.40.19` loads and
    serves `@orkestrel/train`'s `mergeGGUF`-merged weights through `/api/create` on both families.
  - Step 4 Wave 4D closes item 6 with `@orkestrel/train` item 2, when learn and bundled `llama.cpp`
    load train's fitted adapter across both families, `ollama.exe` `0.40.19` serves the `mergeGGUF`-merged
    file (`Q8_0` and `F32`), and both LoRA and surgical/LISA section-retrained models beat the
    untrained headroom on `../train/studies/records/` (`permit` `countFlips <= 0.01875`, user rulings
    of 2026-11-28 and 2026-11-30).
  - After `@orkestrel/learn` and `@orkestrel/train` publish, after rows exist that no hosted model
    wrote or labelled (`.orkestrel/learn/tenets.md`, "Provenance"; the user, 2026-11-25 and
    2026-11-28), read a Qwen3.5 decision head against SmolLM2's on a sealed set, the memory
    study's formal-record corrections on a fresh sealed study-register set against `tev1`
    (`713e0af`), and item 6's fine-tuned adapter against `tev1`.

Items 9 onward list Step 4 pulled capabilities and post-publish triggered items (retired items 8 and 16 closed in main and `@orkestrel/template@0.0.18`).

- **9.** **Pulled into Step 4 Wave 4A (`s4-learn-core-math`):** emit fused WASM `normalize`, `rotate`,
  `unit`, `decay`, and `add` exports in `buildKernel` (dispatched across worker shares; `f64` lane
  order under `strict` keeping `PARITY_DIGEST` bit-equal and vectorized `f32x4` under `strict: false`),
  eliminating scalar JS loops across both inference and Step 4 training passes while targeting
  `<= 390 ms` p50 on depth-12 `Qwen3.5-0.8B` (under the 450 ms bar).
- **10.** When a unit shows a kernel needs to write a typed array its caller passed in, put the
  output-parameter exemption to the user. U10 showed one need: widening the base straight into the
  weight memory, worth up to 110 ms per load. Hold the temporary copy until then. Owner: the user.
- **11.** **Pulled into Step 4 Wave 4C (`s4-learn-constrained`):** add constrained candidate option readout
  to `LearnJudge` over `Backbone.score` (and `BatchScheduler` shared prompt KV) beside fitted
  decision heads, preventing `<think>` and formatting refusals on `noul`/`choice` answers.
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
- **17.** At the next `@orkestrel/test` pass, add a host-load reader to its server face, reading the
  CPU busy share and free memory over a measurement, so every speed reading reports the host's other
  load from one shared reader, as `.claude/rules/quality.md` § Performance asks. Item 2's speed
  probes built five copies of one.
- **18.** When a second package streams text from token bytes, or draws from logits, move learn's
  text assembly (`buildCompletion`, `computeStopHoldback`, and `isStop`) or its sampler out of learn,
  after `@orkestrel/codec`. A new package for them is the user's call.
- **19.** On the user's word, after learn and train are published, generate images (the user,
  2026-11-28: "Image generation would be a separate model family, so it's not in the current plan,
  but make sure to record that for a future plan"). Qwen3.5's vision tower reads images and writes
  none, so this is a new model family:
  - most likely a diffusion model, which refines noise into an image over many steps and decodes it
    to pixels;
  - or a model whose image tokens its own decoder turns into pixels.

  Its design round picks the family and a small model that fits one 4 GiB memory, by
  `.orkestrel/learn/tenets.md`, "Small and fine-tunable". The output is pixels:
  - written as PNG on both hosts, over the inflate step 1 builds and a deflate beside it;
  - a page may also hand them to the browser's own encoders for JPEG or WebP.

  No JPEG encoder is needed (the user, 2026-11-28: no npm package for test images).

- **20.** **Split between Step 4 and post-publication:** **Step 4 Wave 4C (`20a`, in `s4-train-harness`)**
  adds `traceSections` (per-layer and per-matrix gradient-norm attribution over Step 4's backward pass
  in `learn` and `@orkestrel/train`, selecting blocks and matrices for surgical/LISA section retraining).
  Full `O(layers * tokens)` causal activation-patching sweeps (`20b`, `.orkestrel/learn/research/editing.md`)
  remain post-publication when a sealed read isolates a generated-text error class that an adapter fit
  leaves unresolved.
- **21.** After learn and train are published, as the first model family added then (the user,
  2026-11-29: "Agreed, make sure it is part of the plans"), run mixture-of-experts models: a router
  that sends each token to a few expert blocks, top-k selection, shared experts, the expert matrices
  in the GGUF names llama.cpp reads, and the kernels on both hosts. Pair LRU hot-expert caching
  with cold-expert paging over `ByteSourceInterface` / Chromium OPFS `SyncAccessHandle`
  (`.orkestrel/learn/research/ssd-paging.md`) to exceed Chromium's `2 GiB` WebGPU and `4 GiB`
  WASM32 total-size ceilings. The first file is IBM's `granite3.1-moe:1b-instruct-q4_K_M` from Ollama
  (1.33 billion weights, about 0.43 billion active, 834 MB), read against Ollama on a sealed set
  (`.orkestrel/learn/research/clustering-moe.md`; 6 to 8 hours, and about 2 for the browser's GPU
  path). `@orkestrel/train` item 13 trains it.
- **22.** **Schema and grammar-constrained decoding (pulled into Step 4 `W4.1b` `s4-learn-schema-mask`):**
  lift `LearnProvider`'s refusal of `options.schema` (`guides/learn.md` § Deferred and limits) by
  implementing `SchemaMask` (`compileSchemaGrammar`) JSON-schema and grammar-constrained token masking
  in `src/core` over `@orkestrel/contract` schemas on both Node and Chromium so 135M–1.5B models
  reliably emit structured tool and JSON outputs.
- **23.** **WebGPU (`GraphicsForward`) feature parity and hybrid-GPU diagnostics (pulled into Step 4
  Wave 4B `s4-learn-webgpu` / `W4.2b` and `W4.5b`):** bring `GraphicsForward` to parity with CPU
  `ThreadForward` by adding GPU multi-slot KV and DeltaNet `save`/`load`, `prefill`/`verify` plus
  WebGPU MTP `Drafter` support, explicit selected-adapter diagnostics (vendor, architecture,
  integrated-vs-discrete tier, and `subgroups`/`shader-f16` capability flags) in `chooseDevice`, and
  image-embedding `predict` plus WGSL vision `Encoder` passes.
- **24.** **Offline-first single-bundle static PWA and local COOP/COEP launcher** (after step 5
  publication): package the offline browser app as a static-served-offline PWA (Service Worker
  asset caching, `@orkestrel/indexeddb` `CachedSource` for base GGUFs, `IndexedDBCheckpointStore`
  for resumable adapters and checkpoints, OPFS `SyncAccessHandle` multi-model hot-swapping per
  `.orkestrel/learn/research/ssd-paging.md`, plus a 1-command local `http://127.0.0.1` launcher built
  on `@orkestrel/server` with `COOP: same-origin` and `COEP: require-corp` security headers) so the
  app runs offline after first load with full WebGPU, 15-worker `SharedArrayBuffer` WebAssembly, and
  persistent IndexedDB. Capitalize on `@orkestrel/worker` — extending it with a `./browser` Service
  Worker and Web Worker surface and reusing its core `createWorker` (`Queue` plus `Pool`) for
  background inference, training, and merge jobs — while keeping raw `file://` as an optional
  degraded single-threaded (`SerialExecutor` plus `<input type="file">`) fallback only.
