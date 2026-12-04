Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the definition of a finished `@orkestrel/infer`. It runs
decisions and text generation for the Llama family and for Qwen3.5, from compressed or full-precision
GGUF files, at full strength on a server and in a browser, each on its own and the two together.
`@orkestrel/train`'s `ROADMAP.md` carries the training half. Every item holds `.orkestrel/infer/tenets.md`.

Step 1 (items 4 and 7, `learn-step1-closed`), Step 2 (item 5, `learn-step2-closed`), Step 3 (`f85c7438`, `VERDICT: PASS`), Step 4 (`485abdae`, `VERDICT: PASS`; closing items 6, 9, 11, 20a, 22, and the forward/diagnostic portions of item 23 alongside `@orkestrel/train` items 2, 3, 4, 5, 8, 11a, 12, and 14), Step 5 (`60bd63db`, `@orkestrel/infer@0.0.1` and `@orkestrel/train@0.0.1` live on npm), Step 6a (`b66c262`, tag `v0.0.2`, `VERDICT: PASS WITH NOTES`; closing items 17 and 30 alongside `@orkestrel/train` item 21 part 1 and `@orkestrel/test@0.0.53` `b575a36`), Step 6b Phase 1 (`c2e77cc`, tag `v0.0.3`, `VERDICT: PASS`; closing items 23, 31, and 32 alongside `@orkestrel/train@0.0.3` `7ff4db7` and `@orkestrel/test@0.0.54`), Step 6b Phase 2 (`../worker` `v0.0.29` `6cddd8a` live on npm + `../infer-pwa` `a87e173..e351902` with OPFS atomic staging and live response streaming; closing item 24), Step 6c (`0f04d62..094c045`, `@orkestrel/pdf@^0.0.1` live on npm + `encodePDFPages` and `renderPDFImages` in `@orkestrel/infer`; closing item 36), Step 7a (`a5bbe2f..3dc50bf`, counter-seeded MixHash stochastic rounding and `BF16` LISA dithering; closing item 33), and Step 8a (`3742264..ebca486`, difference-form Compact `WY` `C = 64` Gated DeltaNet backward and prefill; closing item 34) are closed. Wave 0 also landed Step 8b Slice 8b-1 (`f1393a2..dfb3e0b`, `granitemoe` CPU/WASM MoE core, lookahead prefetch, and 3D LoRA adapters), `@orkestrel/study` `#15` (`../study` `a6e818e..597183c`, `VERDICT: PASS`, ready for `0.0.34`), `@orkestrel/interpret` Step 7b-1 (`../interpret` `3c098e9..ecc6d4e`, deterministic `Narrator.verify` read-back), and `@orkestrel/train` Step 7a (`s7a` `ebdcd9a`) + Step 7b-2 (`s7b-core` `fec8b18`) certified on branches ahead of `@orkestrel/infer@0.0.4`. Closed items leave this file without reusing their numbers. Release R1 (`@orkestrel/infer@0.0.4`, `@orkestrel/study@0.0.34`) carries Steps 6c, 7a, 8a, and 8b-1; Steps **8c-1, 8b-2, 7b-3, 8c-2, and 10** cover `0.0.5+`.

- **10.** When a unit shows a kernel needs to write a typed array its caller passed in, put the
  output-parameter exemption to the user. U10 showed one need: widening the base straight into the
  weight memory, worth up to 110 ms per load. Hold the temporary copy until then. Owner: the user.
- **12.** Retire the external TypeGPU placeholder to the standalone in-house `@orkestrel/wgsl` package (real WGSL fragments and statements paired with static struct/DAG precompilation and prepared execution over `GPUDevice` from Browser or Node `webgpu`, replacing bespoke WebGPU shader/uniform/bind-group boilerplate without external AST/math transpiler dependencies).
- **13.** At the next `@orkestrel/codec` pass, move a byte-join primitive into codec, then replace
  infer's `joinBytes` and `@orkestrel/browser`'s `concatBytes` with it.
- **14.** When a runtime package owns digests, share one SHA-256 pattern with scaffold's
  `DIGEST_PATTERN`, and replace infer's `SHA256_PATTERN` with it.
- **15.** Item 2's agreement read ran as a Study through `@orkestrel/study` (2026-11-21), keeping a
  hand-built set digest. `@orkestrel/study` closed all four prerequisite defects on `2026-12-03`
  (`../study` `a6e818e..597183c`, `VERDICT: PASS`, ready for `0.0.34`): `'worker_threads'` admission,
  optional `@orkestrel/agent` peer with zero runtime imports, transitive `node_modules/@orkestrel/*`
  nested-root resolution, single-writer lock with budgeted pause/resume, and Ville `e`-process
  `advanceStudyWager` + `StudySeries` early stop. At the next sealed read in `@orkestrel/infer`, take
  the set's digest from `@orkestrel/study@0.0.34` in place of the hand-built digest after a probe
  proves the two equal on item 2's sealed set.
- **18.** When a second package streams text from token bytes, or draws from logits, move infer's
  text assembly (`buildCompletion`, `computeStopHoldback`, and `isStop`) or its sampler out of infer,
  after `@orkestrel/codec`. A new package for them is the user's call.
- **19.** On the user's word, after infer and train are published, generate images (the user,
  2026-11-28: "Image generation would be a separate model family, so it's not in the current plan,
  but make sure to record that for a future plan"). Qwen3.5's vision tower reads images and writes
  none, so this is a new model family:
  - most likely a diffusion model, which refines noise into an image over many steps and decodes it
    to pixels;
  - or a model whose image tokens its own decoder turns into pixels.

  Its design round picks the family and a small model that fits one 4 GiB memory, by
  `.orkestrel/infer/tenets.md`, "Small and fine-tunable". The output is pixels:
  - written as PNG on both hosts, over the inflate step 1 builds and a deflate beside it;
  - a page may also hand them to the browser's own encoders for JPEG or WebP.

  No JPEG encoder is needed (the user, 2026-11-28: no npm package for test images).

- **20.** **Layer/head zeroed-copy ablation and causal activation patching**
  (`.orkestrel/infer/research/editing.md`, `.orkestrel/infer/research/retraining.md`; item `20a`
  `traceSections` shipped in Step 4 `s4-train-harness`): run upgraded Empirical-Fisher `traceSections`
  (`@orkestrel/train` `#19`) first so opposite-polarity defects are not cancelled out; open zeroed-copy
  layer and head ablation (1 to 2 h) followed by full `O(layers * tokens)` causal activation patching
  (3 to 4.5 h total with audit) when a sealed read isolates an error class that an adapter fit leaves
  unresolved (Step 4 recorded a `SmolLM2-135M` numerical-inequality floor at `0.50` that LoRA and
  LISA `section` fits left open).
- **21.** After `@orkestrel/infer` and `@orkestrel/train` publish, as the first added model family
  (the user, 2026-11-29: "Agreed, make sure it is part of the plans"), run mixture-of-experts models:
  a router that sends each token to a few expert blocks, top-k selection, shared experts, resident
  `F32` router lookahead (`residual_scale = 0.22` one-layer speculative expert prefetch into staging
  with synchronous exact verification), the expert matrices in the GGUF names llama.cpp reads, and
  kernels on both hosts (`src/core` WASM + Chromium WebGPU). The first file is IBM's
  `granite3.1-moe:1b-instruct-q4_K_M` from Ollama (1.33B weights, 0.43B active, 834 MB, resident in
  memory without paging), read against Ollama on a sealed set
  (`.orkestrel/infer/research/clustering-moe.md`; OPFS/SSD cold-expert paging past memory bounds is
  item 27). **Wave 0 (`2026-12-03`)** closed **Step 8b-1** (`f1393a2..dfb3e0b`, `VERDICT: PASS`):
  `granitemoe` architecture, router, lookahead prefetch, CPU/WASM forward and backward, and 3D LoRA
  adapters (`0.0.4`). **Step 8b-3** (`@orkestrel/train` `#13` MoE 3D adapters) runs in Wave 1B after
  `@orkestrel/infer@0.0.4` publishes. **Step 8b-2** (`granitemoe` WebGPU forward/backward and live
  Ollama sealed parity) runs in Wave 1C **after Step 8c-1 (`#38`)** so WebGPU MoE training and parity
  checks run on the repaired `attendBwd` and coalesced backward engine.
- **25.** **Post-publish `tev1` and decision-head evaluations** (Wave 2A / Step 7b-3, carried from
  item 6; the user, 2026-11-25 and 2026-11-28): after `@orkestrel/interpret@0.0.31` and
  `@orkestrel/infer@0.0.5` publish and non-hosted rows exist (`.orkestrel/infer/tenets.md`,
  "Provenance"), evaluate (a) a Qwen3.5 decision head against SmolLM2's on a sealed set, (b) the
  memory study's formal-record corrections on a fresh sealed study-register set against `tev1`
  (`713e0af`), and (c) an item 6 fine-tuned adapter against `tev1`.
- **26.** **Qwen3.5 Hugging Face Safetensors base loader** (2.5 to 3.5 h; the user, 2026-11-25, asking to
  support Hugging Face after publication): extend `importBase` and `importShards` beyond
  Llama checkpoints to import raw Qwen3.5 Safetensors base checkpoints into GGUF, on the user's word
  after `0.0.1` publishes.
- **27.** **SSD/OPFS capacity-multiplier streaming** (`.orkestrel/infer/research/ssd-paging.md`,
  2 to 2.5 h shared pager plus adapter work; Track B, deferred while `granitemoe` fits resident at
  834 MB): build one positioned-slice pager (`ByteSourceInterface` / Chromium OPFS `SyncAccessHandle` in
  Worker + Node `FileSource`) with Hawkes-`GDSF` frequency-cost eviction (replacing plain LRU)
  supporting (a) optional 2-layer ping-pong dense streaming for models exceeding `2 GiB` GPU /
  `4 GiB` WASM32 limits and (b) MoE cold-expert paging alongside LRU/Hawkes hot-expert caching under
  item 21 (`infer-pwa` OPFS hot-swap closed under item 24 without requiring this pager).
- **28.** **`@orkestrel/template` `Infinity` expression alignment** (triggered on next `@orkestrel/template`
  release past `0.0.20`): re-enable `{{ 1e400 }}` non-finite literal parity in `ChatTemplate` /
  `tests/setup.ts` after `isTemplateExpression` aligns with `decodeTemplateNumber` /
  `renderTemplateNumber`.
- **29.** **"Works well first, limits later" speed-bars and hardening pass** (`.orkestrel/infer/tenets.md`,
  Track B): close unbarred speed gaps (`SmolLM2-135M` decode past `3x` Ollama's, `Qwen3.5` vision
  first-token at `4.25x` Ollama's), `4B` graphics/image checks, concurrent `BatchScheduler`
  `M_knee = 32` prefill pacing behind measured inter-token stalls, one `k >= 4` / post-`#32`
  Varentropy `T = 0` horizon re-read (shelved permanently on a second miss), the `(3d)` CPU WASM
  bounded futex/spin probe (`spin` window before `Atomics.wait` and final-worker `Atomics.notify` in
  `NodeThreadHost` and `KERNEL_PROGRAM`, deferred post-Wave 2 on the user's word), and wider
  quantization/host coverage read through item `#30` after functional milestones ship.
- **35.** **Per-block `U_32` Rademacher–Walsh–Hadamard `'Q4_0'` paged KV cache** (Track B, triggered
  only when a long-context workload exceeds the `Q8_0` KV arena budget and real-model RoPE keys clear
  `cos >= 0.995` over unrotated `'Q4_0'`, `3 to 4 h`; `math-physics-frontiers.md` `P1b`): head-wide
  `U_256` rotation is permanently closed by `P1` isotropic crest inflation.
- **37.** **Shared image, codec, and byte-source extraction evaluation (open after Step 6c):**
  duplication between `@orkestrel/infer` and `@orkestrel/pdf@0.0.1` is established as of `2026-12-03`
  (two JPEG decoders, two bounded inflaters, identical `PDFSourceInterface` / `ByteSourceInterface`
  contracts). Evaluate centralizing shared image, byte-source, and codec primitives into
  `@orkestrel/codec` and `@orkestrel/image`.
- **38.** **Step 8c-1: WebGPU backward throughput repair, pass coalescing, `f16` readout cache, and
  `(3f)` DOM-free core GPU seam** (Wave 1C, sequenced ahead of Step 8b-2; approved deep-round `GO`
  rulings of `2026-12-03`):
  - Rewrite `BACKWARD_PASS_SOURCES.attendBwd` to remove `O(L^2 D^2)` inner-loop recomputation
    (`5,149.42 ms` / `71.9%` of `7,158.31 ms` GPU backward time in `tmp/units/s8a-wy-benchmark.json`)
    using collaborative workgroup tiling and a `prepDelta` pass (bar: `attendBwd <= 450 ms`, whole
    `Qwen3.5-0.8B` `L = 256` step `<= 3,500 ms` / stretch `<= 2,600 ms` from `8,073.9 ms`);
  - Port single-pass compute coalescing and bind-group caching from `GraphicsForward` into
    `GraphicsBackward`, raise `BACKWARD_LIMITS.uniformCapacity` to `16_384`, and remove the `36`
    mid-readout `onSubmittedWorkDone()` waits (`915.6 ms` host overhead);
  - Cache `[64, 248320]` `f16` logits (`31.78 MiB`, inside the `57.99 MiB` VRAM freed by Step 8a)
    between Pass 1 and Pass 2 of `#readoutBackward` to skip the second readout GEMM (with 2-pass
    fallback on smaller buffer limits), plus `shader-f16` (`F32`-accumulated) backward tiles when
    `strict` is `false`;
  - Relocate DOM-free `GraphicsForward`, `GraphicsBackward`, and GPU helpers into `src/core` (`(3f)`),
    re-exported from `./browser` and `./server` with borrowed `device?: GPUDevice` ownership
    (`destroy()` leaves caller-owned devices alive) and deterministic `InferError` `code: 'HOST'`
    refusal when neither `options.device` nor `globalThis.navigator?.gpu` exists (zero `src/server`
    imports of `src/browser`; bundled headless Chromium RPC bridge stays excluded).
- **39.** **Step 8c-2: Forward-only WGSL `dot4I8Packed` quantization probe (`(3a)`) and decode
  profile gate** (Wave 2B `PROBE-FIRST`; `strict` `false` only, leaving `0.0.1` `strict: true` digests
  bit-identical):
  - Run a solo GPU timestamp-query decode profile reading wall time against summed pass time per
    program (gating `(3a)` and conditional Split-K `M = 1` narrow-row GEMV);
  - Probe forward-only `dot4I8Packed` activation quantization (`ShaderFeatures.packed`, gated on
    `wgslLanguageFeatures` `'packed_4x8_integer_dot_product'`, reusing `ACTIVATION_FORMATS` and
    avoiding the taken GGUF `Q8_1` format name) on `Q8_0` and `Q4_K`/`Q5_0`/`Q6_K`, promoting only on
    net speedup `>= 1.20x` (`Q8_0`) or `>= 1.35x` (`Q4_K`), `maxLogitDiff <= 5e-3`, and `0` accuracy
    drop on `tev1:0.8b`.
- **40.** **Track B architecture and GPU hardware deferrals and permanent `KILL` entries (`2026-12-03`
  deep-round rulings, `0 h` committed):**
  - _Physical-vs-logical block schedule (`blocks`, `schedule`, `step` on `Architecture`, `AdapterPair`,
    and `SectionEntry`):_ deferred until a `100M–1.5B` layer-shared base enters an active consumer or
    Step 9 opens with a tied design;
  - _Dense-to-MoE (`Sparse Upcycling`) and Dense-to-Looped (`Relaxed Recursive`) conversion:_ deferred
    to `studies/` and `@orkestrel/train` until backward throughput reaches `5,000` tokens/s on the
    reference host or a consumer triggers a sealed `studies/` probe beating dense LoRA and a
    uniform-router null control;
  - _`Ouro`, `Zamba2`, and `Huginn` model families:_ deferred until upstream `llama.cpp` ships a
    reference architecture inside the `100M–1.5B` envelope and the user gives the word;
  - _`(3g)` `chromium-experimental-subgroup-matrix`:_ deferred with zero guard code until W3C WebGPU
    ships unflagged on Windows Dawn D3D12 and macOS Metal and post-`8c` GEMM share exceeds `45%`;
  - _Permanent `KILL` entries (do not reopen):_ dynamic per-token `Ouro` early-exit in `Backbone`,
    `(3e)` phantom-typed WGSL/WASM AST/DSL shader builder, backward `DP4A` (`dot4I8Packed` on
    gradients), elementwise backward fusion (`1.58%` GPU share), padding-free sequence packing,
    redundant tiled cross-entropy reimplementation (already shipped at `VOCABULARY_STRIP = 16_384`),
    and the `2026-12-02` `math-physics-frontiers.md` cuts (head-wide `U_256` Hadamard KV, Riemannian
    `ScaledGD` LoRA, Kahan 2-`BF16`, and `Muon` on `<10M` micro-models).
