Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the definition of a finished `@orkestrel/infer`. It runs
decisions and text generation for the Llama family and for Qwen3.5, from compressed or full-precision
GGUF files, at full strength on a server and in a browser, each on its own and the two together.
`@orkestrel/train`'s `ROADMAP.md` carries the training half. Every item holds `.orkestrel/infer/tenets.md`.

Step 1 (items 4 and 7, `learn-step1-closed`), Step 2 (item 5, `learn-step2-closed`), Step 3 (`f85c7438`, `VERDICT: PASS`), Step 4 (`485abdae`, `VERDICT: PASS`; closing items 6, 9, 11, 20a, 22, and the forward/diagnostic portions of item 23 alongside `@orkestrel/train` items 2, 3, 4, 5, 8, 11a, 12, and 14), Step 5 (`60bd63db`, `@orkestrel/infer@0.0.1` and `@orkestrel/train@0.0.1`), Step 6a (`b66c262`, tag `v0.0.2`, closing items 17 and 30 alongside `@orkestrel/train` item 21 part 1 and `@orkestrel/test@0.0.53` `b575a36`), Step 6b Phase 1 (`c2e77cc`, tag `v0.0.3`, closing items 23, 31, and 32 alongside `@orkestrel/train@0.0.3` `7ff4db7` and `@orkestrel/test@0.0.54`), Step 6b Phase 2 (`@orkestrel/worker@0.0.29` `6cddd8a` and `infer-pwa` `a87e173..e351902`, closing item 24), Step 6c (`0f04d62..094c045`, `@orkestrel/pdf@0.0.1` `9f47385`, closing item 36), Step 7a (`a5bbe2f..3dc50bf`, closing item 33), Step 8a (`3742264..ebca486`, closing item 34), Step 8b-1 (`f1393a2..dfb3e0b`), Release R1 (`bfca0db`: `@orkestrel/infer@0.0.4`, `@orkestrel/study@0.0.34` `266c33a`, `@orkestrel/interpret@0.0.31` `0ef7a09`, `@orkestrel/train@0.0.4` `12597d1`), Step 8c-1 (`edb6c49..730fa5a`, closing item 38), Step 8b-2 synthetic WebGPU (`7c762d8`), and `@orkestrel/wgsl@0.0.1` `M3` (`5c6a0bc`, `GraphicsEncoder`, shipped in `@orkestrel/infer@0.0.5` `70d57b7` beside `@orkestrel/train@0.0.5` `bac857b` and `@orkestrel/wgsl@0.0.1` `3200702`) are closed. Closed items leave this file without reusing their numbers. Remaining Track A work spans `M4` (item 12), live Ollama `granitemoe` parity (item 21) plus set-digest adoption (item 15), Step 8c-2 (`#39`), Wave 2A (`#25`), and hygiene items.

- **10.** When a unit shows a kernel needs to write a typed array its caller passed in, put the
  output-parameter exemption to the user. U10 showed one need: widening the base straight into the
  weight memory, worth up to 110 ms per load. Hold the temporary copy until then. Owner: the user.
- **12.** Retire the external TypeGPU placeholder to the standalone in-house `@orkestrel/wgsl` package (`GraphicsEncoder` landed in `@orkestrel/infer@0.0.5` `5c6a0bc` on `@orkestrel/wgsl@^0.0.1`; remaining scope is `M4` migrating `GraphicsForward` and `GraphicsBackward` onto `@orkestrel/wgsl@^0.0.3` with `WGSLBatch.copy` and `WGSLBatch.clear`, retiring `PassBindCache`, `BackwardPassBatch`, and legacy shader/uniform/bind-cache helpers).
- **13.** At the next `@orkestrel/codec` pass, move a byte-join primitive into codec, then replace
  infer's `joinBytes` and `@orkestrel/browser`'s `concatBytes` with it.
- **14.** When a runtime package owns digests, share one SHA-256 pattern with scaffold's
  `DIGEST_PATTERN`, and replace infer's `SHA256_PATTERN` with it.
- **15.** Item 2's agreement read ran as a Study through `@orkestrel/study` (2026-11-21), keeping a
  hand-built set digest. `@orkestrel/study@0.0.34` (`266c33a`) shipped all prerequisite capabilities on
  `2026-12-03` (`'worker_threads'` admission, optional `@orkestrel/agent` peer with zero runtime imports,
  transitive `node_modules/@orkestrel/*` nested-root resolution, single-writer lock with budgeted pause/resume,
  and Ville `e`-process `advanceStudyWager` + `StudySeries` early stop) while `@orkestrel/infer` still
  declares `^0.0.33`. At the next sealed read in `@orkestrel/infer` (item `21` live Ollama `granitemoe`),
  bump `@orkestrel/study` to `^0.0.34` and take the set's digest from `@orkestrel/study` in place of the
  hand-built digest after a probe proves the two equal on item 2's sealed set.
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
  item 27). Wave 0 (`2026-12-03`) closed Step 8b-1 (`f1393a2..dfb3e0b`, `0.0.4`), `@orkestrel/train` `#13` shipped
  3D MoE adapters (`train@0.0.5` `3d82c12`), and Step 8b-2 landed synthetic `granitemoe` WebGPU forward and
  backward support (`0.0.5` `7c762d8`). Remaining scope is live Ollama `granite3.1-moe:1b-instruct-q4_K_M`
  sealed parity under `tests/services/ollama/` (sequenced ahead of `M4` so `M4` holds a sealed live MoE digest).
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
- **39.** **Step 8c-2: Forward-only WGSL `dot4I8Packed` quantization probe (`(3a)`) and decode
  profile gate** (`PROBE-FIRST`; `strict` `false` only, leaving `0.0.1` and `0.0.5` `strict: true` digests
  bit-identical; standalone read-only probe runs ahead of `M4`, and any passing `src/` promotion runs
  strictly after `M4` closes on `@orkestrel/wgsl`):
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
