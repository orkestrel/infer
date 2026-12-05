Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the definition of a finished `@orkestrel/infer`. It runs
decisions and text generation for the Llama family and for Qwen3.5, from compressed or full-precision
GGUF files, at full strength on a server and in a browser, each on its own and the two together.
`@orkestrel/train`'s `ROADMAP.md` carries the training half. Every item holds `.orkestrel/infer/tenets.md`.

Step 1 (items 4 and 7, `learn-step1-closed`), Step 2 (item 5, `learn-step2-closed`), Step 3 (`f85c7438`, `VERDICT: PASS`), Step 4 (`485abdae`, `VERDICT: PASS`; closing items 6, 9, 11, 20a, 22, and the forward/diagnostic portions of item 23 alongside `@orkestrel/train` items 2, 3, 4, 5, 8, 11a, 12, and 14), Step 5 (`60bd63db`, `@orkestrel/infer@0.0.1` and `@orkestrel/train@0.0.1`), Step 6a (`b66c262`, tag `v0.0.2`, closing items 17 and 30 alongside `@orkestrel/train` item 21 part 1 and `@orkestrel/test@0.0.53` `b575a36`), Step 6b Phase 1 (`c2e77cc`, tag `v0.0.3`, closing items 23, 31, and 32 alongside `@orkestrel/train@0.0.3` `7ff4db7` and `@orkestrel/test@0.0.54`), Step 6b Phase 2 (`@orkestrel/worker@0.0.29` `6cddd8a` and `infer-pwa` `a87e173..e351902`, closing item 24), Step 6c (`0f04d62..094c045`, `@orkestrel/pdf@0.0.1` `9f47385`, closing item 36), Step 7a (`a5bbe2f..3dc50bf`, closing item 33), Step 8a (`3742264..ebca486`, closing item 34), Step 8b-1 (`f1393a2..dfb3e0b`), Release R1 (`bfca0db`: `@orkestrel/infer@0.0.4`, `@orkestrel/study@0.0.34` `266c33a`, `@orkestrel/interpret@0.0.31` `0ef7a09`, `@orkestrel/train@0.0.4` `12597d1`), Step 8c-1 (`edb6c49..730fa5a`, closing item 38), Step 8b-2 synthetic WebGPU (`7c762d8`), `@orkestrel/wgsl@0.0.1` `M3` (`5c6a0bc`, `GraphicsEncoder`, shipped in `@orkestrel/infer@0.0.5` `70d57b7` beside `@orkestrel/train@0.0.5` `bac857b` and `@orkestrel/wgsl@0.0.1` `3200702`), and Phase `0b` (`M4` migrating `GraphicsForward` and `GraphicsBackward` onto `@orkestrel/wgsl@0.0.4` `b886c46`, retiring `PassBindCache`, `BackwardPassBatch`, and legacy shader/uniform/bind-cache helpers and closing item 12; live Ollama `granite3.1-moe:1b-instruct-q4_K_M` `10/10` parity closing item 21; `@orkestrel/scaffold@^0.0.156` + `SchemaMask.clear()`; `@orkestrel/study@^0.0.35` `hashStudyBytes` adoption under item 15) are closed. Closed items leave this file without reusing their numbers. Remaining Track A work spans item `15` final `STUDY_*_SEALS.files` `computeStudySetDigest` retirement, `Wave 2A` (`#25`), Perf Wave 1 (`@orkestrel/wgsl@0.0.5` + `infer` Part A + `#41`), Perf Wave 2 (`#42`: GPU `GraphicsDrafter`, GPU `BatchScheduler`, greedy K-unroll), `Wave 3A`/`3B`, and Track B `#29 (3d)`.

- **10.** When a unit shows a kernel needs to write a typed array its caller passed in, put the
  output-parameter exemption to the user. U10 showed one need: widening the base straight into the
  weight memory, worth up to 110 ms per load. Hold the temporary copy until then. Owner: the user.
- **13.** At the next `@orkestrel/codec` pass, move a byte-join primitive into codec, then replace
  infer's `joinBytes` and `@orkestrel/browser`'s `concatBytes` with it.
- **14.** When a runtime package owns digests, share one SHA-256 pattern with scaffold's
  `DIGEST_PATTERN`, and replace infer's `SHA256_PATTERN` with it.
- **15.** Item 2's agreement read ran as a Study through `@orkestrel/study` (2026-11-21), keeping a
  hand-built set digest. Phase `0b` adopted `@orkestrel/study@^0.0.35` and replaced single-input
  `createHash('sha256')` byte digests across `tests/setupStudy.ts` and `tests/services/ollama/*` with
  `hashStudyBytes`. `@orkestrel/study/server` exports `hashStudyBytes` and
  `computeStudyFixtureDigest`, not a generic multi-file `path\nsha256\n` set-file helper, so
  `computeStudySetDigest` remains for `STUDY_*_SEALS.files` (`STUDY_AGREEMENT_SEALS`,
  `STUDY_SEALED_SEALS`, `STUDY_QWEN_SEALS`, `STUDY_QWEN4B_SEALS`, and `STUDY_QWEN35_SEALS`) until a
  generic set-file helper ships or those set fixtures migrate to `computeStudyFixtureDigest`.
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
- **40.** **Track B architecture and GPU hardware deferrals and permanent `KILL` entries (`2026-12-03`
  deep-round rulings, `0 h` committed):**
  - _Physical-vs-logical block schedule (`blocks`, `schedule`,
    and `step` on `Architecture`, `AdapterPair`, and `SectionEntry`):_ deferred until a `100M–1.5B` layer-shared base enters an active consumer or Step 9 opens with a tied design;
  - _Dense-to-MoE (`Sparse Upcycling`) and Dense-to-Looped (`Relaxed Recursive`) conversion:_ deferred
    to `studies/` and `@orkestrel/train` until backward throughput reaches `5,000` tokens/s on the
    reference host or a consumer triggers a sealed `studies/` probe beating dense LoRA and a
    uniform-router null control;
  - _`Ouro`, `Zamba2`, and `Huginn` model families:_ deferred until upstream `llama.cpp` ships a
    reference architecture inside the `100M–1.5B` envelope and the user gives the word;
  - _`(3g)` `chromium-experimental-subgroup-matrix`:_ deferred with zero guard code until W3C WebGPU
    ships unflagged on Windows Dawn D3D12 and macOS Metal and post-`8c` GEMM share exceeds `45%`;
  - _Permanent `KILL` entries (do not reopen):_ `#39` synthetic `5e-3` single-layer `dot4I8Packed`
    bar (`step8c2-probe` hit `maxLogitDiff = 0.006476` on `Q4_K`, superseded on `fast` accuracy gates
    by `#41`), dynamic per-token `Ouro` early-exit in `Backbone`, `(3e)` phantom-typed WGSL/WASM
    AST/DSL shader builder, backward `DP4A` (`dot4I8Packed` on gradients), elementwise backward
    fusion (`1.58%` GPU share), padding-free sequence packing, redundant tiled cross-entropy
    reimplementation (already shipped at `VOCABULARY_STRIP = 16_384`), and the `2026-12-02`
    `math-physics-frontiers.md` cuts (head-wide `U_256` Hadamard KV, Riemannian `ScaledGD` LoRA,
    Kahan 2-`BF16`, and `Muon` on `<10M` micro-models).
- **41.** **Forward-only `dot4I8Packed` + coalesced `fast`-only WebGPU kernels (`strict: false`):**
  redefined `fast` (`strict: false`) contract approved on `2026-12-04`: `fast` agrees with Ollama on
  sealed sets with zero `tev1:0.8b` accuracy drop (no third mode added; `strict: true` remains
  `0`-ULP bit-identical). Following `@orkestrel/wgsl@0.0.5` (`WGSLBatch` parallel `mapAsync` /
  overlap and `Dispatch.subgroup_size`) and `strict`-compatible block-hoisted quantized GEMV +
  direct `subgroupAdd` (`A1`), promote forward-only `dot4I8Packed` (`ShaderFeatures.packed`,
  `packed_4x8_integer_dot_product`) + coalesced `fast`-only kernels (`A2`) gated on `>= 99.5%`
  decisive Ollama agreement across sealed sets, `0` `tev1:0.8b` accuracy drop, and `>= 1.5x`
  whole-token GPU speedup over the block-hoisted kernels (`Q8_0` and `Q4_K` / `granitemoe`),
  alongside operator fusion (`A3`), `BatchScheduler` WebGPU persistence (`3b`), greedy `K`-unroll
  (`3a`), and Perf Wave 2 (`#42`).
- **42.** **Perf Wave 2 (greedy `K`-unroll, GPU `BatchScheduler`, and VRAM `GraphicsDrafter`):**
  - _Greedy `K`-unroll (`3a`):_ run `K` (`4`) greedy tokens in one `@orkestrel/wgsl` batch before a
    single readback;
  - _Persistent GPU `BatchScheduler` (`3b`):_ fix GPU continuous batching over one persistent
    `GraphicsForward` session without re-recording host state across steps;
  - _VRAM `#verify()` and `GraphicsDrafter` (`3c`):_ speculative target verification and drafting
    inside device VRAM (`#restore()` without host round-trips, distinct from closed `#31`
    Doeblin–Thorisson coupling).
