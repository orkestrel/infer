Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the definition of a finished `@orkestrel/infer`. It runs
decisions and text generation for the Llama family and for Qwen3.5, from compressed or full-precision
GGUF files, at full strength on a server and in a browser, each on its own and the two together.
`@orkestrel/train`'s `ROADMAP.md` carries the training half. Every item holds `.orkestrel/infer/tenets.md`.

Step 1 (items 4 and 7, `learn-step1-closed`), Step 2 (item 5, `learn-step2-closed`), Step 3 (`f85c7438`, `VERDICT: PASS`), Step 4 (`485abdae`, `VERDICT: PASS`; closing items 6, 9, 11, 20a, 22, and the forward/diagnostic portions of item 23 alongside `@orkestrel/train` items 2, 3, 4, 5, 8, 11a, 12, and 14), and Step 5 (`60bd63db`, `@orkestrel/infer@0.0.1` and `@orkestrel/train@0.0.1` live on npm) are closed. Closed items leave this file without reusing their numbers. Steps **6a–10** cover `0.0.2+`.

- **10.** When a unit shows a kernel needs to write a typed array its caller passed in, put the
  output-parameter exemption to the user. U10 showed one need: widening the base straight into the
  weight memory, worth up to 110 ms per load. Hold the temporary copy until then. Owner: the user.
- **12.** On the user's word, adopt TypeGPU and the `webgpu` package for item 5's kernels in place of
  WGSL written directly. Owner: the user.
- **13.** At the next `@orkestrel/codec` pass, move a byte-join primitive into codec, then replace
  infer's `joinBytes` and `@orkestrel/browser`'s `concatBytes` with it.
- **14.** When a runtime package owns digests, share one SHA-256 pattern with scaffold's
  `DIGEST_PATTERN`, and replace infer's `SHA256_PATTERN` with it.
- **15.** Item 2's agreement read ran as a Study through `@orkestrel/study` (2026-11-21), but kept a
  hand-built set digest. At the next sealed read, take the set's digest from `@orkestrel/study` in
  place of the hand-built one, after a probe proves the two equal on item 2's sealed set. `@orkestrel/study@0.0.33`
  shipped `O(1)` sealed-source replay verification (`3275dd4`) plus single-capture worker opening
  (`f0ad4a6`). Before Step 7b and Step 8 open, fix the four remaining `@orkestrel/study` defects in a
  dedicated pass (`2.0–3.0 h`): its loader refuses `worker_threads`; `@orkestrel/study/server`
  imports `@orkestrel/agent` statically; `ArtifactLoader` requires manual `STUDY_NESTED_ROOTS`
  entries (`tests/setupStudy.ts:1468`) instead of auto-admitting transitive `node_modules/@orkestrel/*`
  inside trusted Study roots; and Study lacks resumable trial groups within a time budget
  (`.orkestrel/debrief.md` D97, D104), alongside optional sequential betting `e`-process early-stop
  hooks (`train` `#20`, Ville `alpha <= 0.05`).
- **17.** Right ahead of `#30` in Step 6a (`1.0 h`), add a host-load reader to `@orkestrel/test/server`
  reading CPU busy share and free memory over a measurement, so every speed reading and `#30`
  release snapshot reads host load from one shared helper (`.claude/rules/quality.md` § Performance).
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
- **21.** After `@orkestrel/infer` and `@orkestrel/train` publish, as the first new model family
  (the user, 2026-11-29: "Agreed, make sure it is part of the plans"), run mixture-of-experts models:
  a router that sends each token to a few expert blocks, top-k selection, shared experts, resident
  `F32` router lookahead (`residual_scale = 0.22` one-layer speculative expert prefetch into staging
  with synchronous exact verification), the expert matrices in the GGUF names llama.cpp reads, and
  kernels on both hosts (`src/core` WASM + Chromium WebGPU). The first file is IBM's
  `granite3.1-moe:1b-instruct-q4_K_M` from Ollama (1.33B weights, 0.43B active, 834 MB, which fits
  resident in memory without paging), read against Ollama on a sealed set
  (`.orkestrel/infer/research/clustering-moe.md`; 6 to 8 h for `infer` + 2 h browser GPU + 3 to 5 h
  `@orkestrel/train` item 13 = 11 to 15 h plus audit; OPFS/SSD cold-expert paging past memory bounds
  is item 27).
- **23.** **WGSL WebGPU vision `Encoder` passes** (remainder of item 23 after `GraphicsForward` and
  `WorkerForward` `ImageEmbedding` `predict`, multi-slot GPU KV/DeltaNet `save`/`load`,
  `prefill`/`verify`, WebGPU MTP `Drafter`, and `chooseDevice` diagnostics shipped in Step 4):
  offloading vision `Encoder` passes from CPU/WASM (`~6.0 s` encode / `~9.3 s` TTFT on `0.8B`) to
  WGSL WebGPU (2 to 3 h plus audit), verified through item `#30`, on the user's word.
- **24.** **Offline-first static PWA and local COOP/COEP launcher** (after step 5 publication; the
  user ruled at Step 6a opening that the offline browser PWA lives in its own dedicated app
  repository, never inside `@orkestrel/train` and never in `tests/`): package the offline browser app as a
  static-served-offline PWA (Service Worker asset caching, `@orkestrel/indexeddb` `CachedSource` for
  base GGUFs, `IndexedDBCheckpointStore` for resumable adapters and checkpoints, OPFS multi-model
  hot-swapping through item 27, plus a 1-command local `http://127.0.0.1` launcher built on
  `@orkestrel/server` with `COOP: same-origin` and `COEP: require-corp` headers) so the app runs
  offline after first load with full WebGPU, 15-worker `SharedArrayBuffer` WASM, and persistent
  IndexedDB. Capitalize on `@orkestrel/worker` — extending it with a `./browser` Service Worker and
  Web Worker surface and `transfer` support first, reusing `createWorker` (`Queue` + `Pool`) for
  background inference, training, and merge jobs — while keeping raw `file://` as an optional
  degraded single-threaded (`SerialExecutor` + `<input type="file">`) fallback only (9 to 12 h across
  `worker/browser` + app).
- **25.** **Post-publish `tev1` and decision-head evaluations** (1.5 to 2.5 h, carried from item 6;
  the user, 2026-11-25 and 2026-11-28): once `@orkestrel/infer` and `@orkestrel/train` publish and
  non-hosted rows exist (`.orkestrel/infer/tenets.md`, "Provenance"), evaluate (a) a Qwen3.5 decision
  head against SmolLM2's on a sealed set, (b) the memory study's formal-record corrections on a fresh
  sealed study-register set against `tev1` (`713e0af`), and (c) an item 6 fine-tuned adapter against
  `tev1`.
- **26.** **Qwen3.5 Hugging Face Safetensors base loader** (2.5 to 3.5 h; the user, 2026-11-25, asking to
  support Hugging Face after publication): extend `importBase` and `importShards` beyond
  Llama checkpoints to import raw Qwen3.5 Safetensors base checkpoints into GGUF, on the user's word
  after `0.0.1` publishes.
- **27.** **SSD/OPFS capacity-multiplier streaming and hot-swap** (`.orkestrel/infer/research/ssd-paging.md`,
  2 to 2.5 h shared pager plus adapter work): build one positioned-slice pager (`ByteSourceInterface` /
  Chromium OPFS `SyncAccessHandle` in Worker + Node `FileSource`) with Hawkes-`GDSF` frequency-cost
  eviction (replacing plain LRU) supporting (a) optional 2-layer ping-pong dense streaming for models
  exceeding `2 GiB` GPU / `4 GiB` WASM32 limits, (b) MoE cold-expert paging alongside LRU/Hawkes
  hot-expert caching under item 21, and (c) multi-model OPFS hot-swapping under item 24; triggered on
  the first oversized file or Step 6/8 integration.
- **28.** **`@orkestrel/template` `Infinity` expression alignment** (triggered on next `@orkestrel/template`
  release past `0.0.20`): re-enable `{{ 1e400 }}` non-finite literal parity in `ChatTemplate` /
  `tests/setup.ts` once `isTemplateExpression` aligns with `decodeTemplateNumber` /
  `renderTemplateNumber`.
- **29.** **"Works well first, limits later" speed-bars and hardening pass** (`.orkestrel/infer/tenets.md`):
  close unbarred speed gaps (`SmolLM2-135M` decode past `3x` Ollama's, `Qwen3.5` vision first-token at
  `4.25x` Ollama's), `4B` graphics/image checks, concurrent `BatchScheduler` `M_knee = 32` prefill
  pacing behind measured inter-token stalls, one `k >= 4` / post-`#32` Varentropy `T = 0` horizon
  re-read (shelved permanently on a second miss), and wider quantization/host coverage read through
  item `#30` after functional milestones ship, on the user's word.
- **30.** **Opt-in zero-overhead boundary telemetry contract and bottleneck ledger** (Step 6a opening,
  `3 to 4 h`, after `#17` and paired with `@orkestrel/train` `#21`; `.orkestrel/infer/research/bottlenecks.md`):
  the user ruled the telemetry name at Step 6a opening: a `metric` event on the existing
  `@orkestrel/emitter` (`BackboneEventMap.metric` and `BatchEventMap.metric`, each
  `readonly metric: readonly [name: InferMetricName, value: number]`), emitted only while
  `emitter.count('metric') > 0` so the off path costs `< 1 ns`, and `trace` stays exclusive to
  causal attribution in `@orkestrel/train` `traceHead` and `traceSections` (`D110`); add the hook
  (`BatchScheduler.stats` reuse, zero kernel loops or extra GPU readbacks, concurrent inter-token
  gap `p50`/`p95`), a
  `@orkestrel/probe` metric completeness receipt alongside 20-round `interleave.js` latency check, and `studies/collectBottlenecks.ts` committing the initial
  `0.0.1` 5-run baseline JSON under `studies/bottlenecks/` before other `src` edits so `bottlenecks.md`
  updates deterministically per release.
- **31.** **Doeblin–Thorisson Maximal Coupling in `Drafter` / `Backbone.#walk` at `T > 0`** (Step 6b,
  `2 to 3 h`, after `#30`; `.orkestrel/infer/research/math-physics-frontiers.md` `P4`): track the
  rehearsal generator in Step 6b opening, keep greedy `T = 0` bit-identical while coupling
  stochastic `T > 0` proposals (`min(1, p/q)` accept, residual drawn from `max(p - q, 0) / D_TV`);
  must hold `TV <= 0.01` over `50k` draws against undrafted runs and beat or match undrafted
  `Qwen3.5-0.8B` `T = 0.8` latency or stay disabled above `T = 0`.
- **32.** **Resting-only `F16` `DeltaState` prefix snapshots** (Step 6b, `1.5 to 2 h`, after `#30`;
  `math-physics-frontiers.md` `P6`): keep live `#deltaPool` strictly `F32` while narrowing cached
  resting prefix snapshots once to binary16 (`19.3 -> 9.65 MiB` per `0.8B` slot, `<= 0.52x` bytes)
  with `F32` fallback on out-of-range values, `100%` sealed token match, and read error `<= 5e-4`.
- **33.** **Counter-seeded unbiased stochastic rounding primitive & opt-in `BF16` LISA overlay compaction**
  (Step 7a opening, `1 to 1.5 h`, paired with `@orkestrel/train` `#18`; `math-physics-frontiers.md` `P3`):
  add stateless `u32` hash dithering `(seed, step, tensor, index)` to `encodeCompactTensor` (`BF16`
  overlays, zero extra bytes, exact zero-delta preservation, bit-exact `5 + 5` checkpoint resume).
- **34.** **Difference-form Compact `WY` (`C = 64`) Chunkwise Gated DeltaNet backward & prefill** (Step 6a
  `0.5 h` CPU+WebGPU rehearsal, then Step 8 `3 to 4 h` if rehearsal shows `>= 15%` step-time
  or `>= 10%` peak-memory gain on the whole-step denominator; `math-physics-frontiers.md` `P6`): replace
  64 sequential rank-1 steps with `(I + L) T = I` triangular solves and chunk `GEMM`s (`2.75 MiB`
  WebGPU buffer scratch vs `65.50 MiB`; `3.27 MiB` vs `65.56 MiB` CPU+host arrays), using pairwise
  difference decays `exp(Lambda_t - Lambda_s)` exclusively.
  **Step 6a whole-step rehearsal ruled `GO` (`studies/generators/rehearseWY.ts`, `tmp/units/u4-wy-rehearsal.json`, 2026-12-02):**
  Hardware `'timestamp-query'` profiling of real `GraphicsBackward` on `Qwen3.5-0.8B` (`L = 256`, `K = 64`,
  `r = 8`, 3 timed steps, `17,139` compute passes per step, `0` invalid passes) measured `9,436.0 ms` full
  wall step (`9,018.4 ms` total GPU compute passes), with `deltaRecurBwd` consuming `2,252.3 ms` (`23.87%`
  of wall step / `24.97%` of GPU passes: `fwdTraj` `1,098.2 ms`, `bwdHead` `1,153.4 ms`, `reduceGrouped`
  `0.78 ms`). In 15 standalone 1-block (`H = 16`, `D = 128`, `C = 64`) forward + backward runs, WebGPU
  dropped `14.8 ms -> 3.0 ms` median (`79.7%` kernel speedup) and CPU dropped `392.81 ms -> 120.48 ms`
  (`69.3%`), yielding **`19.03%` projected whole-step wall gain (`19.91%` GPU compute pass gain)**,
  clearing the `>= 15%` step-time gate on the whole-step denominator. That projection assumes the
  standalone `0.2027x` (`3.0 / 14.8 ms`, `1:1` forward:backward) kernel ratio carries over to
  `GraphicsBackward`'s `2:1` `fwdTraj`/`bwdHead` mix (the `>= 15%` gate holds while real Compact
  `WY <= 0.372x` real sequential recurrence, to be re-measured on the Step 8 port). Scratch savings of `62.75 MiB`
  WebGPU (`65.50 MiB -> 2.75 MiB`, `5.97%` of the `1,051.8 MiB` step peak) and `62.30 MiB` CPU
  (`65.56 MiB -> 3.27 MiB`, `5.92%`) miss the `>= 10%` memory gate alone, so `GO` rests on whole-step
  time. Parity max scaled error `1.5e-7` normal and `1.0e-7` stiff on CPU, `9.8e-7` and `4.9e-7` on
  WebGPU; the naive `exp(Lambda_t) / exp(Lambda_s)` quotient returns `79,872` non-finite outputs at
  `Lambda = -256`. Step 8 keeps this item.
- **35.** **Per-block `U_32` Rademacher–Walsh–Hadamard `'Q4_0'` paged KV cache** (Track B, triggered
  only when a long-context workload exceeds the `Q8_0` KV arena budget and real-model RoPE keys clear
  `cos >= 0.995` over unrotated `'Q4_0'`, `3 to 4 h`; `math-physics-frontiers.md` `P1b`): head-wide
  `U_256` rotation is permanently closed by `P1` isotropic crest inflation.
