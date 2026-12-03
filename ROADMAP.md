Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the definition of a finished `@orkestrel/infer`. It runs
decisions and text generation for the Llama family and for Qwen3.5, from compressed or full-precision
GGUF files, at full strength on a server and in a browser, each on its own and the two together.
`@orkestrel/train`'s `ROADMAP.md` carries the training half. Every item holds `.orkestrel/infer/tenets.md`.

Step 1 (items 4 and 7, `learn-step1-closed`), Step 2 (item 5, `learn-step2-closed`), Step 3 (`f85c7438`, `VERDICT: PASS`), Step 4 (`485abdae`, `VERDICT: PASS`; closing items 6, 9, 11, 20a, 22, and the forward/diagnostic portions of item 23 alongside `@orkestrel/train` items 2, 3, 4, 5, 8, 11a, 12, and 14), Step 5 (`60bd63db`, `@orkestrel/infer@0.0.1` and `@orkestrel/train@0.0.1` live on npm), Step 6a (`b66c262`, tag `v0.0.2`, `VERDICT: PASS WITH NOTES`; closing items 17 and 30 alongside `@orkestrel/train` item 21 part 1 and `@orkestrel/test@0.0.53` `b575a36`), Step 6b Phase 1 (`c2e77cc`, tag `v0.0.3`, `VERDICT: PASS`; closing items 23, 31, and 32 alongside `@orkestrel/train@0.0.3` `7ff4db7` and `@orkestrel/test@0.0.54`), and Step 6b Phase 2 (`../worker` `v0.0.29` `6cddd8a` live on npm + `../infer-pwa` `a87e173` refactored onto `@orkestrel/middleware@^0.0.39` and `@orkestrel/worker@^0.0.29`; closing item 24) are closed. Closed items leave this file without reusing their numbers. Steps **6c–10** cover `0.0.4+`.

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
- **27.** **SSD/OPFS capacity-multiplier streaming** (`.orkestrel/infer/research/ssd-paging.md`,
  2 to 2.5 h shared pager plus adapter work; Track B, deferred while `granitemoe` fits resident at
  834 MB): build one positioned-slice pager (`ByteSourceInterface` / Chromium OPFS `SyncAccessHandle` in
  Worker + Node `FileSource`) with Hawkes-`GDSF` frequency-cost eviction (replacing plain LRU)
  supporting (a) optional 2-layer ping-pong dense streaming for models exceeding `2 GiB` GPU /
  `4 GiB` WASM32 limits and (b) MoE cold-expert paging alongside LRU/Hawkes hot-expert caching under
  item 21 (`infer-pwa` OPFS hot-swap closed under item 24 without requiring this pager).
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
- **33.** **Counter-seeded unbiased stochastic rounding primitive & opt-in `BF16` LISA overlay compaction**
  (Step 7a opening, `1 to 1.5 h`, paired with `@orkestrel/train` `#18`; `math-physics-frontiers.md` `P3`):
  add stateless `u32` hash dithering `(seed, step, tensor, index)` to `encodeCompactTensor` (`BF16`
  overlays, zero extra bytes, exact zero-delta preservation, bit-exact `5 + 5` checkpoint resume).
- **34.** **Difference-form Compact `WY` (`C = 64`) Chunkwise Gated DeltaNet backward & prefill** (Step
  **8a**, `3 to 4 h`, promoted runnable beside Step 7a; `math-physics-frontiers.md` `P6`): replace 64
  sequential rank-1 steps with `(I + L) T = I` triangular solves and chunk `GEMM`s (`2.75 MiB` WebGPU /
  `3.27 MiB` CPU scratch vs `~65.5 MiB`), using pairwise difference decays `exp(Lambda_t - Lambda_s)`
  exclusively. Step 6a whole-step hardware rehearsal (`rehearseWY.ts`, `u4-wy-rehearsal.json`) ruled
  **`GO`** on `19.03%` projected whole-step wall gain (`19.91%` GPU compute gain from `23.87%` real
  `deltaRecurBwd` share); Step 8a port keeps the gate `Compact WY <= 0.372x` sequential recurrence.
  **Completed (Step 8a, 2026-12-03):** landed CPU (`forwardDeltaWY` / `backwardDeltaWY` /
  `backwardDeltaLogDecay` in `helpers.ts`, `DeltaMixer`, `KernelBackward`, eliminating `65 MiB` `trajS`)
  and 15-entrypoint WebGPU `C = 64` Compact `WY` (`GraphicsBackward`, saving `57.99 MiB` VRAM in
  `allocs[43]`: `7.01 MiB` vs `65.0 MiB`). Solo RTX 2060 Turing whole-step benchmark
  (`studies/generators/benchmarkWY.ts`, `qwen35/model.gguf`, `L = 256, K = 64, r = 8`, `timed = 3`,
  `tmp/units/s8a-wy-benchmark.json`): `wyTotalMedianMs = 357.7716 ms` vs `2252.3272 ms` sequential
  `deltaRecurBwd` (**`0.1588x` <= `0.372x`**, `6.30x` speedup), `fullStepMedianMs = 8073.9 ms` vs
  `9436 ms` (`14.44%` wall gain), `gpuTotalPassMs = 7158.3118 ms` vs `9018.3668 ms` (`20.63%` GPU pass
  gain), `deviceErrors: []`, `invalidPasses: [0, 0, 0]`, and loss parity (`maxLossDiff = 1.27e-6`,
  `[11.501817, 11.134951, 10.853218]`).
- **35.** **Per-block `U_32` Rademacher–Walsh–Hadamard `'Q4_0'` paged KV cache** (Track B, triggered
  only when a long-context workload exceeds the `Q8_0` KV arena budget and real-model RoPE keys clear
  `cos >= 0.995` over unrotated `'Q4_0'`, `3 to 4 h`; `math-physics-frontiers.md` `P1b`): head-wide
  `U_256` rotation is permanently closed by `P1` isotropic crest inflation.
- **36.** **First-class PDF support (`@orkestrel/pdf` + `@orkestrel/infer` `encodePDFPages` / `renderPDFImages`)**
  (Step 6c; M1 + M2 + R1–R4 landed locally in `../pdf` @ `96720f6`; remaining `8.5 to 13.0 h` +
  audit across M3a text/profile -> M4 `infer` dogfooding -> `pdf@0.0.1` + `infer@0.0.4` + `train`
  publish wave -> M3b `./browser` + `./server` workers `@orkestrel/pdf@0.0.2`):
  - **User rulings (2026-12-02):** (1) build a standalone environment-agnostic pure-TS (plus runtime
    WASM/WebGPU only where measured worthwhile) `@orkestrel/pdf` package, using PDFium WASM
    (`@hyzyla/pdfium`, Apache-2.0) strictly as an external dev/test comparison oracle (like Ollama /
    `llama.cpp`) — never as a runtime dependency or pluggable backend seam; (2) defer
    `@orkestrel/image` extraction until `@orkestrel/pdf` proves itself and duplication is concrete
    (recorded in `#37`); (3) support `Uint8Array | PDFSourceInterface` (`PDFMemorySource`,
    `PDFHTTPSource`, `PDFFileSource`, `PDFBlobSource`) and strip-streaming rasterization for large PDFs
    and large pages from day 1; (4) ship zero-copy `encodePDFPages` + `renderPDFImages` in
    `@orkestrel/infer` first (`swap.js --pin` dogfooding before `pdf@0.0.1` publish), deferring
    `Message.images` overloading until coordinated with `@orkestrel/agent`. M3b adding
    `@orkestrel/worker` as a runtime dependency of `pdf` (`./browser` & `./server` only; core free of
    it) awaits explicit confirmation alongside Step 6c release.
  - **Measured progress (`M1`–`M2` + `R1`–`R4`, `../pdf` @ `96720f6`):** `177` src tests, `88` guide
    tests (`0` drift), `0/87` scaffold drift, `0` surface collisions; external PDFium WASM oracle
    `invoice.pdf` MAE `1.7987` (`18x` strip RAM), `twocolumn.pdf` MAE `1.7262` (`18x`), `scanned.pdf`
    `0.0842`/`0`/`0`/`0`, `large.pdf` p50 `0.031` (`2.45%` selective reads, `40x` strip RAM `368,640 B`).
    M4 closes the open live `6/6` `Qwen3.5-0.8B` parity check on pure-TS antialiased renders.
  - **Measured viability (`P1`–`P5`):**
    - `P1` (codec & hygiene): pure-TS bounded inflate matched `DecompressionStream` (`59.2 ms` vs
      `56.72 ms` on `16 MiB`, `bitEqual: true`) and aborted `bomb-flate.pdf` (`LIMIT`); `896x1152` RGB
      PNG encode ran `11.78 ms` (`15,417 B`, `roundTripEqual: true`); uncomposited RGBA darkened
      transparent pages to `meanLuminance 0` vs `189.26` white-composited.
    - `P2` (oracle & grid): PDFium WASM initialized in `24.76 ms`, rendered `2.39–14.88 ms/page`,
      and matched exact `32`-aligned `computeImageGrid` dimensions (`zeroResampleExactMatch: true`)
      across `t130`/`t300`/`t500`/`t1008` (`negativeControlInvertedMae: 245.84`).
    - `P3` (random access, fast-path, text, safety): `large.pdf` (`13,513,777 B`, 50 pages, `p50`
      `2400x3200 pt`) read `770,596 B` (`5.7%`, `60` reads) for 2 pages; scanned fast-path gave
      JPEG passthrough (`5,770 B`, `MAE 0.07`) and Flate+Rotate90/CropBox/PNG-Sub/SMask (`MAE 0.00`);
      `/Type0` CMap extraction matched `6/6` invoice and `5/5` twocolumn fragments (`unmapped: 0`,
      identifying geometric XY-cut column clustering for interleaved 2-column rows); all 6 adversarial
      PDFs failed/succeeded safely (`LIMIT`/`CYCLE`/`ENCRYPTED`/`FORMAT`/`PARSED_INERT`).
    - `P4` (live `Qwen3.5-0.8B` vision budget vs text): `invoice.pdf` scored `0/6` at `t130`, `5/6` at
      `t300` (`4.46 s`), `6/6` at `t500` (`9.03 s`), `6/6` at `t1008` (`27.39 s`), `6/6` text;
      `twocolumn.pdf` scored `2/4` (`t130`/`t300`), `3/4` (`t500` `9.44 s` / `t1008` `27.90 s` /
      interleaved text) -> balanced default `t512` (`640x800` tier, `~3x` faster than `t1008`);
      `InferProvider` end-to-end passed (`#ORK-2026-9184`, `1,044` prompt tokens).
    - `P5` (pure-TS 64-row strip rasterizer + `/FontFile2` TrueType): `invoice.pdf` (`896x1152`)
      rendered in `52.17 ms` (`172,032 B` peak strip RAM vs `3,096,576 B`, `18x` reduction; `110`
      paths + `548` glyphs; `MAE 2.64` vs PDFium) and `large.pdf` p50 (`1920x2560`) in `58.43 ms`
      (`368,640 B`, `40x` reduction); 1-sample binary scanlines scored `5/6` on `Qwen3.5-0.8B`
      (misread `438.86` as `$438.88`), establishing 4×4/analytic antialiasing (`MAE < 2.0`, `6/6` VLM
      parity) as a Milestone M2 acceptance bar.
- **37.** **Shared image, codec, and byte-source extraction evaluation (decided at Step 6c close):**
  concrete duplication between `@orkestrel/infer` and `@orkestrel/pdf` is now established (two JPEG
  decoders, two bounded inflaters, identical `PDFSourceInterface` / `ByteSourceInterface` contracts).
  After Step 6c ships cleanly, evaluate centralizing shared image/byte-source/codec primitives into
  `@orkestrel/codec` and `@orkestrel/image`.
