Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the definition of a finished `@orkestrel/infer`. It runs
decisions and text generation for the Llama family and for Qwen3.5, from compressed or full-precision
GGUF files, at full strength on a server and in a browser, each on its own and the two together.
`@orkestrel/train`'s `ROADMAP.md` carries the training half. Every item holds `.orkestrel/infer/tenets.md`.

Step 1 (items 4 and 7, `learn-step1-closed`), Step 2 (item 5, `learn-step2-closed`), Step 3 (`f85c7438`, `VERDICT: PASS`), Step 4 (`485abdae`, `VERDICT: PASS`; closing items 6, 9, 11, 20a, 22, and the forward/diagnostic portions of item 23 alongside `@orkestrel/train` items 2, 3, 4, 5, 8, 11a, 12, and 14), Step 5 (`60bd63db`, `@orkestrel/infer@0.0.1` and `@orkestrel/train@0.0.1`), Step 6a (`b66c262`, tag `v0.0.2`, closing items 17 and 30 alongside `@orkestrel/train` item 21 part 1 and `@orkestrel/test@0.0.53` `b575a36`), Step 6b Phase 1 (`c2e77cc`, tag `v0.0.3`, closing items 23, 31, and 32 alongside `@orkestrel/train@0.0.3` `7ff4db7` and `@orkestrel/test@0.0.54`), Step 6b Phase 2 (`@orkestrel/worker@0.0.29` `6cddd8a` and `infer-pwa` `a87e173..e351902`, closing item 24), Step 6c (`0f04d62..094c045`, `@orkestrel/pdf@0.0.1` `9f47385`, closing item 36), Step 7a (`a5bbe2f..3dc50bf`, closing item 33), Step 8a (`3742264..ebca486`, closing item 34), Step 8b-1 (`f1393a2..dfb3e0b`), Release R1 (`bfca0db`: `@orkestrel/infer@0.0.4`, `@orkestrel/study@0.0.34` `266c33a`, `@orkestrel/interpret@0.0.31` `0ef7a09`, `@orkestrel/train@0.0.4` `12597d1`), Step 8c-1 (`edb6c49..730fa5a`, closing item 38), Step 8b-2 synthetic WebGPU (`7c762d8`), `@orkestrel/wgsl@0.0.1` `M3` (`5c6a0bc`, `GraphicsEncoder`, shipped in `@orkestrel/infer@0.0.5` `70d57b7` beside `@orkestrel/train@0.0.5` `bac857b` and `@orkestrel/wgsl@0.0.1` `3200702`), Phase `0b` (`M4` migrating `GraphicsForward` and `GraphicsBackward` onto `@orkestrel/wgsl@0.0.4` `b886c46`, retiring `PassBindCache`, `BackwardPassBatch`, and legacy shader/uniform/bind-cache helpers and closing item 12; live Ollama `granite3.1-moe:1b-instruct-q4_K_M` `10/10` parity closing item 21; `@orkestrel/scaffold@^0.0.156` + `SchemaMask.clear()`; `@orkestrel/study@^0.0.35` `hashStudyBytes` adoption under item 15), Perf Wave 1 (`@orkestrel/wgsl@0.0.5` `58bfd6d` + `infer` Phase `1c` closing item 41: coalesced block-hoisted GEMV/MoE + direct `subgroupAdd`, `addNorm`/`ropeCache`/`deltaPrep`/`deltaGateNorm`/`routeFused`/`expertGate` fusion, single-pass decode + overlapped `mapAsync`, GPU-resident `.slot` batching, and coalesced `fast`-only kernels; `dot4I8Packed` stopped under its `< 1.5x` whole-token GPU speedup stop rule while `#39` stays permanently `KILL`), Perf Wave 2 (item 42: `ADVANCE_COUNT = 4` greedy `advance` unroll, GPU `select` inside `BatchScheduler` and `verify`, and VRAM `verify`/`restore` + GPU `GraphicsDrafter`), `#29 (3d)` (CPU WASM bounded `THREAD_SPIN_MS = 0.25` ms busy-spin in `KERNEL_PROGRAM` and `ThreadExecutor` + `DeltaMixer` shared-worker prefill), Wave 2A (item 25: sealed `(a)` Qwen3.5 vs SmolLM2 head, `(b)` formal-record correction heads/LoRA vs `tev1:0.8b`, and `(c)` FinQA clean LoRA vs `tev1:0.8b`, alongside `@orkestrel/train` items 6 and 16), `@orkestrel/wgsl@0.0.7` adoption (`189e07f`: `width: 64` `sortRouterPairs`, collectives, variants, batch read/write), Speed Wave 3 (`3a`–`3c` `e2a0456`: `ThreadExecutor` tail-share + `EXPONENTIAL_FAST` `f32x4` + hoisted `$gemv*` + WebGPU `.slots`/`vec4` `q80BatchTile`/`schedJsMs`), Tri-Environment Waves `A`–`E2` (`217216d`: unified core `PortForward`/`ForwardWorker`/`GraphicsEncoder` retiring 22 duplicated wrappers, `Peer`/`Speculator` coordination + binary wire codecs, `expertBucket` MoE `tile32`, opt-in `'Q8_0'` `DeltaSnapshot`), Wave `G` (`G1` CPU command ring + `copy`, `G2` `Encoder` CPU WASM SIMD `4,578 -> 2,307.94 ms`, `G3` `GraphicsBackward` skinny-`F32` LoRA GEMM `2,099.4 -> 1,737.37 ms`; released as `@orkestrel/infer@0.0.6` `ca170e0`), Phase 6 (`060563e`: finite non-zero signed `TokenSpan.scale` seam beside `@orkestrel/train` `Wave 3A`/`3B` / item 7 `2bd9395`, published live as **`@orkestrel/infer@0.0.7`** `793f0f6` tag `v0.0.7` and **`@orkestrel/train@0.0.7`** `1805776` tag `v0.0.7` on `@orkestrel/scaffold@^0.0.158` and `@orkestrel/contract@^0.0.29`), Track B Wave `B3` (item 26, released in `@orkestrel/infer@0.0.8` `5fa7b53`/`e3b8e3d`: Hugging Face Llama and Qwen3.5 Safetensors base import into GGUF, bounded-memory `streamBase`, and separate `Q8_0`/`Q4_K_M` quantization), Track B Wave `B4` (item 19, released in `@orkestrel/infer@0.0.9` `a30ee7d`/`37b12b6`: Latent Diffusion image generation through `Diffuser` on CPU and `GraphicsDiffuser` on WebGPU over Diffusers, single-file `.safetensors`, and `stable-diffusion.cpp` GGUF checkpoints, `CLIPTokenizer`, and a pure-TypeScript `deflate` and `encodePNG` encoder on both hosts), and item `10` (`TB-01` caller output-parameter exemption, declined by the user `2026-12-07`) are closed. Closed items leave this file without reusing their numbers. Track A (`0.0.1`–`0.0.7`) and Track B Waves `B0`–`B4` (`@orkestrel/infer@0.0.8`–`0.0.9`, `@orkestrel/train@0.0.8`, `infer-pwa` `08fe2ee`) are closed and published; only the listed trigger-gated deferrals and item 15's remaining `STUDY_*_SEALS.files` `computeStudySetDigest` retirement remain open.

- **13.** At the next `@orkestrel/codec` pass, move a byte-join primitive into codec, then replace
  infer's `joinBytes` and `@orkestrel/browser`'s `concatBytes` with it.
- **14.** When a runtime package owns digests, share one SHA-256 pattern with scaffold's
  `DIGEST_PATTERN`, and replace infer's `SHA256_PATTERN` with it.
- **15.** Item 2's agreement read ran as a Study through `@orkestrel/study` (2026-11-21), keeping a
  hand-built set digest. Phase `0b` adopted `@orkestrel/study@^0.0.35` and replaced single-input
  `createHash('sha256')` byte digests across `tests/setupStudy.ts` and `tests/services/ollama/*` with
  `hashStudyBytes`. `@orkestrel/study@0.0.36` exports `hashStudyBytes` and
  `computeStudyFixtureDigest` from `@orkestrel/study/server`, still lacking a generic multi-file
  `path\nsha256\n` set-file helper, so `computeStudySetDigest` remains for `STUDY_*_SEALS.files` (`STUDY_AGREEMENT_SEALS`,
  `STUDY_SEALED_SEALS`, `STUDY_QWEN_SEALS`, `STUDY_QWEN4B_SEALS`, and `STUDY_QWEN35_SEALS`) until a
  generic set-file helper ships or those set fixtures migrate to `computeStudyFixtureDigest`.
- **18.** When a second package streams text from token bytes, or draws from logits, move infer's
  text assembly (`buildCompletion`, `computeStopHoldback`, and `isStop`) or its sampler out of infer,
  after `@orkestrel/codec`. A separate package for them is the user's call.
- **20.** **Layer/head zeroed-copy ablation and causal activation patching**
  (`.orkestrel/infer/research/editing.md`, `.orkestrel/infer/research/retraining.md`; item `20a`
  `traceSections` shipped in Step 4 `s4-train-harness`): run upgraded Empirical-Fisher `traceSections`
  (`@orkestrel/train` `#19`) first so opposite-polarity defects are not cancelled out; open zeroed-copy
  layer and head ablation (1 to 2 h) followed by full `O(layers * tokens)` causal activation patching
  (3 to 4.5 h total with audit) when a sealed read isolates an error class that an adapter fit leaves
  unresolved (Step 4 recorded a `SmolLM2-135M` numerical-inequality floor at `0.50` that LoRA and
  LISA `section` fits left open).
- **27.** **SSD/OPFS capacity-multiplier streaming** (`.orkestrel/infer/research/ssd-paging.md`,
  2 to 2.5 h shared pager plus adapter work; Track B, deferred while `granitemoe` fits resident at
  834 MB): build one positioned-slice pager (`ByteSourceInterface` / Chromium OPFS `SyncAccessHandle` in
  Worker + Node `FileSource`) with Hawkes-`GDSF` frequency-cost eviction (replacing plain LRU)
  supporting (a) optional 2-layer ping-pong dense streaming for models exceeding `2 GiB` GPU /
  `4 GiB` WASM32 limits and (b) MoE cold-expert paging alongside LRU/Hawkes hot-expert caching under
  item 21 (`infer-pwa` OPFS hot-swap closed under item 24 without requiring this pager).
- **28.** **`@orkestrel/template` `Infinity` expression alignment** (triggered on a `@orkestrel/template`
  release past `0.0.22`; `@orkestrel/template@0.0.22` still calls `isFiniteNumber` inside
  `isTemplateExpression`): re-enable `{{ 1e400 }}` non-finite literal parity in `ChatTemplate` /
  `tests/setup.ts` after `isTemplateExpression` aligns with `decodeTemplateNumber` /
  `renderTemplateNumber`.
- **29.** **"Works well first, limits later" speed-bars and hardening pass** (`.orkestrel/infer/tenets.md`,
  Track B): the `SmolLM2-135M` decode gap (`123.59 tok/s` `M=1`, `287.38 tok/s` `B=8`) and the
  `Qwen3.5` CPU vision encoding gap (`4,578 -> 2,307.94 ms`, matching Ollama CPU `2,264 ms`) closed
  across Speed Waves `3a`–`3c` and Waves `A`–`G` (`(3d)` CPU bounded busy-spin shipped on
  `2026-12-05`). Wave `B1` (`21b647e`) closed the WebGPU `B = 4` `PASS_GEMM_MIN` cliff (`TB-11a`),
  linear `computeStopHoldback`/`buildCompletion` (`TB-11e.1`), `MaskState`/`MaskInterface` (`Gap G1`),
  and Varentropy `T = 0` (`TB-11d`, closed without re-read). Open: `4B` graphics/image checks,
  concurrent `BatchScheduler` `M_knee = 32` prefill pacing behind measured inter-token stalls, ARM NEON
  `Q6_K`/`Q8_0` repacking parity against Ollama, and wider quantization/host coverage read through item
  `#30`.
- **35.** **Per-block `U_32` Rademacher–Walsh–Hadamard `'Q4_0'` paged KV cache** (Track B, triggered
  only when a long-context workload exceeds the `Q8_0` KV arena budget and real-model RoPE keys clear
  `cos >= 0.995` over unrotated `'Q4_0'`, `3 to 4 h`; `math-physics-frontiers.md` `P1b`): head-wide
  `U_256` rotation is permanently closed by `P1` isotropic crest inflation.
- **37.** **Shared image, codec, and byte-source extraction evaluation (open after Step 6c):**
  duplication between `@orkestrel/infer` and `@orkestrel/pdf@0.0.3` is established as of `2026-12-03`
  (two JPEG decoders, two bounded inflaters, identical `PDFSourceInterface` / `ByteSourceInterface`
  contracts); Wave `B4` shipped synchronous pure-TypeScript `deflate` and `encodePNG` reusing
  `@orkestrel/pdf`'s CRC-32 and chunk builders while JPEG, inflate, and `ByteSourceInterface`
  evaluation remains open. Evaluate centralizing shared image, byte-source, and codec primitives
  into `@orkestrel/codec` and `@orkestrel/image`.
- **40.** **Track B architecture and GPU hardware deferrals and permanent `KILL` entries (`2026-12-03`
  deep-round rulings, `0 h` committed):**
  - _Physical-vs-logical block schedule (`blocks`, `schedule`,
    and `step` on `Architecture`, `AdapterPair`, and `SectionEntry`):_ deferred until a `100M–1.5B` layer-shared base enters an active consumer or Step 9 opens with a tied design;
  - _Dense-to-MoE (`Sparse Upcycling`) and Dense-to-Looped (`Relaxed Recursive`) conversion:_ deferred
    to `studies/` and `@orkestrel/train` until backward throughput reaches `5,000` tokens/s on the
    reference host or a consumer triggers a sealed `studies/` probe beating dense LoRA and a
    uniform-router null control;
  - _`Ouro`, `Zamba2`, `Huginn`, `granite3.1-moe:3b`, and `gemma4` model families:_ deferred until
    upstream `llama.cpp` ships a reference architecture inside the `100M–1.5B` envelope and the user
    gives the word (plus `blocks`/`schedule`/`step` layer-sharing extensions if needed);
  - _`(3g)` `chromium-experimental-subgroup-matrix` & `Wasm 3.0` multi-memory:_ deferred with zero
    guard code until W3C WebGPU ships unflagged on Windows Dawn D3D12 and macOS Metal with
    post-`8c` GEMM share exceeding `45%` (for `(3g)`), or Wasm 3.0 multi-memory reaches baseline
    host coverage;
  - _Permanent `KILL` entries (do not reopen):_ `#39` synthetic `5e-3` single-layer `dot4I8Packed`
    bar (`step8c2-probe` hit `maxLogitDiff = 0.006476` on `Q4_K`; closed `#41` also stopped
    `dot4I8Packed` in Phase `1c` under `< 1.5x` whole-token GPU speedup over coalesced/block-hoisted
    kernels), dynamic per-token `Ouro` early-exit in `Backbone`, `(3e)` phantom-typed WGSL/WASM
    AST/DSL shader builder, backward `DP4A` (`dot4I8Packed` on gradients), elementwise backward
    fusion (`1.58%` GPU share), padding-free sequence packing, redundant tiled cross-entropy
    reimplementation (already shipped at `VOCABULARY_STRIP = 16_384`), `2026-12-02`
    `math-physics-frontiers.md` cuts (head-wide `U_256` Hadamard KV, Riemannian `ScaledGD` LoRA,
    Kahan 2-`BF16`, `Muon` on `<10M` micro-models, `ΣΔ` token-axis KV noise shaping, live
    `F16`/Koopman `DeltaState`, full-matrix `Shampoo`/`K-FAC`, reversible residual backprop,
    `α`-entmax, edge-`KAN`, and bandit LISA), codebook weight quantization and KV clustering
    (`clustering-moe.md`), Speed Wave 3 and Waves `A`–`G` cuts (`(f)` load-time 4-row weight
    repacking, `P4` cross-layer stream, `q80MultiplyTile`, `dotQ6_KFast`, `q6kMultiplyTile`,
    static `GraphicsBackward` submit coalescing, `emitRecur` FMA, `Memory64`, WASM `advance`
    unroll, `P-clone`, layer-split decode, network `ForwardInterface` proxy, full-vocab wire logits,
    16-bit wire probabilities, wire deflate, per-step delta snapshots, draft trees, pipelined
    drafting, Gumbel coupling, lenient acceptance, `@orkestrel/wgsl` `W4` third-axis `place`, and
    `TB-18a` weight-space QR orthogonalization for `F* + P*`).
