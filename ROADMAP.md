Each item is a chunk that reaches green before the next. An item keeps its number for life: a closed
item leaves this file and its number is never reused, so a commit message citing an item by number
stays true.

The user ruled this sequence on 2026-11-20 as the definition of a finished `@orkestrel/infer`. It runs
decisions and text generation for the Llama family and for Qwen3.5, from compressed or full-precision
GGUF files, at full strength on a server and in a browser, each on its own and the two together.
`@orkestrel/train`'s `ROADMAP.md` carries the training half. Every item holds `.orkestrel/infer/tenets.md`.

Step 1 (items 4 and 7, `learn-step1-closed`), Step 2 (item 5, `learn-step2-closed`), Step 3 (`f85c7438`, `VERDICT: PASS`), Step 4 (`485abdae`, `VERDICT: PASS`; closing items 6, 9, 11, 20a, 22, and the forward/diagnostic portions of item 23 alongside `@orkestrel/train` items 2, 3, 4, 5, 8, 11a, 12, and 14), Step 5 (`60bd63db`, `@orkestrel/infer@0.0.1` and `@orkestrel/train@0.0.1`), Step 6a (`b66c262`, tag `v0.0.2`, closing items 17 and 30 alongside `@orkestrel/train` item 21 part 1 and `@orkestrel/test@0.0.53` `b575a36`), Step 6b Phase 1 (`c2e77cc`, tag `v0.0.3`, closing items 23, 31, and 32 alongside `@orkestrel/train@0.0.3` `7ff4db7` and `@orkestrel/test@0.0.54`), Step 6b Phase 2 (`@orkestrel/worker@0.0.29` `6cddd8a` and `infer-pwa` `a87e173..e351902`, closing item 24), Step 6c (`0f04d62..094c045`, `@orkestrel/pdf@0.0.1` `9f47385`, closing item 36), Step 7a (`a5bbe2f..3dc50bf`, closing item 33), Step 8a (`3742264..ebca486`, closing item 34), Step 8b-1 (`f1393a2..dfb3e0b`), Release R1 (`bfca0db`: `@orkestrel/infer@0.0.4`, `@orkestrel/study@0.0.34` `266c33a`, `@orkestrel/interpret@0.0.31` `0ef7a09`, `@orkestrel/train@0.0.4` `12597d1`), Step 8c-1 (`edb6c49..730fa5a`, closing item 38), Step 8b-2 synthetic WebGPU (`7c762d8`), `@orkestrel/wgsl@0.0.1` `M3` (`5c6a0bc`, `GraphicsEncoder`, shipped in `@orkestrel/infer@0.0.5` `70d57b7` beside `@orkestrel/train@0.0.5` `bac857b` and `@orkestrel/wgsl@0.0.1` `3200702`), Phase `0b` (`M4` migrating `GraphicsForward` and `GraphicsBackward` onto `@orkestrel/wgsl@0.0.4` `b886c46`, retiring `PassBindCache`, `BackwardPassBatch`, and legacy shader/uniform/bind-cache helpers and closing item 12; live Ollama `granite3.1-moe:1b-instruct-q4_K_M` `10/10` parity closing item 21; `@orkestrel/scaffold@^0.0.156` + `SchemaMask.clear()`; `@orkestrel/study@^0.0.35` `hashStudyBytes` adoption under item 15), Perf Wave 1 (`@orkestrel/wgsl@0.0.5` `58bfd6d` + `infer` Phase `1c` closing item 41: coalesced block-hoisted GEMV/MoE + direct `subgroupAdd`, `addNorm`/`ropeCache`/`deltaPrep`/`deltaGateNorm`/`routeFused`/`expertGate` fusion, single-pass decode + overlapped `mapAsync`, GPU-resident `.slot` batching, and coalesced `fast`-only kernels; `dot4I8Packed` stopped under its `< 1.5x` whole-token GPU speedup stop rule while `#39` stays permanently `KILL`), Perf Wave 2 (item 42: `ADVANCE_COUNT = 4` greedy `advance` unroll, GPU `select` inside `BatchScheduler` and `verify`, and VRAM `verify`/`restore` + GPU `GraphicsDrafter`), `#29 (3d)` (CPU WASM bounded `THREAD_SPIN_MS = 0.25` ms busy-spin in `KERNEL_PROGRAM` and `ThreadExecutor` + `DeltaMixer` shared-worker prefill), Wave 2A (item 25: sealed `(a)` Qwen3.5 vs SmolLM2 head, `(b)` formal-record correction heads/LoRA vs `tev1:0.8b`, and `(c)` FinQA clean LoRA vs `tev1:0.8b`, alongside `@orkestrel/train` items 6 and 16), `@orkestrel/wgsl@0.0.7` adoption (`189e07f`: `width: 64` `sortRouterPairs`, collectives, variants, batch read/write), Speed Wave 3 (`3a`–`3c` `e2a0456`: `ThreadExecutor` tail-share + `EXPONENTIAL_FAST` `f32x4` + hoisted `$gemv*` + WebGPU `.slots`/`vec4` `q80BatchTile`/`schedJsMs`), Tri-Environment Waves `A`–`E2` (`217216d`: unified core `PortForward`/`ForwardWorker`/`GraphicsEncoder` retiring 22 duplicated wrappers, `Peer`/`Speculator` coordination + binary wire codecs, `expertBucket` MoE `tile32`, opt-in `'Q8_0'` `DeltaSnapshot`), Wave `G` (`G1` CPU command ring + `copy`, `G2` `Encoder` CPU WASM SIMD `4,578 -> 2,307.94 ms`, `G3` `GraphicsBackward` skinny-`F32` LoRA GEMM `2,099.4 -> 1,737.37 ms`; released as `@orkestrel/infer@0.0.6` `ca170e0`), Phase 6 (`060563e`: finite non-zero signed `TokenSpan.scale` seam beside `@orkestrel/train` `Wave 3A`/`3B` / item 7 `2bd9395`, published live as **`@orkestrel/infer@0.0.7`** `793f0f6` tag `v0.0.7` and **`@orkestrel/train@0.0.7`** `1805776` tag `v0.0.7` on `@orkestrel/scaffold@^0.0.158` and `@orkestrel/contract@^0.0.29`), Track B Wave `B3` (item 26, released in `@orkestrel/infer@0.0.8` `5fa7b53`/`e3b8e3d`: Hugging Face Llama and Qwen3.5 Safetensors base import into GGUF, bounded-memory `streamBase`, and separate `Q8_0`/`Q4_K_M` quantization), Track B Wave `B4` (item 19, released in `@orkestrel/infer@0.0.9` `a30ee7d`/`37b12b6`: Latent Diffusion image generation through `Diffuser` on CPU and `GraphicsDiffuser` on WebGPU over Diffusers, single-file `.safetensors`, and `stable-diffusion.cpp` GGUF checkpoints, `CLIPTokenizer`, and a pure-TypeScript `deflate` and `encodePNG` encoder on both hosts), and item `10` (`TB-01` caller output-parameter exemption, declined by the user `2026-12-07`) are closed. Closed items leave this file without reusing their numbers. Track A (`0.0.1`–`0.0.7`) and Track B Waves `B0`–`B4` (`@orkestrel/infer@0.0.8`–`0.0.9`, `@orkestrel/train@0.0.8`, `infer-pwa` `08fe2ee`) are closed and published; only the listed open items (`#13`, `#14`, `#15`, `#18`, `#20`, `#28`, `#29`, `#35`, `#37`, `#40`) remain open (published through `@orkestrel/infer@0.0.30`; see `.orkestrel/infer/plan.md`).

- **13.** Trigger: `@orkestrel/codec@0.0.23` published. Move a byte-join primitive into `@orkestrel/codec` (registering a `SURFACE_TRANSFERS` keeper one scaffold release ahead), then replace
  infer's `joinBytes` and `@orkestrel/browser`'s `concatBytes` with it.
- **14.** Trigger: `@orkestrel/contract@0.0.35` published. Share one SHA-256 pattern with scaffold's
  `DIGEST_PATTERN`, and replace infer's `SHA256_PATTERN` with it.
- **15.** Item 2's agreement read ran as a Study through `@orkestrel/study` (2026-11-21), keeping a
  hand-built set digest. `@orkestrel/study/server` already exports `computeStudySetDigest(entries: readonly StudySetEntry[])`
  (verified `2026-12-28`). Delete the local copy in `tests/setupStudy.ts`, import the owner, and confirm every
  `STUDY_*_SEALS` digest matches byte for byte.
- **18.** When a second package streams text from token bytes, or draws from logits, move infer's
  text assembly (`buildCompletion`, `computeStopHoldback`, and `isStop`) or its sampler out of infer,
  after `@orkestrel/codec`. A separate package for them is the user's call.
- **20.** **Layer/head zeroed-copy ablation and causal activation patching**
  (`.orkestrel/infer/research/models.md`; Empirical-Fisher `traceSections` shipped in `@orkestrel/train@0.0.4` `12597d1`,
  and broad `D-MECH-20` closed `2026-12-11`): open zeroed-copy layer and head ablation followed by causal activation
  patching only when a sealed read reports an error class that one adapter retrain leaves unresolved.
- **28.** **`@orkestrel/template` `Infinity` expression alignment** (`2026-12-28` check confirmed
  `isTemplateExpression` still calls `isFiniteNumber`): fix `{{ 1e400 }}` non-finite literal parity in
  `ChatTemplate` and `tests/setup.ts` after `@orkestrel/template` aligns `isTemplateExpression` with
  `decodeTemplateNumber` / `renderTemplateNumber`.
- **29.** **"Works well first, limits later" speed-bars and hardening pass** (`.orkestrel/infer/tenets.md`):
  the `SmolLM2-135M` decode gap, `Qwen3.5` CPU vision encoding gap, `B = 4` `PASS_GEMM_MIN` cliff, linear
  `computeStopHoldback`/`buildCompletion`, `MaskState`/`MaskInterface`, Varentropy `T = 0`, and `Qwen3.5-4B`
  multi-bank WebGPU text pass (`23.04–24.20 tok/s`, `2.66 GiB`, `infer@0.0.11`) are closed. Open: `4B` vision
  checks, concurrent `BatchScheduler` `M_knee = 32` prefill pacing behind measured stalls, ARM NEON
  `Q6_K`/`Q8_0` repacking parity against Ollama, and wider quantization/host coverage read through item `#30`.
- **35.** **Per-block `U_32` Rademacher–Walsh–Hadamard `'Q4_0'` paged KV cache** (`.orkestrel/infer/research/frontiers.md` `P1b`,
  triggered only when a trunk passes the `8K` needle test, exceeds `Q8_0` KV budget, and clears `cos >= 0.995`
  over unrotated `'Q4_0'`).
- **37.** **Shared image, codec, and byte-source extraction (image half closed, byte-source half open):**
  the image, PNG, JPEG, inflate, deflate, and bicubic resampling half closed onto
  `@orkestrel/image` and `@orkestrel/pdf`, deleting duplicate image/codec code from `@orkestrel/infer`.
  Trigger for the shared `ByteSourceInterface` / `PDFSourceInterface` half: next `@orkestrel/codec` extraction round.
- **40.** **Architecture and GPU hardware deferrals (`2026-12-28` reconciled; permanent kills live in `.orkestrel/infer/kills.md`):**
  envelope is the `1.06B` `flagship` trunk, `~500M` distilled sibling, and `4B` library ceiling (`5,000 tok/s`
  backward gate cleared on `d96x6–d384x8`, not on `0.8B`).
  - _Physical-vs-logical block schedule (`blocks`, `schedule`, and `step`):_ deferred until a `<= 4B` layer-shared base enters an active consumer.
  - _Dense-to-Looped (`Relaxed Recursive`) conversion:_ deferred until `0.8B+` backward throughput exceeds `5,000 tok/s` on the reference host or a sealed probe beats dense LoRA.
  - _`Ouro`, `Zamba2`, `Huginn`, and `gemma4` model families:_ deferred until upstream `llama.cpp` ships a reference architecture inside `<= 4B` and the user approves.
  - _`(3g)` `chromium-experimental-subgroup-matrix` and `Wasm 3.0` multi-memory:_ deferred with zero guard code until unflagged across Windows Dawn D3D12 and macOS Metal (with GEMM share `> 45%`) or baseline Wasm 3.0 host coverage.
