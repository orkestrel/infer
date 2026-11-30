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
audit closed at `60c3611` on 2026-11-29). Item 5 is the second step, through one harness, whose
build and closing gate closed on 2026-11-30 (`learn-step2-closed`, `bb24b76`) with its independent
audit running beside item 6's preparation step. Item 6 runs with `@orkestrel/train`'s items 2 and 3,
first in a preparation step after item 5, then in a training step on both hosts. The release
follows.

- **5.** Bring each host to full strength, on its own and together, through one harness. It runs a
  model on the server, in a page, or both, each alone or together, and takes every number this item
  reads in one pass, in sequence (the user, 2026-11-28):
  - **Browser:** WebGPU kernels in WGSL for every format learn reads, on both families (TypeGPU
    waits for the user's word). The base file is cached through `@orkestrel/indexeddb`, and load and
    generation progress comes through `@orkestrel/emitter`.
  - **Server:** concurrent requests over a pool of backbones through `@orkestrel/pool`, and model files
    served by byte range to browsers.
  - **Together:** a page loads a model from the server and runs it locally, or hands the work to the
    server when the device can't run it.
  - **`BF16` held resident** (item 3's deferral, from item 4): a BF16 matrix read in its format by
    the CPU and GPU kernels, never widened.
  - **Candidates, each decided by the harness's measurement** (`guides/learn.md` § Deferred and limits):
    - the Cache API beside `@orkestrel/indexeddb` for the browser's copy, as Transformers.js caches;
    - a per-device choice among a model's compressed files;
    - general-purpose compression of served bytes, which saved 3% on Ollama's SmolLM2-135M `q4_K_M`
      file, 5% on its `q8_0` file, 22% on learn's BF16 import, and 29% on BF16 with each value's
      bytes split by position (zstd, 2026-11-22);
    - a compressed key-value cache.
  - **Item 3's speed deferrals:** the built compressed kernels timed against the F32 kernel at 1 and
    64 tokens (`Q5_0` and `Q6_K` untimed), a speed gate per compressed file, and a real compressed
    file generating in Chromium through the page harness.
  - **Item 4's latency bar:** a judge call on Qwen3.5-0.8B's `q8_0` file at the 128-token limit
    within 450 ms at depth 12 on 15 Node workers, where it read p50s of 605.6 ms on 2026-11-25 and
    499.5 ms on 2026-11-26 (the user's ruling, 2026-11-26). Read the spread over repeated solo runs,
    with the host's other load recorded and only the model under test loaded, before the bar is held
    (`.orkestrel/debrief.md` D92). By the user's ruling of 2026-11-29 the bar sits on the graphics
    path in a page, and the CPU reading is recorded with no bar.

  Close when each host meets its speed bar and a page-and-server proof runs both ways. On the CPU,
  the bar is within about 3× of Ollama's CPU daemon on the same file, set exactly from the item's
  first reading. In the browser, the GPU path must be faster than the CPU path. A missed bar gets one
  tuning unit, item 9 among it, and then goes to the user. By the user's ruling of 2026-11-30, a
  missed speed bar whose reading is a reasonable time is recorded as read and settled.
  - **Built and read on 2026-11-29 and 2026-11-30** (`.orkestrel/learn/designs/both-hosts.md`;
    `guides/learn.md` § Costs and limits, § Agreement with Ollama, and § Deferred and limits):
    - The whole forward runs on the graphics device behind one forward seam under the one
      `Backbone`, with WGSL kernels for every format learn reads, on both families, in short
      submissions that keep each pass under Windows' 2 s limit on the NVIDIA card. In a page,
      Qwen3.5-0.8B's graphics half agrees with Ollama at every decisive position of the sealed set,
      and reads faster than 15 Web Workers in median on prefill and on each decode prompt, level
      with its identical side on one decode prompt, which the user's ruling of 2026-11-30 settles.
    - The CPU reads within 3 times Ollama on Qwen3.5-0.8B's prefill and decode with the draft on,
      and on SmolLM2-135M-Instruct's prefill. SmolLM2-135M-Instruct's decode, 3.096 to 3.379 times,
      holds no bar by the user's ruling of 2026-11-29. Drafted generation reads no slower than plain
      on the three sealed draft prompts.
    - A judge call on Qwen3.5-0.8B reads p50s of 158.7 to 160.8 ms at depth 12 on the graphics half
      in a page, within 450 ms, and 548.5 to 593.7 ms on 15 Node workers, recorded with no bar.
    - `BF16` held resident; the pool of backbones, each over a thread forward of its own, with
      cache slots keyed to their conversations; chunked prefill and context shift, off by default;
      files served by byte range; the page's IndexedDB cache; progress events; and the page and the
      server handing work to each other, proved both ways on tiny files.
    - The vision encoder's tiled attention reads 3.52 times as fast at 4,080 patches in the strict
      mode, its bits unchanged.
    - Item 3's speed deferrals: the compressed kernels timed against F32 on the CPU, a speed gate
      per compressed file, and each compressed file generating in Chromium. The four candidates are
      ruled in `guides/learn.md` § Deferred and limits, and the rounding rows read with learn's
      rounding kept as sealed.
    - The 640 × 480 image prompt's first token, read once more after the encoder's GELU table: 4.25
      times Ollama's, from 11.70, settled as read (the user, 2026-11-30).
  - **Remaining.** The step's independent audit, running beside the fine-tuning preparation step.

- **6.** Load the adapters `@orkestrel/train` writes: GGUF LoRA adapters that llama.cpp also reads, over
  both families, in decisions and generation. Its loader lands in the preparation step beside
  `@orkestrel/train` item 2's file formats.
  - Because `ollama.exe` `0.40.19` removed runtime LoRA `ADAPTER` support (2026-11-30 probe and
    user ruling), runtime unmerged GGUF LoRA interop is proved against `learn` and bundled
    `llama.cpp` (`llama-server --lora`) across both families before any training, while
    `ollama.exe` `0.40.19` loads and serves `@orkestrel/train`'s `mergeGGUF`-merged weights
    through `/api/create` on both families.
  - It closes with `@orkestrel/train` item 2, when learn and bundled `llama.cpp` load train's
    adapter across both families, `ollama.exe` `0.40.19` serves the `mergeGGUF`-merged file, and
    the fine-tuned adapter beats the untrained model on a sealed test of generated records (the
    user, 2026-11-28 and 2026-11-30).
  - After `@orkestrel/learn` and `@orkestrel/train` publish, after rows exist that no hosted model
    wrote or labelled (`.orkestrel/learn/tenets.md`, "Provenance"; the user, 2026-11-25 and
    2026-11-28), read a Qwen3.5 decision head against SmolLM2's on a sealed set, the memory
    study's formal-record corrections on a fresh sealed study-register set against `tev1`
    (`713e0af`), and item 6's fine-tuned adapter against `tev1`.

Items 8 onward open on their trigger, not in sequence.

- **8.** When a host reports a close failure, or at the next unit that edits `FileSource.read` in
  `src/server/sources/FileSource.ts`, make a failing `handle.close()` in its `finally` keep the read's
  own outcome. Today it surfaces a raw host error. The R2 closure check raised it as an advisory on
  2026-11-20.
- **9.** When a consumer's bar falls under the judge's p50 at the admitted limit (120.6 ms on 15 Node
  workers, 2026-11-20), move normalize, rotation, and the residual add into the kernel. U10 measured
  that work at about 15 ms per call on the calling thread. Keep `PARITY_DIGEST` bit-equal under `strict`.
  Item 4's 450 ms bar on Qwen3.5-0.8B holds on the graphics path in a page, and on 15 Node workers
  that file's p50 at depth 12 reads 548.5 to 593.7 ms, recorded with no bar (the user, 2026-11-29),
  so item 9 waits on its trigger.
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
- **16.** In the preparation step for `@orkestrel/train`'s fine-tuning, before publication (the user,
  2026-11-28), move learn's Jinja subset into `@orkestrel/template`, by the user's direction of
  2026-11-20. Learn and train then render chat templates through it. Template becomes a template language in the shape of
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

- **20.** When a sealed read isolates a class of generated-text error that an adapter fit does not fix,
  trace it to a layer and a position by activation patching and attribution over
  `@orkestrel/train`'s backward pass, read on SmolLM2-135M or Qwen3.5-0.8B first
  (`.orkestrel/learn/research/editing.md`). No published work traces Qwen3.5's recurrent layers yet.
- **21.** After learn and train are published, as the first model family added then (the user,
  2026-11-29: "Agreed, make sure it is part of the plans"), run mixture-of-experts models: a router
  that sends each token to a few expert blocks, top-k selection, shared experts, the expert matrices
  in the GGUF names llama.cpp reads, and the kernels on both hosts. The first file is IBM's
  `granite3.1-moe:1b-instruct-q4_K_M` from Ollama (1.33 billion weights, about 0.43 billion active,
  834 MB), read against Ollama on a sealed set (`.orkestrel/learn/research/clustering-moe.md`; 6 to
  8 hours, and about 2 for the browser's GPU path). `@orkestrel/train` item 13 trains it.
- **22.** **Schema and grammar-constrained decoding** (prioritized right after step 5 publication):
  lift `LearnProvider`'s refusal of `options.schema` (`guides/learn.md` § Deferred and limits) by
  implementing JSON-schema and grammar-constrained token masking in `src/core` over
  `@orkestrel/contract` schemas on both Node and Chromium so 135M–1.5B models reliably emit
  structured tool and JSON outputs.
- **23.** **WebGPU (`GraphicsForward`) feature parity and hybrid-GPU diagnostics** (prioritized right
  after step 5 publication): bring `GraphicsForward` to parity with CPU `ThreadForward` by adding
  WGSL vision `Encoder` passes, GPU multi-slot KV and DeltaNet `save`/`load`, WebGPU MTP `Drafter`
  support, and explicit selected-adapter diagnostics (vendor, architecture, integrated-vs-discrete
  visibility, and measured buffer/memory ceilings) in `chooseDevice`.
- **24.** **Offline-first single-bundle static PWA and local COOP/COEP launcher** (after step 5
  publication): package the offline browser app as a static-served-offline PWA (Service Worker
  asset caching, `@orkestrel/indexeddb` `CachedSource` for base GGUFs, and `IndexedDBCheckpointStore`
  for resumable adapters and checkpoints, plus a 1-command local `http://127.0.0.1` launcher built
  on `@orkestrel/server` with `COOP: same-origin` and `COEP: require-corp` security headers) so the
  app runs offline after first load with full WebGPU, 15-worker `SharedArrayBuffer` WebAssembly, and
  persistent IndexedDB. Capitalize on `@orkestrel/worker` — extending it with a `./browser` Service
  Worker and Web Worker surface and reusing its core `createWorker` (`Queue` plus `Pool`) for
  background inference, training, and merge jobs — while keeping raw `file://` as an optional
  degraded single-threaded (`SerialExecutor` plus `<input type="file">`) fallback only.
