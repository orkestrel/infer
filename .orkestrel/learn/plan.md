# learn: a host-agnostic TypeScript decision model

## Goal

Ship two packages:
- `@orkestrel/learn`: loads a small decoder model file and answers typed decisions, from `src/core` on any host;
- `@orkestrel/train`: fits and calibrates those decisions and writes the model files.

## Exit criterion

- Agent's triage study answers through the learn judge in-process, with `JudgeInterface` unchanged.
- One judge call reads a p50 of 450 ms or less at the admitted state limit on Node, with the p99 reported.
- On a fresh, sealed, labelled corpus, the judge:
  - matches or beats the single cutoff on agreement;
  - matches or beats `tev1` on corrections kept;
  - is read beside a plain-rule control.
- The same model files give zero flipped decisions in Chromium.

## Repositories

- **`@orkestrel/learn`:** this repository. It has no remote, and it is rewritten under `tenets.md`.
- **`@orkestrel/train`:** its own repository at `C:/Users/mikes/WebstormProjects/train`, with no remote, scaffolded on 0.0.142 (`2145a7e`). It develops against an uncommitted tarball pin of learn until learn publishes (D2).
- **`@orkestrel/scaffold`** (`https://github.com/orkestrel/scaffold`): the § Bindings amendment (D1).
- **`@orkestrel/agent`** (`https://github.com/orkestrel/agent`): the first consumer, through its triage study.

## Governing skills

- `orkestrel-harden` governs each package unit.
- `orkestrel-scout` governs each unit before its brief.
- `orkestrel-dispatch` and `orkestrel-parallel` govern lanes.
- `orkestrel-falsify` governs the audit.
- `orkestrel-journey` governs the Chromium proof.

## Design

The packages, model files, and the readings behind them are recorded in `eb9eb20` and `research/probes.md`.

| Package | `src/core` | `src/server` | `src/browser` |
| --- | --- | --- | --- |
| `@orkestrel/learn` | types and errors; a byte-source seam with an in-memory source; GGUF read and build; header contracts; tokenizer; importing a base from safetensors and `tokenizer.json` into GGUF; TypeScript reference kernels; the WebAssembly SIMD assembler; a thread seam (a shared-memory protocol with an `Atomics` barrier) with a one-thread implementation; the forward; the head readout; calibration; the judge | a byte source over `node:fs`; a thread host over `node:worker_threads` | a byte source over HTTP ranges; a thread host over Web Workers when `crossOriginIsolated` |
| `@orkestrel/train` | a row contract; folds; class weights; head fitting; calibration; the operating table; feature extraction over learn's thread seam | rows from NDJSON files; file writes | rows from a `Blob` or a stream; a head file handed to the page |

- **Base import lives in `@orkestrel/learn`'s core.** The runtime's own proofs and its consumers convert a model on any host, and GGUF stays the one format the runtime loads.

- **Model files.** GGUF files, each identified by SHA-256:
  - one base, in BF16, with its tokenizer in its metadata;
  - one or more head files, each carrying an owned `orkestrel.*` record: the base digest, the question signature, the labels, the calibration, the data digest, the seed, and the metrics.

  They are never published to npm.
- **Reading headers.** Base metadata is foreign, so validate only what is read. The `orkestrel.*` record is owned, so admit it whole.
- **Kernels.** The WebAssembly SIMD kernel on workers is the fast path. The TypeScript kernel is the exactness oracle, and the fallback where `WebAssembly.validate` refuses SIMD.
- **The judge** implements `JudgeInterface` directly. It binds a head to a question by its content signature, refuses a question no head answers, and throws `'QUESTION'` before inference for an over-limit state.
- **Dependencies.**
  - `@orkestrel/learn` depends on `contract`, `abort`, `agent`, and `codec`.
  - `@orkestrel/train` depends on `learn`, `contract`, and `ndjson`.
- **The first model** is SmolLM2-135M, frozen, with fitted heads.
- **Feature depth.** A head file records the depth its feature reads. The forward stops at the deepest depth any loaded head needs. P1 read layer 18 as the strongest correction depth.
- **The first training capability** is frozen-feature heads: multinomial, plus a binary head for a rare class.
  - It refuses a label with fewer rows than folds.
  - It reports an operating table of caught against false.
  - The caller picks the cutoff.
  - Calibration fits temperature and bias on rows the fit never saw.

## Claims

1. The WebAssembly kernel sits within 1e-4 relative L2 of the TypeScript oracle on every shape.
2. `src/core` imports no host module, and runs each package's judge or fit on one thread with an in-memory source.
3. One base file and one head file give zero flipped decisions between Node and Chromium on a pinned reference set.
4. The judge answers every `choice`, `score`, and `noul` question a head binds. It refuses the rest by key, and on abort carries the questions already answered.
5. The trainer reproduces the cross-validated correction AUC of `research/probes.md` within 0.01 on the same rows.
6. `importBase` reads every Llama checkpoint layout another trainer saves in Hugging Face's format: one file or an index of shards; F32, F16, or BF16; and a tied or untied output. It refuses any tensor no GGUF tensor maps, by name. The head file's format is documented field by field, so another trainer can write one.

**Release bar.** A finding blocks a release when it flips a decision, breaks a face on its host, or breaks `JudgeInterface` conformance.

## Stops

| Seam | Stop | What reopens it |
| --- | --- | --- |
| Speed | The admitted limit's p50 clears 450 ms on Node | A consumer with a tighter bar, or a browser bar that CPU workers miss |
| Rare class | The caller picks the cutoff from the operating table | A fresh read that misses while its AUC shows signal: open adapters |
| Portability | Zero flips on the reference set | Any flip |

## Open decisions

- **D7.** The output-parameter exemption, which lets a kernel write a typed array its caller passes in. The scaffold session held it because it changes § Immutability. P1 measured it as free (0.971 to 0.997). Kernels need it only if an owning entity can't hold its own buffers, so the user rules on it when a unit shows that need.
  - **U10 showed one need on 2026-11-19.** Widening the base straight into the weight memory would drop a temporary copy, which costs up to 110 ms of a roughly 1.3 s load, once per load. Without D7, that needs either a duplicated widener or a destination argument.
  - **The recommendation was to keep D7 held,** with the temporary copy kept.
  - **Scaffold 0.0.143,** drafted in another session, adds bindings exemptions only for records a function creates and fills itself. It keeps "a record a caller passed is never written", so D7 stays held.
- **D4.** The consumer arm and the fresh read need the agent session's resources.
  - Its chat study asks no judge.
  - A memory-study arm is a planned unit in Agent after Study 0.0.28 is pinned and its version cleanup lands.
  - Its labeler takes a sealed Study packet, not raw turns, at about 17 s per four-row request.
  - Coordinate with that session at each step.

## Deferred

The sequenced work beyond this campaign lives in `ROADMAP.md` and in `@orkestrel/train`'s `ROADMAP.md`, ruled by the user on 2026-11-20.

| Item | Trigger |
| --- | --- |
| Constrained option readout | U5's arm reads it above chance |
| TypeGPU and the `webgpu` package | The user's word |
| Training rows from CSV files through `@orkestrel/csv`, in train's faces | A dataset that arrives as CSV |
| The fresh read as a Study through `@orkestrel/study`: sealed evidence and separate grading | § Sequence's fresh read (D4, D8) |
| A byte-join primitive in `@orkestrel/codec`, which this package's `joinBytes` and browser's `concatBytes` would reuse | A codec pass, after U5 |
| A SHA-256 pattern in a shared package, which this package's `SHA256_PATTERN` and scaffold's `DIGEST_PATTERN` would reuse | A runtime package that owns digests |

## State

- **2026-11-19.**
  - Two probe rounds and one blind design round are done (`eb9eb20`).
  - The user ruled the names, `tenets.md`, and D1's dispatch.
  - P1 closed: the admitted state limit is 128 tokens within 450 ms on workers, and `src/core` alone on one thread answers a 16-token state in 130 ms. Layer 18 carries the correction signal better than layer 30. A kernel writing a caller's output array costs no speed.
  - No package code exists yet.
- **2026-11-19.** D1 landed in scaffold `55d6dd069`, unreleased.
- **2026-11-19.** The agent session answered D4: its chat study asks no judge, its memory study can take an arm only as a planned unit, and its labeler needs a Study bundle. The seam check moves into U5, and the fresh read moves to the exit criterion's read.
- **2026-11-19.**
  - The user ruled that any `@orkestrel` package may be added, which closes D5 and D6.
  - The user ruled that the fresh read uses new ABCD and Taskmaster turns, labelled through a Study bundle, which closes D8.
  - U0 rebuilt this repository as a fresh scaffold 0.0.140 workspace with `src` core, browser, and server (`983016e`). Its gates are green.
- **2026-11-19.**
  - P2 closed with PASS: Node and Chromium agree bit for bit on 500 rows in both arms, and `strict` is BIT-EQUAL at 1.23 to 1.35 times `fast`.
  - The page runs as fast as Node, and an isolated page runs 15 Web Workers at 149 ms for 75 tokens.
  - Scaffold 0.0.141 is published with the contained-`let` rule.
- **2026-11-19.** This repository adopted scaffold 0.0.141, with its gates green. It carries the contained-`let` rule, D1: a counted `for` index, and block-local accumulators before such a loop.
- **2026-11-19.**
  - U1 typed the public contracts and the error (`5272e88`), and its names close D3.
  - U2 (model files, byte sources, the tokenizer, and the base import) and U4 (kernels, executors, and thread hosts) were integrated in `b2712c0`.
  - Every test suite passes, and the service project reads the 269 MB base in 316 ms against an 874 ms bar.
  - `check:src:server` fails on `WebAssembly`, because the vendored server scope's lib omits it. Scaffold's next release carries the fix, by the user's ruling.
- **2026-11-19.**
  - U5 added the forward, the head, and the judge (`5a59c57`). On SmolLM2-135M, ` Paris` ranks first, layer-30 features sit within 1.677e-6 of round one, and the judge matches P2's decisions on 500 rows. One judge call at 75 tokens, depth 18, on 15 Node workers reads 129.4 ms against the 450 ms bar.
  - A `setTimeout(0)` yield between blocks cost 266.6 ms over 17 yields on Windows. A `MessageChannel` yield replaced it.
  - This repository adopted scaffold 0.0.142 (`aeb28ed`), whose server scope compiles under core's library. Every gate is green.
- **2026-11-19.**
  - The user ruled D2 as option 1: train is its own repository, developed against a tarball pin of learn.
  - The user ruled no Python anywhere, with weights as data that move between trainers through standard formats (`tenets.md`). That drops initialization and pretraining from § Deferred, and adds claim 6.
  - U7 (`fafeaa6`):
    - moved the service proofs that read machine-local probe outputs and E1 rows into the on-demand `tmp/probes/learn-parity` probe, which passes;
    - proved claim 3 in the package, with Node and Chromium both asserting one committed parity digest;
    - made the yield proof an ordering.
  - Every gate is green: service 21 passed, and the judge reads 129.1 ms.
- **2026-11-19.**
  - The user ruled the Llama family first, to completion, as the baseline. Generation and Qwen3.5 join § Deferred with their triggers (`9d51641`).
  - U9 (`cc8a5f1`) made claim 6's import half true:
    - `importShards` reads an index and its shards, refusing each shard mismatch by name;
    - a stored `rotary_emb.inv_freq` is dropped, and every other unmapped tensor refuses;
    - tied output is read from `tie_word_embeddings`;
    - the architecture-neutral readers carry no Llama names.
  - SmolLM2-135M split into two shards imports to the same 270,814,720 bytes as the single file.
  - `createBackbone` now refuses a memory past 4 GiB before allocating it, instead of throwing the engine's `RangeError`.
  - Every gate is green: service 22 passed, and the judge reads 121.7 ms.
- **2026-11-19.**
  - U6 built `@orkestrel/train`'s first capability (train `0546179`): `Trainer.execute(rows, signal)` fits a weighted multinomial or a binary head over frozen features, chooses L2 by inner cross-validation, calibrates on a held fold the fit never saw, and returns the head file through learn's `buildHeadGGUF`. Its faces read NDJSON rows from files, Blobs, and streams.
  - Train's gates are green against a tarball pin of learn `a991463`.
  - Claim 5 holds: the on-demand `tmp/probes/claim5` probe reproduces P1's depth-18 correction AUC exactly, 0.9302 binary and 0.9203 7-way, a difference of 0. A shuffled-label control reads 0.574.
  - The fit of 25 binary folds takes 32.9 s on one thread, after 86.4 s of forwards for 2,770 rows on 15 workers.
  - A consumer of a never-published package can run `scaffold repair` only with `--offline`: online repair fails to fetch learn, and every verb refuses the `file:` pin.
- **2026-11-19.** The user asked what contract and the other Orkestrel dependencies need for learn and train's performance.
  - CPU profiles of a base load, a 600-row training run, and 21 judge calls put contract under 0.5% of main-thread time in every phase. `parseJSON` runs at 1.00× `JSON.parse`. Contract needs nothing.
  - codec's `decodeUTF8` is 62.6× slower than a strict `TextDecoder`. It costs 148.7 ms of the 1,380 ms load.
  - ndjson runs at 1.23× a bare split-and-parse; abort doesn't appear.
  - Claude Fable 5.2 reviewed the evidence pack (`tmp/units/perf-consult-pack.md`). The remote session got `tmp/units/remote-perf-handoff.md`: change codec `decodeUTF8`; leave contract, ndjson, and abort, with optional small guards.
  - The in-house hotspots are learn's TypeScript gate loop on the calling thread (`Backbone#feed`, about 55 ms of a 129 ms judge call) and train's scalar-accumulator fit arithmetic.
- **2026-11-19.**
  - U8 wrote learn's guide (`0b0533f`): 281 exports documented, with parity proved by `tests/guides.test.ts`. Train's guide followed (train `c49ff16`): 72 exports.
  - U10 moved the SwiGLU gate into the kernel across the executor's threads (`c6ed6f2`), bit-identical in both modes, with `PARITY_DIGEST` unchanged and P2's 500 fast-arm decisions still matching.
    - In the service gates, the judge reads 97.7 ms, against 122.6 ms; the standalone profile reads 84.6 ms, against 128.8 ms.
    - A no-op dispatch costs 53.8 µs.
    - The calling thread still spends about 18 ms per call on normalize, attention prep, and add. Moving that work is worth at most about 15 ms, so it's optional.
    - Widening straight into the weight memory needs D7, which stays held.
  - Scaffold 0.0.143, drafted elsewhere, adds bindings exemptions for records. The scaffold session holds the campaign's six other gaps for 0.0.144.
- **2026-11-19.** U11 blocked the fit's sums and looped Adam by index (train `cb96126`), byte-identical.
  - One fold fit runs 1.84× faster binary and 1.75× faster 7-way.
  - Claim 5 holds on Node 22 with identical AUCs: the binary fit takes 18.4 s and the 7-way 108.7 s, against 32.9 s and 234.7 s, and the forwards 71.7 s, against 86.4 s.
  - U11's threads note (train `tmp/units/u11-threads-note.md`) recommends giving learn's thread host a caller-named program, and building train's fold scheduler in train's core over it. That's an estimated 12.5× on 15 workers, with binary bounded near 4 s by memory bandwidth.
- **2026-11-19.** U12 let learn's thread hosts run a program the caller names (`4d2d4c0`): `start(program, setup, signal?)`, `KERNEL_PROGRAM`, and per-host bootstraps.
  - The forward is unchanged, with `PARITY_DIGEST` intact and the judge at 89.2 ms.
  - The vendored browser test page isn't cross-origin isolated, so Chromium proves only the `HOST` refusal in the gates.
  - The on-demand `tmp/probes/thread-program` probe serves an isolated page and proves a caller program and the kernel's strict parity on Web Workers. It replaces P2 as that path's proof.
  - The scaffold session holds an opt-in for an isolated browser test project as gap 7.
- **2026-11-19 and 2026-11-20.**
  - U13 (train `5a1b5a0`), U14 (`3987228`), and U15 (train `3da2c28`) landed with every gate green.
  - The falsify audit ran: two Sonnet 5.5 lanes, ruled in `audit-verdict.md` (`3247300`).
    - L7, L9, X1, and the tokenizer's quadratic merge (O1) are BROKEN and go to fix units.
    - Every other claim is CONFIRMED.
  - Scaffold 0.0.143 and 0.0.144 are published.
    - 0.0.144 closes the campaign's scaffold gaps 1 to 7: never-published dependencies, the parity rules, the brief's surface check, the Windows PATH split, profiling, `TrainerInterface`, and opt-in isolation.
    - Learn and train hold `^0.0.142` until the adoption wave, which also takes contract 0.0.27 and codec.
  - The campaign paused at the user's request, with the fix units waiting for the user's go.
  - The scaffold session started the fleet re-pin and publish wave (contract 0.0.27, codec 0.0.13, scaffold 0.0.144). By the user's ruling, learn resumes once the wave is done. Until the scaffold session posts "WAVE DONE", learn takes no heavy lane ticket and adopts nothing new.
- **2026-11-20, overnight, at the user's word** (relayed through the scaffold thread and read there): learn resumed to finish the Llama baseline. Current pins are kept.
  - Train dropped its unused abort and codec dependencies (train `7127f21`; audit X1).
  - **Exit criterion, the latency half:** one judge call at the admitted limit of 128 tokens, depth 18, with 2 heads on 15 Node workers, reads p50 150.5 ms and p99 169.8 ms over 101 calls, against the 450 ms bar (learn `3987228` through train's pin; `train/tmp/probes/limit`).
- **2026-11-20, the fresh read and the arm.**
  - **The fresh read** (`research/probes.md` § The fresh read), under E1's truth rule (684 rows where both labelers agreed):
    - at matched coverage, learn reads 98.36% against the single-cutoff classifier's 94.79%; on every row, 88.89% against 81.43%. The keyword floor reads 62.28% and the majority floor 35.96% on every row;
    - on exactly the classifier's own answered rows, learn reads 93.97% against its 94.79%;
    - corrections: n = 4, and learn keeps 0 at 0.5. On the 775 settled rows (the sensitivity line), 0 of 11. `tev1` stays open until the user's daemon is up; post hoc AUC 0.824.
  - **The consumer arm** (the agent session's rehearsal, a no-model run): agent's memory triage answered through `LearnJudge` in-process, with `JudgeInterface` unchanged, 0 faults, and `first` p50 160 ms. But the E1-trained head collapses to `fact` on the study's long synthetic desk briefings (134 of 134), so the quality doesn't transfer. No live 4B run was spent.
  - **For the user's morning decision:**
    - the correction miss: the rare-class stop's trigger, adapters;
    - the arm's domain shift: length-bounded triage at 128, sentence-level reading, or in-domain training data. The agent's check against Run 4's categories found sentence-level reading a router, not a classifier: "refer if any sentence is non-fact at 0.5" flags 36 of 39 non-fact arrivals but refers 66% of arrivals, against `tev1`'s 36%, and finds no correction. So corrections need in-domain data;
    - the morning's `tev1` and Mica columns.
- **2026-11-20, the fix units and part 4.**
  - U16 (`1191865`) repaired L7, L9, and O1 in learn. Train bounds `encodeStates` with learn's `matchesTokenBound` (train `01fdc3b`), re-pinned to `1191865`. Every gate is green, and each repair's mutation probe turns red with its load-bearing line disabled. One run of `a` at 32,000 characters encodes in 38.8 ms, against 57.2 s.
  - **The re-audit** (one fresh Sonnet 5.5 lane, `audit-verdict.md` § The re-audit) confirmed R1, R3, and R4. It found that L9's repair missed `FileSource`'s three source-error wraps, which kept `SOURCE` under an aborted signal. The Orchestrator reproduced it and repaired it (`d625452`), proved by a mutation probe. Learn's gates are green, and train is re-pinned to `d625452` and green. **The audit is closed.**
  - **Exit criterion part 4 holds** (`tmp/probes/chromium-flip`): an isolated headless Chromium page (Edge 157) reads the base over `HTTPSource` ranges, binds the deployment head `af523aa9`, and answers the 800 fresh rows on 15 Web Workers. 0 of 800 decisions flip against Node's fixed answers; 454 rows are bit-identical, and the largest probability difference is 2.2e-16. The page's judge reads p50 23.4 ms and p99 58.8 ms on these rows, against Node's 22.7 ms and 57.1 ms.
- **2026-11-20, morning: the user's ruling** (in the agent thread, read there): "anything learn related should stay in learn as far as decisions to be made about it but make sure it has everything it needs in terms of the agent package." Learn decides the arm's domain shift. Ollama is back, and the agent session queued `tev1` and Mica on the fresh rows (ticket `agent-fresh-judges`, daemon 11435). Agent 0.0.48 publishes in the wave, so learn re-pins `@orkestrel/agent` to `^0.0.48` at adoption.
- **Learn's decision on the arm: in-domain sentence rows (option 3), read through option 2's sentence rendering. No live 4B run on the E1 head.**
  - **Option 1 is rejected.** The rehearsal's 36 arrivals of 128 tokens or fewer collapse to `fact` too, so a length bound only moves work to the 4B.
  - **Option 2 alone is a router, not a classifier.** It refers 66% of arrivals, and its 36 of 39 recall was read on endurance, the study's evaluation world. A live run on it would be redone once the in-domain head exists.
  - **Option 3 is the fix, at sentence level.** A briefing holds several statements, and the ledger records statements, so the head trains and reads on sentences.
    - Rows come from the development world only, projected by the agent session from public text. Never the evaluation world, Run 4, or any oracle.
    - Labels come from two labeler passes, under E1's agreement rule.
    - The arrival rule is fixed on development rows before endurance is read once against Run 4's categories, with answers fixed first.
  - **Corrections:** the rare-class stop's first remedy, a caller cutoff from the operating table, is read on the in-domain head. Adapters open only if it still misses with its AUC showing signal.
- **The exit criterion:**
  1. The arm answers in-process with `JudgeInterface` unchanged, met mechanically; the head's quality doesn't transfer to the study's long briefings.
  2. Latency, met, and met again with the test-2 head: p50 120.6 ms and p99 189.5 ms at 128 tokens.
  3. **Met on test 2** (`research/probes.md` § Test 2: the read): learn keeps 141 of 219 agreed corrections against `tev1`'s 82 (7 false against 53), and reads 87.01% on every row weighted to the natural mix, against the classifier's 80.64%. The first fresh read's miss, 0 of 4, prompted the correction-rich retraining.
  4. Chromium, met, and met again with the test-2 head: 0 of 1,176 flips on test 2.
- **2026-11-20: the user ruled no publishing of learn or train yet:** "they're looking good but not fully ready yet."
- **2026-11-20: the user approved the definition of finished and its order**, recorded as `ROADMAP.md` here and in `@orkestrel/train`, with the standing rules in `tenets.md`. This campaign is `ROADMAP.md` item 1.
- **2026-11-20, the study read** (`research/probes.md` § The study: the read): agreement beats `tev1`, 83.59% against 78.24%, but corrections in the study's formal-record register miss, 2 of 12 against 9.
- **Learn's decision: one more bounded round for that register,** as test 2 fixed conversational corrections.
  - **Training:** study-register correction rows drawn from the development world's public text, labelled by the same passes.
  - **Reading:** a fresh, sealed study-register set that endurance and the development world never held.
  - **Its stop:** if that read still misses while its AUC shows signal, the rare-class stop opens adapters (`ROADMAP.md` item 6). Item 1 then closes on § Exit criterion as written, and study-register corrections are carried as a named condition into items 4 and 6.
- **2026-11-20, the register read** (`research/probes.md` § The study register: the read): the fourth head keeps 25 of 68 study-register corrections against `tev1`'s 59, with a correction AUC of 0.903. **The rare-class stop triggers:** study-register corrections go to `ROADMAP.md` items 4 and 6 as a named condition, and item 1 closes on § Exit criterion as written. The test-2 head stays the deployment head.
- **2026-11-20, `ROADMAP.md` item 1 closes.** § Exit criterion holds as written. Part 1 is met in-process, with `JudgeInterface` unchanged. Part 2: p50 120.6 ms with the test-2 head. Part 3: on test 2, corrections 141 of 219 against `tev1`'s 82, and agreement 87.01% against the classifier's 80.64%. Part 4: 0 of 1,176 flips. The deployment head is the test-2 head (`28335696…`). Learn adopted scaffold 0.0.145 and the wave (`9e2522d`), and train did too (`dd301bd`), re-pinned to learn `9e2522d`. Study-register corrections are carried into `ROADMAP.md` items 4 and 6.
- **Next action:** accept this campaign per `.agents/orchestration.md` § Campaign and § Cleanup. Promote the settling probes into tests (latency into `tests/service`; the Chromium no-flip and the thread-program probes into an isolated browser project, which scaffold 0.0.144 offers). Carry the records to their root homes, run the sweep report and the debrief, and retire this folder on the user's go-ahead. Then open `ROADMAP.md` item 2 with its absorb and design rounds. Publishing waits for the user's word.

## Sequence

1. **U6, `@orkestrel/train`,** in its own repository (D2). Done (train `0546179`); claim 5 holds.
2. **U9, interop with other trainers** (claim 6). Done (`cc8a5f1`).
3. **U8, the guide,** under `documentation.md`, including the head file's format field by field. Done (`0b0533f`); train's guide is done too (train `c49ff16`).
4. **U10, learn performance,** each change bit-equal under `strict`. Done (`c6ed6f2`): the gate runs in the kernel, the dispatch is measured, and the BF16 view is in place.
   - Optional follow-up: normalize, rotation, and add in the kernel, worth up to about 15 ms per call.
5. **U11, train performance,** each change byte-equal on E1's head weights. Done (train `cb96126`): blocked sums, counted Adam loops, and the threads note.
   - Optional follow-up: interchange `computeGradient`'s loops so each step reads the column-major matrix once, byte-equal.
6. **U12, a caller-named thread program in learn.** Done (`4d2d4c0`); the isolated browser path is proved by `tmp/probes/thread-program`.
   - `ThreadHostInterface.start` takes the program to run.
   - `ThreadExecutor` passes learn's kernel program.
   - Both hosts wrap the program in their bootstrap.
   - Learn bumps its version, and its guide rows change.
7. **U13, train's fold scheduler,** in train's `src/core` over learn's hosts. Done (train `5a1b5a0`): identical heads at every worker count; on 15 workers, the binary fit takes 6.1 s against 19.0 s serial, and the 7-way 24.9 s against 108.9 s.
   - Folds and penalties fit one job per worker, assembled by job index, byte-identical.
   - Claim 5 is read at 1, 4, 8, and 15 workers.
8. **U14, learn's hosts: robustness and fleet alignment.** Done (`3987228`): a late worker fault surfaces as `THREAD` without crashing the process, host starts use `@orkestrel/timeout`, and `@orkestrel/abort` is dropped.
   - Keep a worker-error listener after a successful start in `NodeThreadHost`, and check `WebThreadHost` for the same gap. Record a late fault and surface it as `THREAD` at the next wait. Today a worker that throws after start raises an unhandled `error` in the parent.
   - Bound host starts and waits with `@orkestrel/timeout` in place of the hand-built `AbortSignal.timeout` and `linkSignal` combination.
9. **U15, train: agent's judgments as rows.** Done (train `3da2c28`); `timeout` had no deadline to replace in train.
   - Add a core helper that turns agent `Judgment` records for one question, from a conversation's `judgments` store or a `ConversationStoreInterface` snapshot, into `TrainerRow`s. That puts the training law in code: corrections recorded as judgments, trained offline as a batch.
10. **The consumer arm.** A memory-study arm in Agent, a planned unit in that repository (D4). Rehearsed (`ce7f40c`): it answers in-process with 0 faults, but the head collapses to `fact` on long briefings; the live run waits on the user's ruling on the domain shift.
11. **The fresh read.** The exit criterion's read, with the head's depth fixed before the run, on new ABCD and Taskmaster turns that the training rows never held, labelled through a Study bundle (D4). Done (`db68cad`, `2d429ad`), with the Chromium no-flip read beside it.
12. **Audit and verify.** One falsify round on the integrated result, then the tree-wide gates. The round ran (`3247300`), U16 and train's two fixes landed, and the re-audit closed it after one more repair (`d625452`).
