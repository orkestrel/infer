# learn: Qwen3.5's larger files (`ROADMAP.md` item 4, second chunk)

## Goal

`@orkestrel/learn` runs Qwen3.5's 2B and 4B text models from Ollama's `q4_K_M` files, as the first chunk runs 0.8B (`designs/qwen35.md`), in decisions and generation, with the 4-bit K formats read against Ollama on every matrix kind. `BF16` held resident and SmolLM2-360M-Instruct's compressed files move after completion (§ Deferred), since neither larger file needs the memory and the 360M files are wider coverage.

## Exit criterion

As `ROADMAP.md` item 4 states it: learn agrees with Ollama on the same files, and `@orkestrel/train` trains and reads a head on this base on both hosts, over rows no hosted model wrote or labelled. The judge's latency bar is item 5's. The decision-head reads wait for rows no hosted model wrote or labelled, after learn and train are complete. The agreement reads as `guides/learn.md` § Agreement with Ollama reads it: a dedicated CPU daemon, never port 11434, on a set sealed before learn answers it.

## Repositories

- **`@orkestrel/learn`:** this repository, private at `https://github.com/orkestrel/learn`, which the user pushes. Its lockfile resolves `@orkestrel/scaffold` from a local tarball, committed by the user (`7c74d6b`).
- **`@orkestrel/train`:** its own repository beside this one, private at `https://github.com/orkestrel/train`. It follows learn by a tarball pin, committed by the user (`f57ba70`).
- **`@orkestrel/agent`** (`https://github.com/orkestrel/agent`): the in-process consumer, coordinated with the agent session.
- **`@orkestrel/scaffold`** (`https://github.com/orkestrel/scaffold`): the canon.

## Governing skills

- `orkestrel-scout` governs the absorb round and each unit before its brief.
- `orkestrel-harden` governs each package unit.
- `orkestrel-dispatch` and `orkestrel-parallel` govern the lanes.
- `orkestrel-falsify` governs the audit.
- `orkestrel-debrief` governs the close.

## Carried from the first chunk

The first chunk's debrief (`.orkestrel/debrief.md`, D67–D97) carries these in. Each is small, and they may run as one unit ahead of the design round.

1. **The long `service` files** (D91, D97 T4): `compressed.test.ts` (about 19 minutes) and `recording.test.ts` (about 10) each share one setup per model. Split each model's block so one ticket reads one model within the five-minute bound learn gives its peers, or schedule the long tickets in the chunk's closing gate.
2. **Backbones loaded at collection** (D92, D97 T3): `async` describe bodies under `tests/service/` load their backbones at collection, so `-t` and a timing run load every model in the file. Load in `beforeAll`.
3. **One kernel integration reading** (D97 T1): `tests/src/server/kernels/integration.test.ts` and its browser twin repeat one reading; move its builder, taking a thread host factory, into `tests/setup.ts`.

## Open design questions

- **Which files:** `qwen3.5:2b-q4_K_M` and `qwen3.5:4b-q4_K_M`. The user's Ollama store holds the 4B tag and not the 2B tag (listed 2026-11-28), so the 2B download is the chunk's first network read.
- **Memory, answered:** neither file holds a `BF16` or `F16` matrix (`research/qwen.md` § 1, Published sizes: 2B `Q4_K` and `Q6_K`; 4B those and `Q8_0`), and with states and activations at a 2,048-token limit they take 38.5% and 77.0% of one 4 GiB memory (§ 6). The `F16` bytes are the vision tower's separate projector blob, which learn never opens. So `BF16` held resident is no longer this chunk's.
- **The 4-bit K formats on every matrix kind:** item 3 read `Q4_K` and `Q6_K` against Ollama only through SmolLM2's feed-forward down matrices. The 2B file alone holds both on every matrix kind; the 4B file adds 32 value heads over 16 key heads, a layout learn admits and no real file has read.
- **Set size (Fable, 2026-11-28):** one sealed set for both files, a single mixed stratum of about 40 scenarios (30 read, 10 in reserve) for one floor of 384 decisive positions, since the three sizes share one tokenizer and the 0.8B strata met their floors at about 27 scenarios each. About 34 minutes of Ollama time for 2B and 70 for 4B, scaled by parameter count from 21 s a trial and unmeasured: time one trial on each file before the seal.

## Sequence

The road from today to a finished, publishable pair that works well, in the ruled order (`tenets.md`, "The finished pair"). The user corrected the first version of this plan on 2026-11-28: "I think your estimates are way off, I want you to be more focused and provide more realistic estimates and making sure that we properly plan so we can get a works well first packages. I can understand the work in total taking a day or two but not each item." Remove an item's row when it closes.

**The measured pace.** The estimates are hours of running time, read from the commit times of the last two items:
- Item 3 ran from 06:52 to its close at 16:32 on 2026-11-22, about 10 hours, design and audit included.
- Item 4's first chunk, a new architecture, built from its accepted design (15:59 on 2026-11-25) to its sealed agreement (00:38) in about 9 hours, 1.8 of them Ollama's recording.
- Its audit, repair, and re-audit took about 4 more hours. Its close and debrief took 3, mostly waiting on the user's ruling and two long test files.

**How each item runs.**
- One brief per item, with its units joined and disjoint writers in parallel.
- One small sealed read against Ollama where the item claims agreement.
- Fable reviews the next item's short design beside the current item's build.
- Each item's independent audit (`tenets.md`, "Close each item with an independent audit") runs beside the next item's build, and its fixes land with that build.
- One debrief covers the whole run, beside the release.
- The ceremony that ran in series at item 4's first chunk now runs beside the build, so it adds little waiting.

| # | Item | Works well first | Hours | Riskiest step |
| --- | --- | --- | --- | --- |
| 1 | Learn item 4, the rest | § Carried from the first chunk as one unit. The 2B and 4B `q4_K_M` files against Ollama on one sealed set of about 30 prompts with 10 in reserve, for one floor of 384 decisive positions. Train re-pins. | 3 | Ollama's recording, about 34 minutes for 2B and 70 for 4B (Fable's scaling, unmeasured), run while the carried units are written |
| 2 | Learn item 5 | Server: a pool of backbones through `@orkestrel/pool`, and model files served by byte range. Browser: WGSL matrix kernels for the formats learn reads on both families, equal to the CPU path within a stated tolerance, the file cached through `@orkestrel/indexeddb`, progress through `@orkestrel/emitter`, and a real compressed file generating in Chromium. Together: a page loads the server's file and runs it, or hands the request to the server. The CPU speed against Ollama, the GPU against the CPU, and the 450 ms judge call are read and reported. Train item 1 closes. | 6 to 8 | Playwright's Chromium may get a software WebGPU adapter on this host: the GPU path is then proven correct, but its speed can't be read here |
| 3 | Train item 2 with learn item 6 | The sealed generated-record test, with the unadapted models read on it as the headroom reading. A TypeScript backward pass and LoRA adapters on SmolLM2-135M's projections, checked against finite differences, with checkpoints. The backward multiply in WebAssembly on workers. A fit that beats the unadapted model on the sealed test. The GGUF LoRA file, which learn and Ollama load. PEFT safetensors both ways, and merged weights as safetensors. Rows read from recorded conversations built from generated records. Qwen3.5 adapters on the layers after its last recurrent layer, a short run and a load proof. | 8 to 10 | Whether Ollama loads a LoRA file on the `qwen35` architecture |
| 4 | Train item 3 | The same fit in Chromium with WGSL backward multiplies, matching the server run on the tiny fixture within a stated tolerance | 2 to 3 | Rests on item 5's kernels |
| 5 | Learn item 7 | The thinking and tool-call chat formats against Ollama's renders. Image input as decoded pixels through the projector blob's vision encoder, agreeing with Ollama's reply to one image that needs no resize. | 5 to 7 | Matching Ollama's image preprocessing exactly |
| 6 | The release visit | The last audit and the run's one debrief, registry pins in both repositories, the fresh-clone release chain (D45), and the packed tarballs running a decision, a generation, and an adapter fit in a scratch consumer. Then the publication, with the user at the keyboard. | 2 to 3 | None known |

That is about 26 to 34 hours of running time: a day and a half to two days if the run lane is free around the clock, as it was for item 4's first chunk. Another session holding the lane, a long Ollama recording, or a wait on the user's word stretches it. The rows assume the user's answers in § Open decisions; `ROADMAP.md` changes with those answers.

## Open decisions

The user's, each with a recommendation:

1. **How item 6 closes.** The provenance ruling leaves no clean rows for the `tev1` comparison until after completion. Recommended: item 6 closes when learn and Ollama both load train's adapter and it beats the unadapted model on a sealed test of generated records; the `tev1` sentence moves after completion, where item 4 already places that read.
2. **Item 5's speed bars become readings.** `tenets.md` defers "speed bars, wider model coverage, and hardening … until every item is complete". Recommended: item 5 closes when each host works on its own and together, with each speed read and reported; the bars, the 450 ms bar among them, are held after completion.
3. **What else moves after completion:**
   - The multi-token-prediction head, which only makes generation faster.
   - Qwen3.5's backward pass through its recurrent layers. Its adapters train on the layers after the last recurrent layer until then.
   - Decoding image files, since learn takes decoded pixels.
   - Item 16, the template engine's move into `@orkestrel/template`; train calls learn's exported renderer.
   Recommended: all four.
4. **The held debrief rows (D1–D97).** Recommended: the scaffold session lands them while learn is stopped, so learn adopts them between items rather than at the release.

## Stops

| Seam | Stop | What reopens it |
| --- | --- | --- |
| Sealed digests | A moved sealed digest, Llama's or the hybrid's, stops the unit | None; the change is wrong |
| Template | The admitted feature list (`guides/learn.md` § Chat templates) | A file the campaign adopts uses a refused feature |
| Agreement | One repair round, then a design question | A planted control passes, or a stratum falls short of its decisive floor |
| Numerics | The quantized arm item 3 adopted (`guides/learn.md`) | A decisive disagreement, or one the TypeScript reference reproduces. A non-decisive margin is reported, never a stop (D62) |

The chunk's design round sets the claims, the release bar, and the other seams' stops.

## Deferred

Each item is owned by learn unless named.

| Item | Trigger |
| --- | --- |
| Subjective training's stages after the rules (`pick`, `fit`, `judge`, `prefer`), each leaving the sealed objective reading unchanged (`research/subjective.md`) | After learn and train are complete; `judge` and `prefer` on the user's word |
| The outside-data pipeline, FinQA first, with its provenance line, duplicate and overlap checks, and group folds (train's `ROADMAP.md`) | After learn and train are complete |
| Qwen3.5 from a Hugging Face checkpoint | The user's word after learn's completion (ruled 2026-11-25: "in the future we should look at supporting huggingface") |
| Matching Ollama's AVX2 `Q8_0` activation rounding, and the agreement reader's byte match of zero-byte special tokens (item 3's Numerics ruling) | A decisive disagreement, or Qwen3.5's files show item 3's near-tie pattern |
| `orkestrel-harden`'s release chain in a fresh clone and its `discovery.ts` completion audit (item 3, D45) | Learn's next release visit, or the first item that publishes |
| The isolated-page harness, carried from item 2 and never dispatched (D61) | Item 5's first browser unit |
| The headroom reading (`research/narrate.md`): given a generated record and its rules, does Qwen3.5-0.8B give reason's verdict, its values, and its cause, and state them with every value kept (the rewording lane kept 592 of 600), and with the form rules of `research/subjective.md` (the verdict first, no hedge, each value once, length against interpret's line) | Item 4's close; protocol first, about an hour |
| The generation adapter's task, objective alone (`tenets.md`): state and determine from a generated record, across domains with the general words and a glossary each, scored by reason's own answer (the verdict, each value, the cause), with whole domains held out of training so a template can't pass for the skill. It replaces rewording for its own sake. Generated rows as one arm of the sealed read, and a row `group` for folds (train) | Train item 2's design round |
| `score`, one forward returning each position's log-probability | Train item 2's held-out loss, or `ROADMAP.md` item 11's trigger |
| interpret's voices and its read-back function (interpret; its account of a result's evidence is built, 0.0.28) | Train item 2's rewording task needs the text |
| A row pinning whitespace before a U+001C-to-U+001F character at a content's trailing end in `QWEN35_CHAT_TEMPLATE`'s renders | Item 7's multi-turn template claim |
| `BF16` held resident and Ollama's `bf16` tags: no adopted file needs the memory (§ Open design questions) | After completion |
| SmolLM2-360M-Instruct's compressed files against Ollama: wider coverage | After completion |
| Item 5's candidates no bar needs: a per-device choice among a model's files and a compressed key-value cache; served-bytes compression stays decided by its 3% to 5% measurement on compressed files (`research/delivery.md`); the Cache API is measured only if IndexedDB fails on the real file | After completion |
| Item 3's kernel timings at 1 and 64 tokens and a speed gate per compressed file | After completion, unless chunk 2's CPU bar misses |

Item 3's and item 4's speed and browser deferrals sit on `ROADMAP.md` item 5, the latency bar among them; `guides/learn.md` § Deferred and limits holds the rest, each with its trigger.

## Practices

Learn's practices from items 2's, 3's, and 4's debriefs, under the user's ranking of the agent session's lane runs first, until scaffold carries them. Every brief restates the ones its unit meets, since children don't read this file (D60).
- **Sizing:** estimate in hours of running time from the commit times of the items before, never in days per chunk (the user, 2026-11-28); the remaining items together are about two days (§ Sequence). Each item works well first (`tenets.md`, "Works well first, limits later"): the smallest model and tiny fixtures for proofs, real files only where the exit criterion reads them, probes promoted rather than rebuilt, units joined where they only hand off, reviews running beside the next unit. A plan states its working window beside its estimate (D46), and a cut records each claim, bar, and skill step it drops in § Deferred with its trigger (D45), and each capability it drops goes to the user when the user's goal doesn't settle it (D86).
- **Briefs:** every brief starts from scaffold's brief template, names its role charter's path to read in full, and passes `brief.ts --check` before it launches (D43). Its Host and Tools rows name each daemon and port a command reaches, the solo rule with the peers to notify, and refuse network reads and page publication unless granted (D69, D82). A stop order, an added finding, a second pass, or a closure check goes as a numbered successor brief file or a fresh task, never a bare message, and a unit that has returned gets nothing sent (D51, D68).
- **Writes:** a unit writes a file only through the harness's file-edit tool or a command its brief names, never through a shell redirection, heredoc, `sed -i`, or inline interpreter; no `python`, `python3`, or `py`, not even `--version`; the checkout's `tmp/` is the only scratch folder, whatever folder the harness names (D40).
- **Guide rows:** a unit that adds or changes an export writes the guide's Surface rows in that unit, and its acceptance runs the guide check (D47). A guide figure comes from committed code over committed data, never from a unit's report (D85).
- **Sealed readings:** the conditions are committed before the unit starts, and the answers' digests before any score (D84). A committed fixture's generator is tracked in the same commit (D89).
- **Mutations:** a repair's mutation run fails at the repair's own assertion, read by line in the mutated log (D70). After every mutation ticket, prove the mutated files' digests and restore before any other ticket (D67).
- **Solo tickets:** while any session's solo ticket holds the lane, start nothing process-running; file reads and edits, read-only `git`, and the lane's status may run. A deterministic recording runs heavy, a timing solo (D49).
- **Beside a non-solo heavy ticket,** owned-file format, lint, and type checks, and an owned-file `oxfmt` write pass, run directly (the user's direction of 2026-11-22, "Formatting shouldn't take so long, run it"); tests still queue. Read the lane's status first.
- **Waiting:** run a lane ticket as a background command with a timeout that covers its queue and its cap, and wait for its notice; never sleep or poll.
- **Landing:** `main` takes a contract change only with every consumer it breaks. A unit whose change leaves a consumer failing commits on a worktree's branch; the branch folds by `cherry-pick --no-commit` when its format check, lint, type check, touched projects' tests, and guide check pass there, and a `verifier` reruns them on the fold in the main checkout before the Orchestrator commits it. A worktree's `node_modules` is a junction to the main checkout's, removed with `cmd //c rmdir`, never `rm -rf`; a unit that runs the browser project or a Study runs in the main checkout. The Orchestrator tags every commit a record cites, and the user deletes folded branches (D52, D53).
- **Reviews:** a falsify round on work two engines wrote gives each claim to a lane whose engine wrote none of it, holding both postures in turn (D42). A re-audit's repaired findings get a closure check by an agent that wrote none of the repairs, whatever their size (D50). A narrowed claim's row holds an input on which the false wording and the true one differ (D70). The Orchestrator's own runs are read by a `verifier` before they're accepted (D94).
- **Consultations:** per `tenets.md`, with each recommended change priced and tied to the exit criterion (D44).

## State

- **2026-11-26.**
  - **Item 4's first chunk closed** at `daeb23f` (tag `item-4-first-chunk-closed`): learn reads and runs Qwen3.5-0.8B's `q8_0` file, agrees with Ollama's next token at all 4,019 decisive positions of a sealed set, and generates through `createAgent`; train trains and reads a head on the hybrid base in Node and Chromium. Its closed plan and ledger are in git at that tag.
  - **Its debrief** is `.orkestrel/debrief.md` D67–D97: `DEBRIEF: OPEN`, its scaffold rows held with items 2's and 3's for the scaffold session, on the user's word.
  - **Learn stops here,** by the user's ruling of 2026-11-26: "Proceed as recommended so we can finish item 4 and then we stop there for now."
- **2026-11-28.** The user asked to "clean up and prepare for the next item, realign ourselves and the plan according to what we have accomplished so far". The first chunk's four leftover probe folders are gone, the oracle's scripts carried first (`2d6921a`). Fable's plan to completion (`cpl-fable`) landed first in days per chunk; the user corrected it the same day, and § Sequence now gives each item in hours from the measured pace, about two days in all. Four questions for the user are § Open decisions.
- **Next action:** none until the user's word. Then item 1 in § Sequence: one brief for § Carried from the first chunk, written while the 2B file downloads and one timed trial runs on each file before the seal.
