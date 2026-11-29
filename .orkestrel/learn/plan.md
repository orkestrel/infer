# learn and train to publication; step 1, finishing Qwen3.5 (`ROADMAP.md` items 4 and 7)

## Goal

`@orkestrel/learn` and `@orkestrel/train` reach a publishable pair that works well, in the five steps of § Sequence. The first step finishes Qwen3.5 on Ollama's files, as the first chunk runs 0.8B (`designs/qwen35.md`):
- the 4B `q4_K_M` file against Ollama, with the 4-bit K formats on every matrix kind;
- the thinking and tool-call chat formats;
- the multi-token-prediction head;
- image input through the vision tower.

## Exit criterion

The first step closes as `ROADMAP.md` items 4 and 7 state it. Learn agrees with Ollama on the same files, on images, and on generation. `@orkestrel/train` trains and reads a head on this base on both hosts, over rows no hosted model wrote or labelled. The decision-head reads, and the `tev1` comparison, wait for rows no hosted model wrote or labelled, after publication (the user, 2026-11-28). The agreement reads as `guides/learn.md` § Agreement with Ollama reads it: a dedicated CPU daemon, never port 11434, on a set sealed before learn answers it.

## Repositories

- **`@orkestrel/learn`:** this repository, private at `https://github.com/orkestrel/learn`; the Orchestrator may push `main` (the user, 2026-11-28). Its lockfile resolves `@orkestrel/scaffold` from a local tarball, committed by the user (`7c74d6b`).
- **`@orkestrel/train`:** its own repository beside this one, private at `https://github.com/orkestrel/train`; the Orchestrator may push `main` (the user, 2026-11-28). It follows learn by a tarball pin, committed by the user (`f57ba70`).
- **`@orkestrel/agent`** (`https://github.com/orkestrel/agent`): the in-process consumer, coordinated with the agent session.
- **`@orkestrel/scaffold`** (`https://github.com/orkestrel/scaffold`): the canon.

## Governing skills

- `orkestrel-scout` governs the absorb round and each unit before its brief.
- `orkestrel-harden` governs each package unit.
- `orkestrel-dispatch` and `orkestrel-parallel` govern the lanes.
- `orkestrel-falsify` governs the audit.
- `orkestrel-debrief` governs the close.

## Carried from the first chunk

The first chunk's debrief (`.orkestrel/debrief.md`, D67–D97) carries these in. Each is small, and they run as one unit ahead of step 1's design.

1. **The long `service` files** (D91, D97 T4): `compressed.test.ts` (about 19 minutes) and `recording.test.ts` (about 10) each share one setup per model. Split each model's block so one ticket reads one model within the five-minute bound learn gives its peers, or schedule the long tickets in the chunk's closing gate. *Ruled (2026-11-28):* no single block fits five minutes (`s1-carry`: each compressed model's forced read alone takes 273 to 276 s, and recording's one model reads two full arms in 578 s), and a file split leaves a 10 s margin or changes an assertion. So the two files run once in each step's closing gate as long tickets, cleared with the peer sessions first. Committed rows for them come only if a step's design needs the time back.
2. **Backbones loaded at collection** (D92, D97 T3): `async` describe bodies under `tests/service/` load their backbones at collection, so `-t` and a timing run load every model in the file. Load in `beforeAll`. *Done (`s1-carry`, 2026-11-28):* `backbone`, `import`, `judge`, `tokenizer`, `generation`, and `provider` load in `beforeAll`, and each model's `-t` ticket ran under five minutes (the 135M judge in 24 s, against 184 s for the whole file before).
3. **One kernel integration reading** (D97 T1): `tests/src/server/kernels/integration.test.ts` and its browser twin repeat one reading; move its builder, taking a thread host factory, into `tests/setup.ts`. *Done (`s1-carry`, 2026-11-28):* `buildDeltaReadings` and `buildAddressReadings` in `tests/setup.ts` take the host's `ThreadHostFunction`, and a mutation of both reddened each twin at its own assertions.
4. **The fixed absence wait** (the scaffold session's absence-proof rule, 2026-11-28): `tests/studies/daemon.test.ts`'s aborted-signal case waits a fixed 2,500 ms before asserting its marker absent. Record the stopped child's pid, wait by convergence until that process has ended, then assert. It lands in step 1's next unit that touches `tests/studies/`, after `s1-carry`. *Done (`s1-daemon`, 2026-11-28):* the case reads the stopped child's pid from Node's `child_process` diagnostics channel and waits until that process is gone, since under load the stop can end the child before it writes its own pid; a stop mutated to kill nothing fails the case at its marker assertion.
5. **Fleet name collisions** (the user, 2026-11-29: "make sure we make those name changes in the packages"). `scaffold surface ../learn ../train` reported:
   - one collision at `error`: `computeSigmoid`, exported by learn and by train. The contracts differ: learn's is `1 / (1 + e^-x)`, through `exponentiate` when strict, and train's is overflow-safe, `e^x / (1 + e^x)` below 0, so they differ in the last bits for negative inputs. Ruled (2026-11-29, by scaffold's `names.md` § Fleet name ownership, one name, one contract): train renames its own to `computeLogistic`, which no fleet package exports, in `s1-train`. Neither package's digests move;
   - train's `TrainerInterface`, six advisories by its `{ execute() }` shape, on scaffold's ROADMAP 190. Ruled by scaffold on 2026-11-29 (`38202a940`): it keeps its name and shape, since the advisories match shape alone and the contracts differ;
   - eight learn names that resemble others, advisories alone: no change. Learn's `Learn*` names rename with the package to `@orkestrel/infer` in step 5.
   
   No other rename list exists in scaffold's transfers, its collision record, or its ROADMAP (the scaffold session, 2026-11-29), nor in learn's or train's records. Learn's two interned classes on scaffold's ROADMAP 198 were barrelled on 2026-11-20. Step 5 reruns `scaffold surface` in both repositories, with no collision as its bar.

## Open design questions

- **Which file, answered:** `qwen3.5:4b-q4_K_M`, one file by the user's direction of 2026-11-28 ("Why are we testing both 2b and 4b? I would rather just one or the other, not both"), and the 4B file by the user's answer the same day.
  - It reads 32 value heads over 16 key heads, a layout learn admits and no real file has read.
  - It takes 77.0% of one 4 GiB memory with states and activations at a 2,048-token limit (`research/qwen.md` § 6), so it tests the memory bound.
  - It is already in the user's Ollama store (listed 2026-11-28).
  - The 2B file adds only `Q4_K` on `ssm_alpha` and `ssm_beta` (`research/qwen.md` § 3, Formats across the layers), which tiny files cover.
- **Memory, answered:** neither larger file holds a `BF16` or `F16` matrix (`research/qwen.md` § 1, Published sizes). The `F16` bytes are the vision tower's separate projector blob, which step 1 now opens for images.
- **Set size (Fable, 2026-11-28):** a single mixed stratum of about 40 scenarios (30 read, 10 in reserve) for one floor of 384 decisive positions, since the sizes share one tokenizer and the 0.8B strata met their floors at about 27 scenarios each. That's about 70 minutes of Ollama time for 4B, scaled by parameter count from 21 s a trial and unmeasured, so time one trial before the seal.
- **The vision tower:** the projector blob's encoder, Ollama's image preparation, and decoding PNG and JPEG files in learn, which moves to its own `@orkestrel` package when a second package needs it, as items 13 and 18 move theirs. No `@orkestrel` package decodes images today.
- **The multi-token-prediction head:** Ollama's `*-mtp-*` tags carry it (`research/qwen.md` § 1); its drafts are kept only where greedy generation would emit the same tokens.

## Sequence

The road from today to a finished, publishable pair that works well, in the ruled order (`tenets.md`, "The finished pair"). The user corrected the first version of this plan on 2026-11-28: "I think your estimates are way off, I want you to be more focused and provide more realistic estimates and making sure that we properly plan so we can get a works well first packages. I can understand the work in total taking a day or two but not each item."

Then, the same day, on what the second version moved after completion: "they are still important parts of the packages, I wouldn't want to publish without them, we just need to find proper ways to organize them into steps." The user's direction shapes the steps:
- One larger Qwen3.5 file, not two.
- Item 5's three parts built as "a single harness that runs them working together or independently as needed", run in sequence for every number.
- Fine-tuning split into a preparation step and a training step.
- Browser fine-tuning joined to the training step.
- Item 7 joined to the rest of the Qwen3.5 work.

Remove a step's row when it closes.

**The measured pace.** The estimates are hours of running time, read from the commit times of the last two items:
- Item 3 ran from 06:52 to its close at 16:32 on 2026-11-22, about 10 hours, design and audit included.
- Item 4's first chunk, a new architecture, built from its accepted design (15:59 on 2026-11-25) to its sealed agreement (00:38) in about 9 hours, 1.8 of them Ollama's recording.
- Its audit, repair, and re-audit took about 4 more hours. Its close and debrief took 3, mostly waiting on the user's ruling and two long test files.

**How each step runs.**
- One brief per step, with its units joined and disjoint writers in parallel.
- One small sealed read against Ollama where the step claims agreement.
- Fable reviews the next step's short design beside the current step's build.
- Each step's independent audit (`tenets.md`, "Close each item with an independent audit") runs beside the next step's build, and its fixes land with that build.
- One debrief covers the whole run, beside the release.

| # | Step | What it holds | Hours | Riskiest part |
| --- | --- | --- | --- | --- |
| 1 | Finish Qwen3.5 (learn items 4 and 7) | `designs/qwen35-finish.md`, with Fable's 18 changes: the 4B file against Ollama; tiny files for the K formats it lacks; the thinking and tool-call formats as Ollama renders and parses them; image input from PNG and JPEG files, the encoder in its own memory; the draft block with its rollback; the presence penalty; both hosts on tiny files. Train re-pins. | 8 to 9.5 | JPEG fixtures, and matching Ollama's image preparation exactly |
| 2 | Both hosts at full strength, one harness (learn item 5, train item 1) | One harness runs a model on the server, in a page, or both, each alone or together, and takes every number in one pass in sequence. It covers a pool of backbones through `@orkestrel/pool`, files served by byte range, and WGSL kernels for every format learn reads on both families. It also covers `BF16` held resident, the file cached through `@orkestrel/indexeddb`, progress through `@orkestrel/emitter`, and the hand-off between page and server. The bars close it: the CPU within about 3× of Ollama, the GPU faster than the CPU, and the 450 ms judge call. Item 3's speed deferrals and item 5's four candidates are decided in the same pass. A missed bar gets one tuning unit (item 9 among it), then the user. | 8 to 10 | Playwright's Chromium may get a software WebGPU adapter on this host, so the GPU bar couldn't be read here |
| 3 | Prepare fine-tuning (train item 2's pieces, learn item 6's loader, item 16) | Learn's template engine moved into `@orkestrel/template`, which learn and train render through. The generated-record sets, sealed, with the untrained models read on them as the headroom reading. Rows from recorded conversations, and a row `group` for folds. The adapter files: GGUF LoRA, PEFT safetensors both ways, merged weights as safetensors, and checkpoints. Learn loads adapters on both families. Ollama loads a hand-made adapter before any training. The three model-fixing pieces' first two (the user's word of 2026-11-29, from `research/editing.md`): the sets hold rows to count negative flips, answers right before a change and wrong after it; and a decision head's error traces to the input tokens that drove it, by gradient times input over the head's own readout, with no engine change. | 7 to 9.5 | Whether Ollama loads a LoRA file on the `qwen35` architecture |
| 4 | Fine-tune on both hosts, one harness (train items 2 and 3, learn item 6) | The backward pass through both families, Qwen3.5's recurrent layers included, checked against finite differences on tiny files. Its multiplies run in WebAssembly on server workers and in WGSL in the page. One training harness runs the same fit on the server, in the browser, or both, resuming from checkpoints. Decision and generation adapters on SmolLM2-135M and Qwen3.5-0.8B must beat the untrained models on the sealed sets, load in learn and Ollama, and round-trip through PEFT. The browser run must match the server run within a stated tolerance. The third piece: a decision error is fixed by refitting its head on rows that hold it, and every sealed read before and after a fit reports its negative flips beside its gain. Two pieces from `research/retraining.md` (the user, 2026-11-29): the strength a fitted adapter is applied at is chosen on a held fold, and the reads count the answers that change between a model's full and compressed files. **Section retraining** (the user, 2026-11-29: "retrain as in parts or sections of it … instead of just adding on top", and "proceed as recommended"): train chooses an adapter on top or the full-rank weights of chosen sections, whole blocks or chosen matrices in them, with the rest frozen. That is surgical fine-tuning (Lee and others, 2023), with LISA's rotating layers (Pan and others, 2024) as the memory-light form. It trains SmolLM2-135M first, then Qwen3.5-0.8B a block at a time, about half a gigabyte a block. The tracing pieces choose the sections, and both methods read side by side on one sealed set with their negative flips. The result is a new model file, or a patch of the retrained sections alone, and the base file stays untouched. | 16.5 to 23 | The backward pass through the recurrent layers |
| 5 | Release | The last audit and the run's one debrief. Right before publication, `@orkestrel/learn` is renamed `@orkestrel/infer`, with train's dependency and every name that carries the package's name (the user's ruling of 2026-11-25, "When we complete our work on learn", restated on 2026-11-29: the rename waits "until right before we publish"). Registry pins in both repositories, with `@orkestrel/template` published first. The fresh-clone release chain (D45), and the packed tarballs running a decision, a generation, and an adapter fit in a scratch consumer. Then the publication, with the user at the keyboard. | 2 to 3 | None known |

That was about 31 to 41 hours of running time as first planned. Steps 2 and 3 touch different code: step 2 learn's hosts and kernels, step 3 train, `@orkestrel/template`, and learn's adapter loader. Their writing overlaps, and only their timed runs queue. That brings the run to about 28 to 36 hours: a day and a half to two days if the run lane is free around the clock, as it was for item 4's first chunk. Another session holding the lane, a long Ollama recording, or a wait on the user's word stretches it. `ROADMAP.md`'s order and closes changed to match on the user's confirmation.

**Re-estimated on 2026-11-29.** Step 1 ran about a third over its 8 to 9.5 hours, for the 2 GiB loader nobody planned, larger sealed sets, and a slow vision encoder in the readings. Steps 3 and 4 gained the three model-fixing pieces, about 2.5 to 4 hours. So steps 2 to 5 are about 33 to 42 hours of running time, about two to three days around the clock.

## Decisions

The user ruled each of these on 2026-11-28, the last three by "Sounds good, proceed as recommended":

- **Item 6's close:** learn and Ollama both load train's adapter, and it beats the untrained model on a sealed test of generated records.
- **The held debrief rows (D1–D97):** the scaffold session lands them while learn works, and learn adopts them between steps. No scaffold session was running that day, so the rows wait in `.orkestrel/debrief.md` for one.
- **The larger Qwen3.5 file:** 4B (§ Open design questions).
- **SmolLM2-360M-Instruct's compressed files:** dropped as redundant. SmolLM2-135M's three files already read every compressed format on the Llama family.
- **The JPEG fixtures:** downloaded public test images, each with its source, licence, and digest, by the user's ruling: "Download a few public test images, I don't want another npm package for something like that". No JPEG encoder: learn reads images and writes only PNG, for the pixel round trip.
- **Who may propose weight edits** (the user, 2026-11-29: "Agreed, for now, although I think it could be where a consumer that receives the model and wants it to improve it's copy then that should be fine but it wouldn't really be something to be applied to the base copy"): every edit to a base or an adapter learn and train ship comes from local means alone, by train's own training, a program search, or a model on this host. A consumer may let any model improve its own copy, which is never applied to the base copy. Hosted agents writing the packages' code sits outside the provenance ruling (`research/retraining.md` § 4); the user didn't object.
- **The comparison with `tev1`** (Agent's fast judge model) on the memory study's formal-record corrections: after publication, with item 4's other decision-head read. The provenance ruling needs real records no hosted model labelled.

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
| Image generation, a separate model family (`ROADMAP.md` item 19) | The user's word, after learn and train are published |
| Mixture-of-experts models (learn `ROADMAP.md` item 21, train item 13), first `granite3.1-moe:1b-instruct-q4_K_M` | After learn and train are published (the user, 2026-11-29) |
| e-means, a faster k-means (`research/clustering-moe.md`; about 3 hours), owned by train | A planned task groups at least 100,000 vectors |
| A report of what changed between two weight files, with a test of whether any weight measure predicts errors (train `ROADMAP.md` item 11) | A fit, a merge, or an edit writes weights its sealed read rejects |
| Merging adapters (train `ROADMAP.md` item 12) | One adapter file must serve separate domains |
| A checked self-correction loop: the model answers, `@orkestrel/reason` judges, train refits from the original model, and a fresh sealed set accepts or discards the fit (`research/editing.md`; 3 to 5 hours a round) | After learn and train are published |
| Tracing a generated-text error to a layer and position (learn `ROADMAP.md` item 20), and editing weights directly as an adapter (train `ROADMAP.md` item 9) | A sealed read isolates an error class an adapter fit does not fix, or, for the edit, a repeating output loop |
| Qwen3.5 from a Hugging Face checkpoint | The user's word after learn's completion (ruled 2026-11-25: "in the future we should look at supporting huggingface") |
| Matching Ollama's AVX2 `Q8_0` activation rounding, and the agreement reader's byte match of zero-byte special tokens (item 3's Numerics ruling) | A decisive disagreement, or Qwen3.5's files show item 3's near-tie pattern |
| `orkestrel-harden`'s release chain in a fresh clone and its `discovery.ts` completion audit (item 3, D45) | Learn's next release visit, or the first item that publishes |
| The isolated-page harness, carried from item 2 and never dispatched (D61) | Item 5's first browser unit |
| The headroom reading (`research/narrate.md`): given a generated record and its rules, does Qwen3.5-0.8B give reason's verdict, its values, and its cause, and state them with every value kept (the rewording lane kept 592 of 600), and with the form rules of `research/subjective.md` (the verdict first, no hedge, each value once, length against interpret's line) | Step 3 of § Sequence, on its sealed generated-record sets; protocol first, about an hour |
| The generation adapter's task, objective alone (`tenets.md`): state and determine from a generated record, across domains with the general words and a glossary each, scored by reason's own answer (the verdict, each value, the cause), with whole domains held out of training so a template can't pass for the skill. It replaces rewording for its own sake. Generated rows as one arm of the sealed read, and a row `group` for folds (train) | Train item 2's design round |
| `score`, one forward returning each position's log-probability | Train item 2's held-out loss, or `ROADMAP.md` item 11's trigger |
| interpret's voices and its read-back function (interpret; its account of a result's evidence is built, 0.0.28) | Train item 2's rewording task needs the text |
| A row pinning whitespace before a U+001C-to-U+001F character at a content's trailing end in `QWEN35_CHAT_TEMPLATE`'s renders | Item 7's multi-turn template claim |
| SmolLM2-360M-Instruct's compressed files against Ollama, dropped as redundant (the user, 2026-11-28) | A defect only a wider row shows |
| Learn's tests conformed to scaffold's `policy/no-malformed-title`: 53 refused titles in 16 files, the vendored `tests/policy.test.ts` among them, which the bump replaces (the scaffold session's count, 2026-11-28). The `vitest/*` rules' counts (the scaffold session, 2026-11-28): `require-top-level-describe` 3 in 2 files and `require-hook` 3 in 3 files, the other five 0, so about 59 enforced hits in all. `no-conditional-in-test` would hit 940 times in 40 files, mostly the narrowing guards `AGENTS.md` requires, and is undecided in a Fable consultation. A rule refusing module-scope loads is being designed; until it lands, model loads stay in `beforeAll`. Scaffold's patterns: a loop around one `it` becomes `it.for(LIST)`, a loop around several becomes `describe.for(LIST)`, an id prefix is dropped, and `does not …` is recast as the outcome | The scaffold release that carries the rules, when the user bumps learn: one unit |

Item 3's and item 4's speed and browser deferrals sit on `ROADMAP.md` item 5, the latency bar among them; `guides/learn.md` § Deferred and limits holds the rest, each with its trigger.

## Practices

Learn's practices from items 2's, 3's, and 4's debriefs, under the user's ranking of the agent session's lane runs first, until scaffold carries them. Every brief restates the ones its unit meets, since children don't read this file (D60).
- **Sizing:** estimate in hours of running time from the commit times of the items before, never in days per chunk (the user, 2026-11-28); the remaining items together are about two days (§ Sequence). Each item works well first (`tenets.md`, "Works well first, limits later"): the smallest model and tiny fixtures for proofs, real files only where the exit criterion reads them, probes promoted rather than rebuilt, units joined where they only hand off, reviews running beside the next unit. A plan states its working window beside its estimate (D46), and a cut records each claim, bar, and skill step it drops in § Deferred with its trigger (D45), and each capability it drops goes to the user when the user's goal doesn't settle it (D86).
- **Briefs:** every brief starts from scaffold's brief template, names its role charter's path to read in full, and passes `brief.ts --check` before it launches (D43). A child task's charter is named in its relative form, scaffold's `.claude/agents/<role>.md`, which the check reads under `## Role and engine` (scaffold, 2026-11-29). Its Host and Tools rows name each daemon and port a command reaches, the solo rule with the peers to notify, and refuse network reads and page publication unless granted (D69, D82). A stop order, an added finding, a second pass, or a closure check goes as a numbered successor brief file or a fresh task, never a bare message, and a unit that has returned gets nothing sent (D51, D68).
- **Writes:** a unit writes a file only through the harness's file-edit tool or a command its brief names, never through a shell redirection, heredoc, `sed -i`, or inline interpreter; no `python`, `python3`, or `py`, not even `--version`; the checkout's `tmp/` is the only scratch folder, whatever folder the harness names (D40).
- **Guide rows:** a unit that adds or changes an export writes the guide's Surface rows in that unit, and its acceptance runs the guide check (D47). A guide figure comes from committed code over committed data, never from a unit's report (D85).
- **Sealed readings:** the conditions are committed before the unit starts, and the answers' digests before any score (D84). A committed fixture's generator is tracked in the same commit (D89).
- **Mutations:** a repair's mutation run fails at the repair's own assertion, read by line in the mutated log (D70). After every mutation ticket, prove the mutated files' digests and restore before any other ticket (D67). `mutate.ts` restores by writing back the bytes it saved, which wipes another writer's concurrent edit, so a shared kind file's mutation runs on a copy of the tree or in the Orchestrator's hands while no writer holds the file (`tmp/units/s1-build-common-2.md`, 2026-11-28; scaffold carries the fix as `fd251afb1`). A unit's hunks of a shared kind file land by `git apply --cached` of those hunks alone.
- **Solo tickets:** while any session's solo ticket holds the lane, start nothing process-running; file reads and edits, read-only `git`, and the lane's status may run. A deterministic recording runs heavy, a timing solo (D49).
- **Beside a non-solo heavy ticket,** owned-file format, lint, and type checks, and an owned-file `oxfmt` write pass, run directly (the user's direction of 2026-11-22, "Formatting shouldn't take so long, run it"); tests still queue. Read the lane's status first.
- **Test titles and shape** (the scaffold session, at the user's direction, 2026-11-28): new tests follow the grammar of scaffold's coming `policy/no-malformed-title` and `vitest/*` rules, at `error` from the release after scaffold `1bb186a8c`.
  - A `describe` names the subject by its export, or `name()` for a member.
  - Each title is a present-tense verb phrase completing "SUBJECT TITLE", outcome first: `refuses a reason after abort`.
  - No `should`, `when`, `if`, `given`, or `after` opener, id prefix, bare method name, `handles`, `does`, or `works`, and no template-literal title outside `.each`.
  - Lowercase titles, one top-level `describe`, shallow nesting, an assertion in every case, and no conditional in a test.
  - No work at collection.
  - A wait converges, never a fixed delay.
- **Waiting:** run a lane ticket as a background command with a timeout that covers its queue and its cap, and wait for its notice; never sleep or poll. The five-minute limit is the ticket's `--cap`; the background command's own timeout is 1,800,000 ms, since the queue can hold it longer than its cap. A brief says the two apart: `s1-pen-run`'s first run, 2026-11-29, read "under five minutes" as its wait, and was killed in the queue.
- **Printed readings:** a test run whose printed readings a report needs passes `--reporter=verbose`, since Vitest hides a passing test's console output when it detects an agent's session (`s1-agree4b`, brief 4, 2026-11-29).
- **Landing:** `main` takes a contract change only with every consumer it breaks. A unit whose change leaves a consumer failing commits on a worktree's branch; the branch folds by `cherry-pick --no-commit` when its format check, lint, type check, touched projects' tests, and guide check pass there, and a `verifier` reruns them on the fold in the main checkout before the Orchestrator commits it. A worktree's `node_modules` is a junction to the main checkout's, removed with `cmd //c rmdir`, never `rm -rf`; a unit that runs the browser project or a Study runs in the main checkout. The Orchestrator tags every commit a record cites, and the user deletes folded branches (D52, D53).
- **Reviews:** a falsify round on work two engines wrote gives each claim to a lane whose engine wrote none of it, holding both postures in turn (D42). A re-audit's repaired findings get a closure check by an agent that wrote none of the repairs, whatever their size (D50). A narrowed claim's row holds an input on which the false wording and the true one differ (D70). The Orchestrator's own runs are read by a `verifier` before they're accepted (D94).
- **Consultations:** per `tenets.md`, with each recommended change priced and tied to the exit criterion (D44).

## State

- **2026-11-26.**
  - **Item 4's first chunk closed** at `daeb23f` (tag `item-4-first-chunk-closed`): learn reads and runs Qwen3.5-0.8B's `q8_0` file, agrees with Ollama's next token at all 4,019 decisive positions of a sealed set, and generates through `createAgent`; train trains and reads a head on the hybrid base in Node and Chromium. Its closed plan and ledger are in git at that tag.
  - **Its debrief** is `.orkestrel/debrief.md` D67–D97: `DEBRIEF: OPEN`, its scaffold rows held with items 2's and 3's for the scaffold session, on the user's word.
  - **Learn stops here,** by the user's ruling of 2026-11-26: "Proceed as recommended so we can finish item 4 and then we stop there for now."
- **2026-11-28.** The user asked to "clean up and prepare for the next item, realign ourselves and the plan according to what we have accomplished so far". The first chunk's four leftover probe folders are gone, the oracle's scripts carried first (`2d6921a`). Fable's plan to completion (`cpl-fable`) landed first in days per chunk; the user corrected it the same day, and § Sequence now gives each item in hours from the measured pace, about two days in all. Four questions for the user are § Decisions.
- **2026-11-28, later.** The user kept every piece the second version moved after completion ("I wouldn't want to publish without them") and reorganized the run. § Sequence is now five steps: finish Qwen3.5, both hosts in one harness, prepare fine-tuning, fine-tune on both hosts in one harness, and the release. That is about 28 to 36 hours of running time. Three questions are § Decisions.
- **2026-11-28, the go.** The user: "Sounds good, proceed as recommended, make sure to update `.orkestrel` accordingly so all is documented and properly aligned and let's get to work. Also, both learn and train have been published to GitHub so feel free to push to main." `ROADMAP.md` in both repositories, `guides/learn.md` § Deferred and limits, and `tenets.md` now match § Sequence and § Decisions.
- **Batch A landed** as `86e08a8` (2026-11-29), on the verifier `s1-land`'s receipts: six deferred mutations held, and every gate green after the Orchestrator's format pass, barrel names, and U+FFFD fix. **Batch A, landing together** (the Orchestrator's ruling, 2026-11-28). Every step 1 build unit lands in it: `s1-large`, `s1-backbone`, `s1-formats`, `s1-png`, `s1-encoder`, `s1-jpeg` with its brief 2, `s1-draft`, and `s1-imagechat`, since a landing while any writer is mid-edit in a shared kind file would sweep its partial work. They write one tree's shared kind files at once (`src/core/helpers.ts` held 619 pending hunks), so no unit's hunks can be split out safely.
  - They land as one commit once all five report, after a `verifier` runs the gates on the combined tree: format, lint, `check`, `test:src`, `test:guides`, and `test:policy`.
  - The commit message records each unit's evidence apart.
  - The deferred mutations of shared files run then, while no writer holds them: `s1-large`'s `tmp/probes/s1-large/round.md` and `s1-png`'s `tmp/probes/s1-png/average.md`, the second failing each decode case that uses the average filter at its samples assertion; and `s1-encoder`'s `tmp/probes/s1-encoder/mutation.md`, which swaps the vision rotary's row and column axes so the reference cases in `tests/src/core/encoders/Encoder.test.ts` fail.
  - `s1-png` is accepted on its report. It refuses every truncated deflate stream, where `stb_image` reads a few as zeros, which is recorded as a limit on malformed files. One read-only `node -e` check ran against the tools rule, as its report records.
  - `s1-backbone` is accepted on its report. Its first eight lane tickets saved their output through shell redirection, under `tmp/`, against the tools rule. `guides/learn.md:393-397` (a Qwen3.5 backbone runs cold off an extension) goes to `s1-guide`. The guide rows it added need the landing's format pass.
  - `s1-formats` is accepted on its report, its key-order mutation `tmp/probes/s1-formats/keyorder.md` deferred to the landing. Ticket 1 redirected its output and one empty heredoc ran, against the tools rule. Its guide pass realigned shared tables. Nine guide lines it made false go to `s1-guide`: `guides/learn.md:300-301`, `316-318`, `322`, `1016-1017`, `1024`, `1074-1075`, `1080-1082`, `2065`, and `2067`.
  - `s1-jpeg` is accepted on its report, its IDCT rounding mutation `tmp/probes/s1-jpeg/mutation.md` deferred to the landing. `stb_image` skips the last blocks of some progressive scans once it has read ahead into the next marker (`stb_image.h:3084-3095`), so 9 of 10 progressive fixtures differ from their baseline twins by 116 to 2,259 pixels. Learn keeps the skip to match `stb_image`, and the PNG round trip through Ollama confirms it. Its fixtures are named by what they hold, since Go's names didn't match their contents. Its fetch script is tracked in `research/jpeg-fixtures/`. It wrote scratch copies from the shell with `cp`, `mkdir`, and `rm`, against the tools rule.
  - **Four components (the Orchestrator's ruling, 2026-11-29):** `stb_image` accepts CMYK and YCCK, so learn decodes them rather than refusing them. The user publishes nothing with a gap Ollama's decoder lacks. `s1-jpeg`'s brief 2 lands with batch A.
  - `s1-imagechat` is accepted on its report. The encoder binds as an `encoder` option beside `backbone`, and construction refuses a mismatched one. Ollama gives the first tag in the text the first image, whatever its number, and learn mirrors that. One listing command ran `python3 --version` and an empty `node -e ""`, against `tenets.md`'s "No Python anywhere" and the tools rule; neither wrote anything. Six guide lines it found go to `s1-guide`. `decodeImage`'s JPEG branch goes to `s1-jpeg`'s brief 2 (`tmp/units/s1-build-common-4.md`).
  - `s1-draft` is accepted on its report, with its mutation run on `Backbone.test.ts`'s equality case (line 1383).
    - **Its interface:** `DrafterInterface` gained a `base` digest, so `generate` refuses a drafter made for another model with `BINDING`. Its `propose` takes the whole sequence and its states, since a shared drafter reused stale cache rows.
    - **Outside its names:** one expression in `s1-formats`' `createScriptedBackbone`, which the widening broke.
    - **Rule slips:** one empty heredoc and three `node -e` runs, under `tmp/` or read-only.
    - **Guide lines** for `s1-guide`: `guides/learn.md:244` and `987-988`.
    - **The draft's speed (the Draft speed stop, design § 5):** on 0.8B in the fast mode it read slower on all three prompts. The likely costs: the prompt runs through `verify` 3 rows at a time so the drafter sees each position, and each draft step multiplies the full 248,320-token vocabulary. Claim 6's timing solo in `s1-readings` reads it, and a slower reading carries the speed to step 2's bars, before publication.
  - `s1-jpeg`'s brief 2 is accepted on its report, its mutation `tmp/probes/s1-jpeg/mutationFour.md` deferred to the landing.
    - **YCCK, and CMYK without an Adobe segment,** are proved by one byte of `cmyk.jpg` patched in memory with hand-worked values, since no public file holds them. That is a limit for `s1-guide`.
    - **The two Mozilla CMYK fixtures** were dropped by the Orchestrator, their licence unconfirmed (`research/jpeg-fixtures/regenerate.md`).
    - **For a later cleanup:** `createJPEGChat` nearly duplicates `s1-imagechat`'s `createImageChat`, for want of a limit parameter.
    - **Guide lines** for `s1-guide`: `guides/learn.md:1949`.
    - **Rule slip:** one read-only `node -e`.
  - `s1-encoder` is accepted on its report. One doc-comment edit to `src/core/types.ts` went through `node -e`, against the tools rule. Its numerics: the projector's `BF16` and `F16` matrices widen to F32, and dot products and attention run in double precision. llama.cpp rounds activations to `BF16` and attention keys and values to `F16`, so a disagreement on the sealed image set reopens both.
  - **Speed for step 2:** the 0.8B encoder takes 91 s for one 640 × 480 image in the fast mode, most of it attention in TypeScript on the calling thread. Step 2's harness reads the encoder's speed beside the text model's, and its kernels take the vision attention.
  - `s1-large` is accepted on its report. Its guide check could not run while the tree failed to compile in other units' files.
  - Lines it made false outside its files go to `s1-guide`: `guides/learn.md:32` (one request per read), `guides/learn.md:39` (every digest through `crypto.subtle`), and `src/core/factories.ts:241` (the `HOST` refusal holds below 2^31 bytes alone); and `LEARN_ERROR_CODES`, whose `FORMAT` now covers PNG bytes too (`s1-png`).
- **The step 1 sets' recording** (`s1-sets` brief 2, 2026-11-29) sealed all 244 rows. The images set read 640 decisive positions against its floor of 384, and every reply class met its floor but `thinking`, with 2 rows against 6. Qwen3.5-0.8B's thinking mostly runs past the rows' caps, so those rows took `cut-thinking`.
  - **Ruled, as the Agreement stop's one repair round** (the Orchestrator, 2026-11-29): a sealed supplement of `thinking` rows, with caps long enough for the thinking to close, is sealed before learn reads any reply. It sits beside the images set's JPEG supplement, which its sealed rubric names, as one unit after batch A lands.
  - **The incident:** one ticket failed to start when `src/core/backbones/Backbone.ts` was mid-edit, because the recorder imports `tests/setupStudy.ts`, which imports `@src/core`. No identity moved. A recorder runs only while no writer holds the source it imports.
- **Learn's 4B reading** (`s1-agree4b`, brief 2, 2026-11-29). 640 of 641 decisive positions agree, so the sealed bar (`STUDY_AGREEMENT_BAR`, 0.995, and `guides/learn.md` § Agreement with Ollama) is met. Claim 1's "100%" in `designs/qwen35-finish.md` misquoted that bar.
  - **The miss:** `qwen4b-012` at position 2, where Ollama picked a newline at a margin of 1.04 nats and learn picked Ollama's third choice, 1.13 nats lower. It is decisive, so the Numerics stop's trigger is met: the AVX2 `Q8_0` rounding look in § Deferred comes due.
  - **The control:** the planted fault (the exponent flip in `blk.0.ssm_beta.weight`'s scales, 2,560 bytes) moved no decisive position on the control subset, so a planted control passes: the Agreement stop. The one-position shift failed as it should (3.12%).
  - **Going to Fable,** with `s1-read`'s margin findings, before any repair round.
- **Fable's rulings on the five reading stops** (`s1-rule`, 2026-11-29). They are advice, and the Orchestrator rules by them.
  - **A, the 4B file:** the sealed bar passes claim 1, and the design's "100%" is corrected as a misquote, dated, for claim 1 alone; claim 5's is sealed in its own words. The test asserts the rubric's verdict and pins 640 of 641 with the miss named, and its commit says it changed after the result.
    - The Numerics trigger calls for a reading of `qwen4b-012`, positions 0 to 3, in both modes, before any capability. Its outcomes are fixed first: a near tie brings the item 3 rows of `guides/learn.md` § Deferred and limits due before publication, and a confident wrong pick in both modes brings the decoder row due and keeps claim 1 open.
    - The passing control gets one disclosed replacement, item 3's nibble swap for `q4_K_M` files, committed before it runs. The first control stays recorded as passed, and a second pass is a design question.
  - **B, renders:** claim 3 narrows by a request property, a tool holding its own `items`, with the reserve rows read, and the sealed rule stays reported as unmet on 3 of 48 rows. Whether the fleet's tool type gains the field is the user's decision; work proceeds on the narrowed claim.
  - **C, replies:** the `</think>` half is unread, not passed, and is labelled an observation. The supplement's sealed control, on rows with no tools, tests the thinking path. The Orchestrator's adaptation: the supplement was sealed (`2dcfcd4`) and recording before the ruling, so it is not amended. The replies set's two `thinking` rows are reported apart.
  - **D, the draft:** the sealed rule is unmet on its Ollama half (9 of 10, `main-4` at a 0.019 nat gap) and is recorded with no rescoring. The plan's near-tie rule makes it no stop. The draft changes no token (640 of 640).
  - **A2 read** (`s1-agree4b`, brief 3, 2026-11-29): confident wrong. At `qwen4b-012` position 2 both modes pick a space and backquote, Ollama's third choice, with learn's top two 3.956 nats apart in the strict mode and 1.918 in the fast one; positions 0, 1, and 3 agree in both. So `guides/learn.md`'s decoder row comes due, and claim 1 stays open until it reads.
    - **An observation, claiming no cause:** the two modes differ far more at the miss than elsewhere (Ollama's newline at -4.002 strict and -2.195 fast, against -0.834 in Ollama; off the miss, learn and Ollama agree within 0.072 nat).
    - The replacement control's identity and condition (`STUDY_QWEN4B_SWAP`) are committed with the corrected test, before the control runs.
    - **The replacement control failed as it must** (`s1-agree4b`, brief 4, 2026-11-29): with the nibble swap planted, learn agrees at 0 of 101 decisive positions of the control subset, against 101 of 101 clean; rows digest `7eb1c86bf6e1f851c88f40bff981e9f0931071c0b8dbd6e1e38364414bd7575a`, unpinned since the planted rows aren't saved. The corrected first suite passes: 640 of 641, the exponent flip at 101 of 101 recorded as passed, and the one-position shift at 20 of 641. Each suite's setup took 141 s and 165 s against its 280 s timeout.
  - **E, the penalty:** the sealed reading cannot fail, so a forced reading takes its place, with a control from Ollama's own output read before learn answers.
    - The Orchestrator's adaptation: its fresh rows go in a new sealed set, since the supplement is sealed.
    - A yield probe over the committed `penalty.json` comes first.
  - **E read** (`s1-pen`, 2026-11-29): the penalty changed Ollama's choice at 8 of 945 decisive positions in the replay (0.85%), and at 2 of 124 on two priced rows. The control from Ollama needs more than 0.5%, so the yield allows a set.
    - The set `presence` is sealed with 24 main, 12 reserve, and 2 open rows (`research/presence/`). Its rules are the forced reading at the bar and floor, the control from Ollama read and committed before learn answers, and the control under learn without the penalty.
    - Reserve rows join, in order, while the read rows fall short of the floor or the control from Ollama, both counted from Ollama alone. The rate's interval reaches under 0.5%, so the control can stop the reading before learn answers.
- **Claim 5's reading, fixed before learn answers** (the Orchestrator, 2026-11-29, `s1-image-read`, brief 1):
  - The read rows are each set's main rows and its swap controls; no reserve row joins, since both floors are met from Ollama's output (640 and 547 decisive positions against 384).
  - Forced rows run in the strict mode, as the agreement readings do; generation rows run `createAgent` with default options, as `rule-generation` says.
  - **The pixel oracle's condition:** Ollama, sent each read raw row's request with the original image replaced by learn's PNG of its decoded and resized pixels, gives the same `prompt_eval_count`, tokens, and log-probabilities, entry for entry, as its recorded reply to the original. Its control: a copy with one pixel changed by one level differs in at least one log-probability. The method gate of `s1-decode-ref` read Ollama's CPU replies reproducing recorded log-probabilities exactly.
- **The `presence` set's recording** (`s1-pen`, brief 2, 2026-11-29): 38 of 38 sealed, `size_vram` 0, and the replay `tests/service/fixtures/presence.json` (SHA-256 `266852ce…81aa4`) proven equal to every result.
  - **Read from Ollama alone, before learn answers:** 1,470 decisive positions on the 24 main rows, past the floor of 384, and 1,445 of them unmoved by the penalty, 98.30%, under the bar. So the control from Ollama holds, and no reserve row joins.
  - **The Orchestrator's ruling, disclosed, made after the counts and before learn answers** (2026-11-29): one entry of `presence-012`, at position 65 (bytes `32,240,159,147,139`, a space and a clipboard emoji), stands for several tokens, and the sealed rubric states no reading of it. The row is read up to position 64, as learn's agreement readings stop at the first merged entry (`guides/learn.md` § Agreement with Ollama). All three readings counted hold the control: up to 64 (98.30%), the row dropped (98.26%), and the entry skipped (98.32%), so the choice moves no verdict. The rubric stays as sealed.
  - **For learn's reading:** cut a row at the first entry whose bytes map to no single id. `readStudyAgreementClean` cuts at the first entry whose bytes differ from its top alternative, which a penalized row's every moved position does, so it must not be reused here.
- **The supplement's recording** (`s1-sets`, brief 4, 2026-11-29): 61 of 61 sealed, no retry, `size_vram` 0. The JPEG floor is met, 547 decisive positions of 384. The `thinking` class reads 5 of its floor of 6 after every reserve row joined: the stratum's other 16 rows (10 main, 5 reserve, 1 open) ran to 2,048 tokens with their thinking open, against the 0.5 share two priced rows gave. The sealed `floors` rule stops the reading, and the one repair round is spent, so it went to Fable as a design question. (Corrected 2026-11-29 from "14", which Fable's ruling caught.)
- **Fable's ruling on the short class** (`s1-think-rule`, 2026-11-29; whole in `tmp/units/s1-think-rule-report.md`). Arm A: read the rows already recorded, with no fresh recording.
  - **The sealed law:** the stop holds as sealed and stops the `thinking` class alone. Its verdict is "the `thinking` class is short, 5 of 6, and its reading stopped", neither a pass nor a failure of learn; no rubric is edited and nothing rescored. The JPEG part still reads, under its own floor and refusal (`studies/addenda/rubric.json:36`, `:52-63`), as the replies set's same sentence was applied class by class.
  - **Claim 4** stays open today, does not narrow, and closes on arm A with its count stated. The successor reading uses the sealed `classify`, `parse`, and control sentences word for word, sets no floor, and reports its count beside the sealed 6. The control reads on the 3 closed supplement rows (`addenda-003`, `-012`, `-013`); the removal on `replies-033` and `-037` is an observation (ruling C2).
  - **Decided after the count, and said so** (2026-11-29): the reading runs with the class short. The replay's digest and the conditions are committed before any run parses a closed row.
  - **The outcomes, fixed before the run:**

    | Outcome | Reading | Consequence |
    | --- | --- | --- |
    | Closes | Learn's parse equals Ollama's on all 15 rows (the 13 supplement `parse` rows and the replies set's 2 closed rows), and the removal changes the parse on each of the 3 closed supplement rows | Claim 4 closes, stated as 5 closed-reasoning replies read against a sealed floor of 6 |
    | Miss on a closed row | Any of the 5 closed rows differs | Claim 4 stays open: read the row's input and output, repair the parser, run its mutation probe; the 5 rows are spent, so arm B comes due |
    | Miss on an unclosed row only | One of the 10 `cut-thinking` main rows differs | Repair and mutation probe; the re-read takes reserve rows `addenda-014` to `-018` |
    | Control passes | The removal leaves a closed supplement row's parse unchanged | No verdict; stop and report |
    | No reading | The replay's digest moves, or a class differs from `tmp/units/s1-addenda-13.jsonl` | Stop and report |

  - **Arm B, held:** a fresh pool of 64 single-answer questions at a 768-token cap, recorded on Ollama first and classed from its output, stopping at 6 closed rows or when the prompts are spent, due only on a miss on a closed row. A pool short of 6, or a second miss, goes to the user as a recorded limit.
  - **Refused:** narrowing claim 4 to leave out replies that reason and then answer (the user's call, and it drops the ordinary thinking reply), and lowering the sealed floor (the seal's digest case fails on that edit).
  - **The units:** `s1-think-read` (`builder`, 0.5 hours) writes the replay of the supplement's 13 `parse` rows, its pin, and the cases in `tests/service/replies.test.ts`, unrun; `s1-think-run` (`verifier`, 0.1 hours) runs the file once after the Orchestrator's commit and reports the outcome row.
  - **Claim 4 closes** (`s1-think-run`, 2026-11-29, on the reading committed unrun in `4c15d69`): outcome row Closes. 11 of 11 cases pass; learn's parse equals Ollama's on all 15 rows (5 closed, 10 unclosed), and removing `</think>` changes the parse on each of `addenda-003`, `-012`, and `-013`. The observation on `replies-033` and `-037` reads both changed too. Stated as: 5 closed-reasoning replies read against a sealed floor of 6. The run read a working tree whose only change to `tests/setupStudy.ts` was `s1-read`'s added lines, none in the thinking readers.
  - **An incident:** `s1-pen` wrote the `presence` set under `studies/` and its pins in `tests/setupStudy.ts` while the recording ran, against the recording brief's condition, because the Orchestrator's two briefs conflicted. Every trial's identities read one value, so no result moved. Two briefs that run together name one owner for a shared condition.
- **Fable's design of the decoder check** (`s1-decode-rule`, 2026-11-29; the consultation whole in `tmp/units/s1-decode-rule-report.md`). Its outcomes are fixed here, before any reading runs.
  - **The reference:** Ollama's `qwen3.5:4b-bf16` (model layer `bb5b8b130851…`, 8,666,611,968 bytes). The `4b-q8_0` file would test a decoder with itself. Hugging Face's weights need the Qwen3.5 import the user deferred.
  - **The gate, before any block is read:** every tensor name of the `q4_K_M` file is in the reference; each shared name holds the same dimensions; each of the 177 `F32` tensors equals the reference's within its rounding unit. A failure stops the reading with no verdict on the decoders. Whether Hugging Face's weights then serve is the user's question.
  - **The rule:** every element sits within half its sub-block's step of the reference, plus the reference's rounding unit. An end-level code may lie past its end. `Q8_0` adds about 0.06 of a step for its scale's rounding. Zero-step sub-blocks are counted apart and must decode to one constant.
  - **The kernel arm:** for one real row of each quantized tensor, the strict kernel's product equals the product over `widenTensor`'s decode of that row, with the kernel's own quantized activations.
  - **The control:** four faults planted in memory, each of which must fail in exactly its planted block or tensor: a `Q4_K` nibble swap, a `Q6_K` `ql` nibble swap, bit 14 of one `Q8_0` scale, and the exponent flip in `blk.0.ssm_beta.weight`.
  - **The rehearsal:** the same rule on SmolLM2-135M-Instruct's three compressed files against its own unquantized weights must read clean, with its planted faults failing. A failure there corrects the rule, never the decoders.
  - **The decoder outcomes:**

    | Outcome | Reading | Consequence |
    | --- | --- | --- |
    | No reading | The gate fails, or a planted fault goes unflagged | A design question |
    | Clean | The gate and control hold, and no element fails in either arm | The decoder row closes as read |
    | Fault | The gate and control hold, and whole sub-blocks fail | Each failing tensor is re-read with the reference's axes exchanged; a pass there is a layout difference, otherwise a decoder finding |
    | Neither | Scattered single failing elements, or anything else | Stop and report |

  - **The miss on Ollama's side:** Ollama is sent the sealed prompt with the recorded tokens before positions 0 to 3 of `qwen4b-012` as raw text, for one token with its log-probabilities, on both files. Learn can't load the reference: widened, it passes one 4 GiB memory.
    - **The method gate:** on the `q4_K_M` file it reproduces the recorded pick at all four positions within 0.072 nat, with `prompt_eval_count` equal to the prompt's count plus the position. The same request with the forced tokens shifted by one must fail it.
    - **Turns:** at position 2 the reference picks another token, or its top two sit under 1.0 nat apart, or its newline lies at least 1.0 nat from the `q4_K_M` reading.
    - **Holds:** the same pick at least 1.0 nat clear, within 1.0 nat of the `q4_K_M` reading.
  - **Claim 1's consequence:**

    | Decoders | Miss | Claim 1 | `guides/learn.md:1054-1065` |
    | --- | --- | --- | --- |
    | No reading | any | Stays open | Not due yet |
    | Fault | any | Stays open until the repair, its mutation probe, a re-read of the miss in both modes, and the set's reserve rows | Not due if the miss then agrees |
    | Clean | Turns | Closes at the bar, 640 of 641, with the miss named and classed | Due before publication, in step 2 beside the kernel work |
    | Clean | Holds | Stays open for one locating unit of at most 2 hours | Due at once, in its narrowest form: the miss position alone |

    The locating unit finds the first block where learn's two modes part at position 2 by more than at position 3, and reads that one multiply against double-precision arithmetic. With no cause named inside its bound, claim 1 closes at the bar, the miss is recorded as an open decisive disagreement, and the rows carry to step 2, before publication.
  - **`s1-decode-ref` read** (2026-11-29; `research/qwen4b-decode/`): the reference's digest equals the manifest's; the gate holds, with its three controls failing as they must; the method gate reproduces Ollama's recorded picks exactly, and its shifted control fails. On the reference, Ollama picks a space and backquote at position 2, the token learn picks in both modes, with its top two 0.735 nat apart: **Turns**. Claim 1 now waits on the decoder outcome alone; Clean closes it at the bar.
    - **A defect in tracked study code:** Node 22's `openAsBlob` reports a file past 4 GiB as its size modulo 2^32, so `StudyGenerationDaemon.prepare` (`studies/generation/daemons/StudyGenerationDaemon.ts`) can't upload one, against its remark that a file past 2 GiB loads; `research/qwen4b-agreement/prepare.test.ts` uses the same call. The probe streamed the file as the upload's body instead. The Orchestrator's ruling: the repair lands before step 1 closes, by that streaming upload and a test that reads the reported size, with the remark corrected.
  - **`s1-decode-read`, brief 1, rehearsed** (2026-11-29; `research/qwen4b-decode/rule/`): the rule reads SmolLM2-135M-Instruct's three compressed files clean, and each planted fault fails in its planted block alone, at 26 to 226 times its bound. The 4B read is priced at about 302 s in two tickets.
    - **The rule's final form, committed here before the 4B read:** an element passes when its gap to the reference is at most half its step, plus `max(step × share, floor)`, plus the reference's rounding unit, plus `2^-23 × |shift|`, or by the end case (the code an end code, the reference past that level outward, and the decoded value that level rounded to single precision). Share and floor are 0 for `Q4_K` and `Q6_K`, `255/4094` and `255 × 2^-26` for `Q8_0`, and `33/4094` and `33 × 2^-26` for `Q5_0`.
    - **The kernel arm passes within a bound, not by equality:** the strict kernel's product sits within `(γ(n + 4) + 2^-24 + (columns + 2) × 2^-53) × M + 8n × 2^-149` of the double-precision product over the decode, `M` the row's absolute products. Exact equality failed on accepted decoders by summation order, so the rehearsal corrected it.
    - **The Orchestrator's ruling on the three corrections** (2026-11-29): each came from the rehearsal, which the design lets correct the rule and never the decoders. A `Q5_0` row for SmolLM2's files, which the 4B file lacks; a single-precision term on the `Q4_K` shift, forced by a hand-built midpoint tie; and a floor on a subnormal half scale, forced by a hand-built block. Neither of the last two changed a failure count on the real files. All three stand, with the committed outcome table unchanged.
  - **The units:** `s1-decode-ref` (the pull, the gate, and the miss on both files, 1 to 1.5 hours plus the pull) and `s1-decode-read` (the rehearsal, both arms over 249 quantized tensors, the control, and the test, 2 to 3 hours), then 0 to 2 hours by the outcome. The Orchestrator's adaptation: `s1-decode-read` writes its rule and runs its rehearsal beside `s1-decode-ref`, and reads the 4B file only after the gate holds.
- **Next action:** step 1. The carried units run as one unit while one timed trial runs on the 4B file. The absorb round for the chat formats, the multi-token-prediction head, and the vision tower runs beside them, and step 1's design follows it.
