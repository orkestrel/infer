# learn: Qwen3.5's text model (`ROADMAP.md` item 4)

## Goal

`@orkestrel/learn` runs Qwen3.5's text model, 0.8B first, then 2B and 4B: Gated DeltaNet layers, gated full attention with partial rotary, and the `Split` pre-tokenizer (`research/qwen.md`), in decisions and generation, with imports that skip the vision tower and the multi-token-prediction head.

## Exit criterion

As `ROADMAP.md` item 4 states it: learn agrees with Ollama on the same files, and a judge call at the admitted limit meets its latency bar. The decision-head reads wait for rows no hosted model wrote or labelled, after learn and train are complete. The agreement reads as `guides/learn.md` § Agreement with Ollama reads it: a dedicated CPU daemon, never port 11434, on a set sealed before learn answers it.

## Repositories

- **`@orkestrel/learn`:** this repository, with no remote.
- **`@orkestrel/train`:** its own repository beside this one, with no remote. It follows learn by tarball pin.
- **`@orkestrel/agent`** (`https://github.com/orkestrel/agent`): the in-process consumer, coordinated with the agent session.
- **`@orkestrel/scaffold`** (`https://github.com/orkestrel/scaffold`): the canon.

## Governing skills

- `orkestrel-scout` governs the absorb round and each unit before its brief.
- `orkestrel-harden` governs each package unit.
- `orkestrel-dispatch` and `orkestrel-parallel` govern the lanes.
- `orkestrel-falsify` governs the audit.
- `orkestrel-debrief` governs the close.

## Before item 4's design round

Item 3's debrief (`.orkestrel/debrief.md`, D40–D66) carries these into item 4. Each is small, and they may run as one unit.

1. **The daemon's process-tree stop** (D59): landed by `qwn-carry`. `#terminate` ends a Windows tree through `@orkestrel/process`'s `killTree`, and one 30,000 ms bound covers the kill and the exit wait together. `tests/studies/daemon.test.ts` drives that bound on Windows, where a missing `taskkill` fails the kill, and the same case drives a POSIX child that ignores `SIGTERM`, which no POSIX host has run.
2. **The test infrastructure** (D66): landed by `qwn-carry`: `createLoopback` in `readStudyFreePort` and `tests/setupStudy.test.ts`, and `waitForDelay` in `tests/studies/daemon.test.ts`, whose aborted-signal case passed its repeat run under the `studies` project's load (D50). The two scale planters share one leaf, `flipScales` in `tests/setup.ts`.
3. **The 4 GiB address test** (`ROADMAP.md` item 4): landed by `qwn-carry` in `tests/src/server/kernels/integration.test.ts` and `tests/src/browser/kernels/integration.test.ts`, which run the multiply of every resident format, the attention pass, and the gate past byte 2³¹ and across it, serially and on four workers, strict and fast, with moved addresses disagreeing. Item 3's weight layout counts in bytes, and its block walk ends when its pointer equals the row's end, so a matrix that ends at byte 2³² reads whole.

## Open design questions

- **Which files:** Ollama's `qwen3.5` tags the fleet runs (the census of 2026-11-22 read `qwen3.5:2b-q4_K_M` at 1,933,333,760 resident bytes, 662 MB of it the F16 vision tower, and `qwen3.5:4b-q4_K_M` at 2,637,625,344), and whether 0.8B ships a compressed tag.
- **BF16 held resident** (item 3's deferral): whether the 2B and 4B files need it to fit one 4 GiB memory, since their `F16` matrices still widen to F32.
- **The 4-bit K formats on every matrix kind:** item 3 read `Q4_K` and `Q6_K` against Ollama only through SmolLM2's feed-forward down matrices; Qwen3.5's files hold them elsewhere too.

## Stops

| Seam | Stop | What reopens it |
| --- | --- | --- |
| Template | The admitted feature list (`guides/learn.md` § Chat templates) | A file the campaign adopts uses a refused feature; the absorb round reads Qwen3.5's template metadata first |
| Agreement | One repair round, then a design question | A planted control passes, or a stratum falls short of its decisive floor |
| Numerics | The quantized arm item 3 adopted (`guides/learn.md`) | A decisive disagreement, or one the TypeScript reference reproduces. A non-decisive margin is reported, never a stop: item 3's diagnostic traced its two margins past 0.5 nat to activation quantization at learn-side near-ties (D62) |

Item 4's design round sets the claims, the release bar, and the other seams' stops. Its decision read reports corrections kept at a matched number of false ones, with a paired interval, and never at 0.5 alone; it trains on the existing rows, with no generated ones (`research/narrate.md`).

## Deferred

Each item is owned by learn unless named.

| Item | Trigger |
| --- | --- |
| Subjective training's stages after the rules (`pick`, `fit`, `judge`, `prefer`), each leaving the sealed objective reading unchanged (`research/subjective.md`) | After learn and train are complete; `judge` and `prefer` on the user's word |
| The outside-data pipeline, FinQA first, with its provenance line, duplicate and overlap checks, and group folds (train's `ROADMAP.md`) | After learn and train are complete |
| Qwen3.5 from a Hugging Face checkpoint | The user's word after learn's completion (ruled 2026-11-25: "in the future we should look at supporting huggingface") |
| SmolLM2-360M-Instruct's compressed files against Ollama (item 3) | Item 4's second chunk, or a defect only a wider row shows |
| Matching Ollama's AVX2 `Q8_0` activation rounding, and the agreement reader's byte match of zero-byte special tokens (item 3's Numerics ruling) | A decisive disagreement, or Qwen3.5's files show item 3's near-tie pattern |
| `orkestrel-harden`'s release chain in a fresh clone and its `discovery.ts` completion audit (item 3, D45) | Learn's next release visit, or the first item that publishes |
| The isolated-page harness, carried from item 2 and never dispatched (D61) | Item 5's first browser unit |
| The headroom reading (`research/narrate.md`): given a generated record and its rules, does Qwen3.5-0.8B give reason's verdict, its values, and its cause, and state them with every value kept (Haiku kept 592 of 600 in rewording), and with the form rules of `research/subjective.md` (the verdict first, no hedge, each value once, length against interpret's line) | Item 4's close; protocol first, about an hour |
| The generation adapter's task, objective alone (`tenets.md`): state and determine from a generated record, across domains with the general words and a glossary each, scored by reason's own answer (the verdict, each value, the cause), with whole domains held out of training so a template can't pass for the skill. It replaces rewording for its own sake. Generated rows as one arm of the sealed read, and a row `group` for folds (train) | Train item 2's design round |
| `score`, one forward returning each position's log-probability | Train item 2's held-out loss, or `ROADMAP.md` item 11's trigger |
| interpret's voices and its read-back function (interpret; its account of a result's evidence is built, 0.0.28) | Train item 2's rewording task needs the text |

Item 3's speed and browser deferrals sit on `ROADMAP.md` item 5; `guides/learn.md` § Deferred and limits holds the rest of item 2's and item 3's deferrals, each with its trigger.

## Practices

Learn's practices from item 2's and item 3's debriefs, under the user's ranking of the agent session's lane runs first, until scaffold carries them. Every brief restates the ones its unit meets, since children don't read this file (D60).
- **Sizing:** each item finishes in a day (`tenets.md`, "Works well first, limits later"): the smallest model and tiny fixtures for proofs, real files only where the exit criterion reads them, probes promoted rather than rebuilt, units joined where they only hand off, reviews running beside the next unit. A plan states its working window beside its estimate (D46), and a cut records each claim, bar, and skill step it drops in § Deferred with its trigger (D45).
- **Briefs:** every brief starts from scaffold's brief template, names its role charter's path to read in full, and passes `brief.ts --check` before it launches (D43). A stop order or an added finding goes to a running unit as a numbered successor brief file, never a bare message, and a unit that has returned gets nothing sent (D51).
- **Writes:** a unit writes a file only through the harness's file-edit tool or a command its brief names, never through a shell redirection, heredoc, `sed -i`, or inline interpreter; no `python`, `python3`, or `py`, not even `--version`; the checkout's `tmp/` is the only scratch folder, whatever folder the harness names (D40).
- **Guide rows:** a unit that adds or changes an export writes the guide's Surface rows in that unit, and its acceptance runs the guide check (D47).
- **Solo tickets:** while any session's solo ticket holds the lane, start nothing process-running; file reads and edits, read-only `git`, and the lane's status may run. A deterministic recording runs heavy, a timing solo (D49).
- **Beside a non-solo heavy ticket,** owned-file format, lint, and type checks, and an owned-file `oxfmt` write pass, run directly (the user's direction of 2026-11-22, "Formatting shouldn't take so long, run it"); tests still queue. Read the lane's status first.
- **Waiting:** run a lane ticket as a background command with a timeout that covers its queue and its cap, and wait for its notice; never sleep or poll.
- **Landing:** `main` takes a contract change only with every consumer it breaks. A unit whose change leaves a consumer failing commits on a worktree's branch; the branch folds by `cherry-pick --no-commit` when its format check, lint, type check, touched projects' tests, and guide check pass there, and a `verifier` reruns them on the fold in the main checkout before the Orchestrator commits it. A worktree's `node_modules` is a junction to the main checkout's, removed with `cmd //c rmdir`, never `rm -rf`; a unit that runs the browser project or a Study runs in the main checkout. The Orchestrator tags every commit a record cites, and the user deletes folded branches (D52, D53).
- **Reviews:** a falsify round on work two engines wrote gives each claim to a lane whose engine wrote none of it, holding both postures in turn (D42). A re-audit's repaired findings get a closure check by an agent that wrote none of the repairs, whatever their size (D50).
- **Consultations:** per `tenets.md`, with each recommended change priced and tied to the exit criterion (D44).

## State

- **2026-11-22.**
  - **Item 3 closed** at `d6df140` (tag `item-3-closed`): learn reads `Q8_0`, `Q5_0`, `Q4_K`, and `Q6_K` and multiplies on their blocks, and agrees with Ollama at 100% of decisive positions on SmolLM2-135M-Instruct's three compressed files. Its closed plan and ledger are in git at that tag.
  - **Item 3's debrief** is `.orkestrel/debrief.md` D40–D66 (`3963308`): `DEBRIEF: OPEN`, its scaffold rows held with item 2's for the scaffold session, on the user's word.
  - **The agent session** holds a solo lane run from 17:14 to about 20:45 (`agent-accept-u1`); learn keeps the lane clear until it says the lane is free.
  - **Learn is paused,** by the user's ruling of 2026-11-22, relayed by the taverna Orchestrator and checked against the user's own words in its thread: "Once agent is done, let's pause work on learn since we're at a good stopping point since we finished item 3, I don't want it to keep going right now. I want us to work on brokerage mainly and veneer." Learn takes no lane ticket when the agent session releases the lane; brokerage goes next, then veneer.
- **2026-11-25.**
  - **The user resumed learn's thread** with a question to settle first: "I want you to pick back up your work but before we do so, I need you to look back … at the work we did with interpret". The probe, the consultation, and what they decided are `research/narrate.md`. Nothing in `src/` changed.
  - **interpret's writing side** was then designed and built on the user's word ("Sounds good, proceed as recommended"), as `@orkestrel/interpret`'s own campaign; it adds nothing to learn or train.
  - **Item 4 opens,** by the same word: its carried units (§ Before item 4's design round) as unit `qwn-carry`, and its absorb round as `qwn-absorb`, beside each other.
  - **`qwn-carry` landed.** The `studies` project now takes about 40 s, because one case waits the stop's real 30 s bound; the address tests cost about 5 s each in `src:server` and `src:browser`, each committing 4 GiB.
  - **The design round's inputs are in:** the absorb round, a census of where learn assumes Llama, and a design consultation whose ruling isn't read yet. The arithmetic probe (a plain forward against Ollama) was stopped before it ran; its model file is fetched.
  - **The user put interpret first** ("I would rather interpret work for now"), with the host's lane. Item 4 resumes after interpret's 0.0.27.
  - **The reason family's wave is on the registry,** interpret 0.0.28 among it: typed refusals, sound backward proving, and interpret as the family's one writer, which continues earlier work (reason's `.orkestrel/plan.md`). Item 4 resumes.
  - **The user, on item 4's scope:** "I think we are good with Ollama for now, but in the future we should look at supporting huggingface, I just think it's going to distract us from completion at this time." Item 4 reads Ollama's files alone.
  - **The design consultation is accepted** for the first chunk, on the arithmetic probe's agreement: 0.8B `q8_0` in Node against Ollama, a tiny hybrid base on both hosts, generation through `createAgent`, one head reading, and one latency reading.
  - **`qwn-oracle` agreed** (`research/qwen.md` § 12): every decisive position on the tiny files and the real one, bit for bit whole against token by token. The design stands.
  - **The user, on the head reading:** "Sounds good, let's go with your recommendations. For now we're just making sure our packages work with what exists and getting the foundation of these packages on solid foundation." Item 4 runs no fit; its head reads wait for clean rows.
  - **Train works on the hybrid base:** item 4 keeps the proof, over rows `reason` labels and no hosted model wrote (design § 7, unit `qwn-train`). Nothing of train's roadmap left.
  - **`qwn-types`** (`fc3d9e0`) and **`qwn-forward`** (`a5ec9d8`) landed: learn reads and runs Qwen3.5, and the real 0.8B file agrees with Ollama's recorded replies at 218 of 218 decisive positions, with every SmolLM2 digest unchanged. **The fresh set is sealed** (`f9fca92`, tag `qwn-seal`), and Ollama's replies to all 310 prompts are recorded (34 tickets, 108.9 minutes of recording), each stratum reaching 384 decisive positions.
  - **`qwn-train` landed** in train (`6bd2786`), on learn's `a5ec9d8` pin: every train gate passes, and a head trains, calibrates, writes, loads, binds, and judges on a tiny two-mixer base in Node and Chromium, threaded equal to serial. On the real file at depth 12, over 600 rows from three of `reason`'s definitions (digest `fbfc0683…c5105`, sealed first; no hosted model wrote or labelled one), a head fitted on two domains read the held third at AUC 1.000 against its shuffled control's 0.860: a difference of 0.140, 95% interval 0.088 to 0.198. Features cost 27.3 ms a token. Two things stay open: the control's 0.860 came from one shuffle that kept 55% of the labels, so a later reading draws several shuffles; and the calibration's last bits differ between Node and Chromium (train's `ROADMAP.md` item 8).
  - **`qwn-kernels` and `qwn-chat` landed** together (`0470433`; they shared three files). `convolve` and `recur` are WebAssembly exports equal to their references bit for bit, strict and fast, whole and split, serial and on workers, in Node and Chromium, on the first attempt; eleven mutations each redden their verb's cases, and no sealed digest moved. At 0.8B's widths the 18 delta blocks cost 6.18 ms a token strict on one thread (73.9 ms for the references) and 4.46 ms on 15 workers. The provider takes a `template` option, `QWEN35_CHAT_TEMPLATE` ships with thinking off, and one turn answers through `createAgent` on both hosts.
  - **For the debrief:** the lane ended two mutation runs at its light threshold, which left `ThreadExecutor.ts` and then `helpers.ts` mutated in the shared checkout until restored by digest. The lane keys a mutate run by its test command, so a scoped worker or browser test reads light until it breaches. The child also ran one 13-second `--solo` ticket without asking.
  - **`qwn-latency` read** (`9b1b4c2` holds its pin, the live turn, and the guide's readings): a judge call at 128 tokens on 15 Node workers reads p50 605.6 ms at depth 12 and 1,120.0 ms at depth 24 over 101 calls in one solo run, past the 450 ms bar, so design § 10's decision 2 is the user's; the judge describe waits uncommitted on it. One live turn through `createAgent` ended on `<|im_end|>` at 20.11 tokens a second. The pin landed first, because `qwn-agree` reads it. Its heads are seeded with a trained head's shape, as item 3's gate seeds them: `qwn-train`'s head was fitted through a feature table, so its record names the table's digest and binds to no real base, and a head's weights change no cost.
  - **`qwn-agree` landed** (`55533ad`): claims 5 and 6 hold. Learn's next token equals Ollama's at all 4,019 decisive positions, 100% in each of the seven strata, each at 384 or more; its token count equals `prompt_eval_count` on all 310 prompts; the one-position shift and the exponent flip read below the bar in every stratum. The 74 disagreements are all non-decisive, the largest margin 0.159 nat. Learn's rows (51,991 forwards, 19.9 ms each, strict on 15 workers) are a committed fixture, `tests/service/fixtures/qwenRows.json`, so the test reads no ignored path but the pinned model; it reads 49 scenarios of both arms again live.
  - **`qwn-guide` landed** (`962ea09`), with README's opening sentence.
  - **The falsify round** (two `reviewer` lanes, each on the claims its engine wrote none of; the ledger names the engines): claims 1 to 6, 8, 9, and 10 confirmed; claim 11 broken (the guide's non-ASCII merged-entry count reads 11 where the reading's rule gives 6, and it omits long's one reserve draw); claim 7 broken (`QWEN35_CHAT_TEMPLATE` trims U+001C to U+001F at a content's edges, which Ollama's renderer keeps). Outside the claims, none at the bar: F1, the host's `Math.log1p`, `cos`, and `sin` return doubles one unit apart in Node and Chromium on a share of inputs, with every stored value read equal; F2, `HYBRID_DIGEST` misses a last-bit delta fault that the `Q8_0` `ssm_out` quantizer erases; F3, the state rule's diverging case never reaches the prefix comparison; F4, train's reading lived only in an ignored folder (kept at `a05fb7a`, `research/qwen.md` § 13); B1, the live turn admits a reply that runs to the limit.
  - **The fix-plan consultation's ruling**: both failed claims close on narrowings; F1 narrows the guide's cross-host sentence to what is proved and restates the arithmetic functions' trigger; one fix unit, `qwn-fix`, repairs claims 7 and 11, B1, F2 (a memory digest beside `HYBRID_DIGEST` on all four executors), and F3; a verifier runs its mutations, one fresh re-audit lane re-verdicts claims 7 and 11, and the verifier runs the tree-wide gates. This is the chunk's one fix allowance.
  - **`qwn-fix` landed** (`42369f6`). `qwn-verify` read all five of its mutations redden their named cases, each restore proved by SHA-256, and the tree-wide gates green on `42369f6`: format, lint, the type checks, `build`, `src:core` 1,001, `src:browser` 48, `src:server` 72, `policy` 178, `config` 586, `setup` 136, `guides` 33, `studies` 113, release `distribution` 12, and 80 of the `service` project's 108. Not run under the five-minute ticket: `compressed.test.ts` (24, about 20 minutes) and `recording.test.ts` (3, about 9), last green on 2026-11-22, and the uncommitted Qwen3.5 judge describe.
  - **The re-audit** (`qwn-reaudit`, on an engine that wrote none of item 4): claim 11 confirmed; claim 7 still broken, its limit stated as "at either edge" where a space before U+001C also differs (R1), and the live turn's new reason assertion shown failing only behind an older one (R2). A consultation ruled it a design question whose answer is a correction: the limit reads "from whose contents Jinja's `trim` strips none of U+001C to U+001F", a row pins both ends, and the reason assertion comes first (`27c63ba`). The verifier's second pass read both mutations fail where required and `guides`, `policy`, `build`, and release `distribution` green; `setup` 136. The closure check read R1 and R2 closed. Residual, recorded for item 7: no row pins whitespace before a U+001C-to-U+001F character at the trailing end (`Hi `), where the clause is correct.
  - **The first chunk closes** on every claim confirmed by a lane that wrote none of it, the gates green as above, and nothing published, with two decisions the user holds: the 450 ms judge bar (design § 10, decision 2; recommended: carry it to item 5 and keep the 128-token limit), and whether the two long service files run once in two long tickets (recommended) or wait for a release.
  - **The user's rulings, 2026-11-26:** "Proceed as recommended so we can finish item 4 and then we stop there for now." The 450 ms bar moves to `ROADMAP.md` item 5 with the 128-token limit kept, and the judge describe reports both depths with no bar; the two long service files run once, each in one long ticket. Work stops after the first chunk's close.
  - **The closing runs:** the judge file passed 3 of 3 in one solo ticket, reading Qwen3.5's depth-12 p50 at 499.5 ms and its depth-24 p50 at 1,020.6 ms as observations; `compressed.test.ts` passed 29 of 29 in 1,142 s and `recording.test.ts` 7 of 7 in 578 s, each in one long ticket the brokerage session had cleared; `tests/studies/qwen.test.ts` pins the sealed set's template equal to the shipped one. A `verifier` that ran none of them read the journals.
  - **The debrief** is `.orkestrel/debrief.md` D67–D97: `DEBRIEF: OPEN`, its scaffold rows held with items 2's and 3's. The scripts that drew, recorded, and read the agreement set are kept in `research/qwen-agreement/`.
- **Next action:** the first chunk closes at the tag `item-4-first-chunk-closed`, and this folder is re-aimed at the second chunk, which waits for the user's word.
