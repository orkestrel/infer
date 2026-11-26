# learn: Qwen3.5's larger files (`ROADMAP.md` item 4, second chunk)

## Goal

`@orkestrel/learn` runs Qwen3.5's 2B and 4B text models from Ollama's files, as the first chunk runs 0.8B (`designs/qwen35.md`), in decisions and generation: the 4-bit K formats read against Ollama on every matrix kind, a BF16 matrix held resident where one memory needs it, and SmolLM2-360M-Instruct's compressed files against Ollama.

## Exit criterion

As `ROADMAP.md` item 4 states it: learn agrees with Ollama on the same files, and `@orkestrel/train` trains and reads a head on this base on both hosts, over rows no hosted model wrote or labelled. The judge's latency bar is item 5's. The decision-head reads wait for rows no hosted model wrote or labelled, after learn and train are complete. The agreement reads as `guides/learn.md` § Agreement with Ollama reads it: a dedicated CPU daemon, never port 11434, on a set sealed before learn answers it.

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

## Carried from the first chunk

The first chunk's debrief (`.orkestrel/debrief.md`, D67–D97) carries these in. Each is small, and they may run as one unit ahead of the design round.

1. **The long `service` files** (D91, D97 T4): `compressed.test.ts` (about 19 minutes) and `recording.test.ts` (about 10) each share one setup per model. Split each model's block so one ticket reads one model within the five-minute bound learn gives its peers, or schedule the long tickets in the chunk's closing gate.
2. **Backbones loaded at collection** (D92, D97 T3): `async` describe bodies under `tests/service/` load their backbones at collection, so `-t` and a timing run load every model in the file. Load in `beforeAll`.
3. **One kernel integration reading** (D97 T1): `tests/src/server/kernels/integration.test.ts` and its browser twin repeat one reading; move its builder, taking a thread host factory, into `tests/setup.ts`.

## Open design questions

- **Which files:** Ollama's `qwen3.5` tags the fleet runs (the census of 2026-11-22 read `qwen3.5:2b-q4_K_M` at 1,933,333,760 resident bytes, 662 MB of it the F16 vision tower, and `qwen3.5:4b-q4_K_M` at 2,637,625,344).
- **BF16 held resident** (item 3's deferral): whether the 2B and 4B files need it to fit one 4 GiB memory, since their `F16` matrices still widen to F32.
- **The 4-bit K formats on every matrix kind:** item 3 read `Q4_K` and `Q6_K` against Ollama only through SmolLM2's feed-forward down matrices; Qwen3.5's files hold them elsewhere too.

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

Item 3's and item 4's speed and browser deferrals sit on `ROADMAP.md` item 5, the latency bar among them; `guides/learn.md` § Deferred and limits holds the rest, each with its trigger.

## Practices

Learn's practices from items 2's, 3's, and 4's debriefs, under the user's ranking of the agent session's lane runs first, until scaffold carries them. Every brief restates the ones its unit meets, since children don't read this file (D60).
- **Sizing:** each item finishes in a day (`tenets.md`, "Works well first, limits later"): the smallest model and tiny fixtures for proofs, real files only where the exit criterion reads them, probes promoted rather than rebuilt, units joined where they only hand off, reviews running beside the next unit. A plan states its working window beside its estimate (D46), and a cut records each claim, bar, and skill step it drops in § Deferred with its trigger (D45), and each capability it drops goes to the user when the user's goal doesn't settle it (D86).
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
- **Next action:** none until the user's word; then § Carried from the first chunk, and the second chunk's design round.
