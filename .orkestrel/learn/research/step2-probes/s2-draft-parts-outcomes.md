# s2-draft-parts: outcomes, fixed before ticket 1

Fixed on 2026-11-29, before any run. Probe: `tmp/probes/s2-draft-parts/`. Brief: `tmp/units/s2-draft-parts-brief.md`.

## Terms

- **T**: one plain token's time, the mean of the plain steady steps of the paired plain run.
- **Round**: one drafter call (two proposals) and the verify pass over three rows, from one drafter call's start to the next one's.
- **c**: a round's cost in plain tokens. Drafted time over plain is c ÷ (1 + accepted proposals per round).
- **Steady round**: a round after a run's first, with one verify pass over three rows. A **steady step** is a plain step after a run's first that runs one row.
- **Drafter call** and **verify pass**: the drafter's `propose` span, and the rest of the round.

## Instrument

The probe wraps learn's real objects through their options. No tracked source changes.

- `RecorderExecutor` wraps a `ThreadExecutor` (15 workers) for the backbone and a second one for the drafter, and times every kernel command. The head is the multiply whose rows equal the vocabulary. The drafter's joining multiply (`eh_proj`) is the multiply that writes the residual rows.
- `RecorderForward` wraps `createKernelForward` through the `forward` option of `createBackbone`, and times `predict`, `prefill`, `verify`, and `restore`.
- `RecorderDrafter` wraps `createDrafter`'s drafter and times `propose`.
- Each memory's `buffer` accessor is observed on the instance, so that a station that opens with a read of it gets a start mark: the drafter's embedding row write, and the round's delta-state copy and row writes.
- The consumer of `generate` marks each token and the end.

Prompts: the sealed moon, week, and 12 times 12 prompts, unsalted. Modes: fast (claim 6's) and strict. Limit 256, cap 48 new tokens, two proposals. Each mode runs one unread warm generation per arm and prompt, then 3 repetitions in the solo ticket (1 in the rehearsal), the plain and drafted order alternating by repetition. Each figure is a repetition's mean over its steady rounds or steps, reported as the median over repetitions with the lowest and highest. Rounds, verify passes, steady rounds, restores, and acceptance are recorded per run.

## Parts

Parts of a round, each a span between two marks, in milliseconds, in T, and as a share of the round:

| Part | Span | Fable's table row |
| --- | --- | --- |
| `draftBookkeeping` | call start to the first embedding read | bookkeeping: the prefix compare and the cache slices |
| `draftRows` | embedding read to `eh_proj`, both forwards | the embedding row and two norms |
| `draftProject` | `eh_proj`, both forwards | `eh_proj` |
| `draftBlock` | `eh_proj` end to the head, both forwards, the final head norm included | the block |
| `draftHead` | the head multiply, twice | the head pass, twice |
| `draftBetween` | first head end to the second embedding read | the first top-token scan, the state copies, the turn between forwards |
| `draftScan` | second head end to the call's end | the second top-token scan |
| `copy` | verify start to the row write | the delta-state copy |
| `writes` | the row write to block 0's first command | rows and rotary positions |
| `blocks` | block 0's first command to the head, the final norm included | 24 blocks at 3 rows |
| `head` | the head multiply | the head at 3 rows |
| `rowCopies` | head end to the verify end | the row copies |
| `restore` | the `restore` call | the restore after a rejected round |
| `draws` | verify end to the round's last token | the draws |

`blocksKernel` and `draftBlockKernel` report the kernel commands inside `blocks` and `draftBlock`, and add to no total. The plain token's parts are `prelude`, `blocks`, `head`, `copy`, and `draw`.

Two readings are replayed after the generations, because no mark separates them: one top-token scan over the drafter's last logits (`computeTopK`), and one turn of the event loop (`yieldTurn`). The state copies read as `draftBetween` less one replayed scan and one replayed turn. A replay of the delta-state copy is reported beside the `copy` part as a check on the mark.

Further readings per mode:

- The head multiply at 1, 2, and 3 rows through `verify`, over the moon prompt, 12 cycles after one unread cycle.
- The drafter's bookkeeping against its context length: `draftBookkeeping` and the row count of every steady round, with two drafted runs over a prompt of 170 README tokens and the chat turns (24 new tokens).
- The recorder's cost: moon generations with recording on over the same with it off. The wrappers and the accessor stay in both.

Ollama arm: lens O's dedicated daemon (own store under the probe folder, a free port other than 11434, `size_vram` 0 on every run), 3 rounds in the solo ticket (1 in the rehearsal), one warm request before each timed one. T is the plain run's `eval_duration` over `eval_count`. The ratio is the drafted run's over it. Calls and drafter time are the log's cumulative `draft-mtp` statistics, the timed request's line less the warm request's. c = ratio × (1 + accepted ÷ calls), drafter in T = drafter time ÷ calls ÷ T, verify = c − drafter. The store is deleted at the end of each ticket.

## Controls

1. **Sum.** For every repetition, the unattributed remainder (the round less the sum of its parts) is at most 5% of the round, and a plain token's is at most 5% of T. The bound sits under the 7% the bar needs.
2. **Cut.** No part runs backwards or overlaps another, and every steady round and step is cut (two drafter heads, two `eh_proj` commands, one verify pass whose kept rows equal its cut, one target head).
3. **Planted delay**, fast mode, moon prompt, one drafted run per station, each against the medians of the unplanted moon repetitions:

| Station | Planted | Expected part |
| --- | --- | --- |
| the drafter's head multiply | 30 ms, twice a round | `draftHead` |
| the first attention pass of a verify pass | 60 ms a round | `blocks` |
| `restore` | 100 ms each restore | `restore` |
| the end of the verify pass | 60 ms a round | `rowCopies` |
| the drafter call's start | 60 ms a round | `draftBookkeeping` |

A station passes when its part moves by 0.8 to 1.2 times the planted milliseconds per steady round, and no other part, the unattributed remainder included, moves by more than 0.25 times them.

4. **Ollama.** Every run is on the CPU, a plain run logs no acceptance line and a drafted run logs one, each prompt's text is the same on every run, and the week prompt's text differs from the moon prompt's.

## Outcomes and thresholds

More than one can hold. Each is read per prompt and mode; the verdict on claim 6 reads the fast mode, and an outcome holds there when it holds on all three prompts.

- **A, no cost defect.** The drafter call costs at most 0.71 T and the verify pass at most 1.6 T, inside the spread: the lowest repetition of each is at or under its bar. A reads every round of a run, as Ollama's figures cover every call: drafter = mean `propose` span ÷ T, and verify = (time from the first drafter call to the end ÷ rounds) ÷ T less the drafter. The steady rounds' figures are reported beside it.
- **B, trims alone can meet the claim.** The time outside kernel commands (the steady round less every kernel command of both executors) is at least 7% of the round, at the median. The plain token's share is reported beside it, because a trim of shared code also shortens T.
- **C, the compact head has room.** The drafter's two head passes are at least 25% of the steady round, at the median.
- **D, read the lazy rows on both arms.** The head at 3 rows costs clearly more than at 1 row: its median is at least 1.25 times the 1-row median, and its lowest reading is over the 1-row highest. Read per mode.

c is reported per prompt and mode on both engines, over every round and over the steady rounds, beside the measured drafted-over-plain ratio times (1 + accepted per round). Equal tokens between learn's plain and drafted runs are reported per run.

## Refusals

A reading is refused, and the unit stops and reports, on: a remainder past its bound; an uncut steady round or step, or none at all; a planted delay short in its own part or landing in another; a non-finite number in a reading; or a failed Ollama control. A step or round that is not steady is outside every mean and can hold non-finite parts in the raw rows.

## Tickets

From `<home>/WebstormProjects/learn`, in Git Bash, each one background command with a 1,800,000 ms timeout, rerun on exit 69. First: `export PATH="/c/Users/<user>/scoop/apps/nodejs22/current:$PATH"; export STUDY_OLLAMA="<home>/scoop/apps/ollama-full/current/ollama.exe"`.

1. Rehearsal, an ordinary ticket:
   `PROBE_ROUNDS=1 PROBE_OLLAMA_ROUNDS=1 node <home>/WebstormProjects/scaffold/.agents/skills/orkestrel-parallel/scripts/lane.ts --label s2-draft-parts --journal tmp/units/s2-draft-parts-1.jsonl --errors tmp/units/s2-draft-parts-1.err --cap 290 -- npx vitest run --config vite.config.ts --project probe tmp/probes/s2-draft-parts/parts.test.ts`
2. Reading, `--solo`, started by the Orchestrator's message after the peer sessions are told:
   `PROBE_ROUNDS=3 PROBE_OLLAMA_ROUNDS=3 node <home>/WebstormProjects/scaffold/.agents/skills/orkestrel-parallel/scripts/lane.ts --label s2-draft-parts --journal tmp/units/s2-draft-parts-2.jsonl --errors tmp/units/s2-draft-parts-2.err --cap 290 --solo -- npx vitest run --config vite.config.ts --project probe tmp/probes/s2-draft-parts/parts.test.ts`

Expected duration of the solo ticket: about 4 minutes, from lens P's 40 s per mode and lens O's 62 s for 3 rounds; the rehearsal measures it. If the rehearsal shows the 290 s cap at risk, the solo ticket runs 2 repetitions in place of 3, and the change is recorded before it starts.

Readings land in the probe folder: `learn-<repetitions>.json`, `ollama-<rounds>.json`, and `daemon-<rounds>.log`.
